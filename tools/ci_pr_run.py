#!/usr/bin/env python3
"""Run TensorFold host or GPU checks on a GitHub PR from an existing machine without self-hosted runners."""
import argparse
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import ci_local  # noqa: E402

SHA40 = re.compile(r"^[0-9a-f]{40}$")
SUITES = ("fast", "changed", "full", "metal", "cuda", "cuda-compile", "hip")


def _run(argv, cwd=None, check=True):
    """Run a subprocess capturing stdout/stderr without shell interpolation."""
    return subprocess.run(argv, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, check=check)


def fetch_pr_meta(repo, pr_number):
    """Read PR metadata via gh CLI so the reviewer inspects author, title and exact head SHA."""
    argv = ["gh", "api", f"repos/{repo}/pulls/{pr_number}"]
    proc = _run(argv)
    data = json.loads(proc.stdout)
    head_sha = data["head"]["sha"]
    if not SHA40.fullmatch(head_sha):
        raise ValueError(f"unexpected head SHA from GitHub API: {head_sha!r}")
    return {
        "number": int(pr_number),
        "title": data.get("title", ""),
        "author": data.get("user", {}).get("login", "unknown"),
        "base_ref": data["base"]["ref"],
        "head_sha": head_sha,
        "html_url": data.get("html_url", ""),
    }


def detect_repo(root):
    """Derive owner/repo from the origin Git remote URL."""
    url = _run(["git", "-C", str(root), "remote", "get-url", "origin"]).stdout.strip()
    match = re.search(r"github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?$", url)
    if not match:
        raise ValueError("could not infer GitHub owner/repo from origin remote; pass --repo OWNER/NAME")
    return match.group(1)


def verify_sha_pin(head_sha, requested_sha):
    """Refuse to run if the reviewer pinned a SHA prefix that does not match head_sha."""
    if requested_sha and not head_sha.startswith(requested_sha.lower()):
        raise ValueError(f"PR head {head_sha[:12]} does not match pinned --sha {requested_sha}")


def checkout_pr_worktree(root, pr_number, expected_sha, worktree_dir):
    """Fetch pull/<PR>/head, verify exact SHA match, and create a detached temporary worktree."""
    _run(["git", "-C", str(root), "fetch", "--no-tags", "origin", f"pull/{pr_number}/head"])
    fetched = _run(["git", "-C", str(root), "rev-parse", "FETCH_HEAD"]).stdout.strip()
    if fetched != expected_sha:
        raise ValueError(f"FETCH_HEAD {fetched[:12]} moved away from approved SHA {expected_sha[:12]}")
    _run(["git", "-C", str(root), "worktree", "add", "--detach", str(worktree_dir), expected_sha])
    return worktree_dir


def format_pr_comment(meta, suite, results, os_name, zig_ver):
    """Build a concise redacted PR comment summarizing hardware/CI results on the pinned SHA."""
    passed = sum(r.status == "PASS" for r in results)
    failed = sum(r.status == "FAIL" for r in results)
    skipped = sum(r.status == "SKIP" for r in results)
    badge = "PASS" if failed == 0 and passed > 0 else ("FAIL" if failed > 0 else "NO-OP")
    lines = [
        f"### Hardware / PR CI (`{suite}` on `{os_name}/{platform.machine()}`): **{badge}**",
        f"- PR #{meta['number']} head `{meta['head_sha'][:12]}` | Zig `{zig_ver or 'unavailable'}` | "
        f"Pass: {passed}, Fail: {failed}, Skip: {skipped}",
        "",
        "| Check | Status | Time |",
        "| --- | --- | --- |",
    ]
    for r in results:
        note = f" ({ci_local.redact_text(r.detail)})" if r.detail else ""
        lines.append(f"| `{r.name}` | {r.status}{note} | {r.seconds:.1f}s |")
    summaries = [s for r in results for s in r.summaries]
    if summaries:
        lines.extend(["", "```text", *summaries, "```"])
    return ci_local.redact_text("\n".join(lines)) + "\n"


def publish_results(repo, meta, suite, comment_body, ok, post_comment, post_status):
    """Publish a PR comment and/or GitHub commit status for the exact tested SHA."""
    if post_status:
        state = "success" if ok else "failure"
        desc = f"{suite} hardware checks {'passed' if ok else 'failed'} on {ci_local.detect_os()}"
        _run(["gh", "api", "-X", "POST", f"repos/{repo}/statuses/{meta['head_sha']}",
              "-f", f"state={state}", "-f", f"context=hw-ci/{suite}", "-f", f"description={desc[:140]}"])
    if post_comment:
        _run(["gh", "pr", "comment", str(meta["number"]), "--repo", repo, "--body", comment_body])


def run_suite_in_worktree(worktree, meta, args):
    """Execute the requested suite inside the isolated worktree using ci_local's step definitions."""
    os_name = ci_local.detect_os()
    zig_bin = ci_local.find_zig(args.zig)
    req_zig = ci_local.required_zig_version(worktree)
    base_ref = f"origin/{meta['base_ref']}"
    if args.suite == "fast":
        steps = ci_local.fast_steps(worktree, zig_bin, base_ref, meta["number"])
    elif args.suite == "changed":
        scopes = ci_local.ci_scope.classify(ci_local.ci_scope.changed_paths(worktree, base_ref))
        steps = ci_local.fast_steps(worktree, zig_bin, base_ref, meta["number"]) + ci_local.scoped_steps(
            worktree, scopes, os_name, zig_bin)
    elif args.suite == "full":
        steps = ci_local.fast_steps(worktree, zig_bin, base_ref, meta["number"]) + ci_local.scoped_steps(
            worktree, ci_local.ci_scope.all_scopes(), os_name, zig_bin)
    else:
        steps = ci_local.gpu_steps(args.suite, os_name, zig_bin, args.nvcc, args.sm, args.hipcc, args.hip_arch)
    results = ci_local.run_plan(worktree, steps, zig_bin, req_zig, dry_run=args.dry_run, keep_going=args.keep_going)
    return results, os_name, ci_local.zig_version(zig_bin)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, required=True, help="pull request number to check")
    parser.add_argument("--suite", choices=SUITES, default="metal", help="check suite to run (default: metal)")
    parser.add_argument("--sha", help="optional commit SHA prefix that PR head must match")
    parser.add_argument("--repo", help="GitHub OWNER/NAME (defaults to origin remote)")
    parser.add_argument("--zig", help="explicit path to zig binary matching .zig-version")
    parser.add_argument("--nvcc", help="path to nvcc for CUDA suites")
    parser.add_argument("--sm", default="120,121", help="comma-separated CUDA SM list (default: 120,121)")
    parser.add_argument("--hipcc", default="/opt/rocm/bin/hipcc", help="path to hipcc for HIP suite")
    parser.add_argument("--hip-arch", default="gfx1100", help="HIP gfx target (default: gfx1100)")
    parser.add_argument("--yes", action="store_true", help="skip interactive confirmation before running PR code")
    parser.add_argument("--dry-run", action="store_true", help="show planned commands without executing PR code")
    parser.add_argument("--keep-going", action="store_true", help="continue remaining steps after a failure")
    parser.add_argument("--post", action="store_true", help="post the redacted summary comment to the PR")
    parser.add_argument("--status", action="store_true", help="post a GitHub commit status (hw-ci/<suite>) to the SHA")
    args = parser.parse_args(argv)
    if args.pr <= 0:
        parser.error("--pr must be positive")
    root = Path(__file__).resolve().parents[1]
    try:
        repo = args.repo or detect_repo(root)
        meta = fetch_pr_meta(repo, args.pr)
        verify_sha_pin(meta["head_sha"], args.sha)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(f"PR #{meta['number']} ({repo}) by @{meta['author']}: {meta['title']}")
    print(f"Approved head SHA: {meta['head_sha']}  |  Suite: {args.suite}")
    if not args.yes:
        action = "Inspect this PR commit in a temporary detached worktree (dry-run)?" if args.dry_run else "Execute this PR commit in a temporary detached worktree?"
        answer = input(f"{action} [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Aborted.")
            return 1
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"tf-pr-{args.pr}-"))
    worktree = tmp_dir / "tree"
    try:
        checkout_pr_worktree(root, args.pr, meta["head_sha"], worktree)
        results, os_name, zig_ver = run_suite_in_worktree(worktree, meta, args)
    finally:
        subprocess.run(["git", "-C", str(root), "worktree", "remove", "--force", str(worktree)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    comment = format_pr_comment(meta, args.suite, results, os_name, zig_ver)
    print("\n" + comment)
    ok = not any(r.status == "FAIL" for r in results) and any(r.status == "PASS" for r in results)
    if (args.post or args.status) and not args.dry_run:
        publish_results(repo, meta, args.suite, comment, ok, args.post, args.status)
    return 0 if (ok or args.dry_run) else 1


if __name__ == "__main__":
    sys.exit(main())
