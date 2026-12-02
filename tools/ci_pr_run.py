#!/usr/bin/env python3
"""Run TensorFold host or GPU checks on a pinned GitHub PR commit inside an isolated temporary clone."""
import argparse
import json
import os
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
USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
SUITES = ("fast", "changed", "full", "metal", "cuda", "cuda-compile", "hip")
SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "TERM")


def _run(argv, cwd=None, check=True):
    """Run a trusted operator command capturing stdout/stderr without shell interpolation."""
    return subprocess.run(argv, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, check=check)


def fetch_pr_meta(repo, pr_number):
    """Read PR metadata via gh CLI so the reviewer verifies open state, author, and exact head SHA."""
    data = json.loads(_run(["gh", "api", f"repos/{repo}/pulls/{pr_number}"]).stdout)
    head_sha = data["head"]["sha"]
    if not SHA40.fullmatch(head_sha):
        raise ValueError(f"unexpected head SHA from GitHub API: {head_sha!r}")
    return {
        "number": int(pr_number),
        "state": data.get("state", ""),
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
    """Require a full 40-char lowercase hex --sha matching head_sha exactly."""
    if not requested_sha or not SHA40.fullmatch(requested_sha):
        raise ValueError("--sha must be a full 40-character lowercase hex commit SHA")
    if head_sha != requested_sha:
        raise ValueError(f"PR head {head_sha[:12]} does not match pinned --sha {requested_sha[:12]}")


def checkout_pr_clone(remote_url, base_ref, pr_number, expected_sha, clone_dir):
    """Fetch PR head into a fresh standalone clone (never sharing the live repo's .git) and verify exact SHA."""
    clone_dir.mkdir(parents=True, exist_ok=True)
    _run(["git", "-C", str(clone_dir), "init", "-q"])
    _run(["git", "-C", str(clone_dir), "remote", "add", "origin", remote_url])
    _run(["git", "-C", str(clone_dir), "fetch", "--depth=1", "--no-tags", "origin",
          f"refs/heads/{base_ref}:refs/remotes/origin/{base_ref}"])
    _run(["git", "-C", str(clone_dir), "fetch", "--no-tags", "origin", f"pull/{pr_number}/head"])
    fetched = _run(["git", "-C", str(clone_dir), "rev-parse", "FETCH_HEAD"]).stdout.strip()
    if fetched != expected_sha:
        raise ValueError(f"FETCH_HEAD {fetched[:12]} moved away from approved SHA {expected_sha[:12]}")
    _run(["git", "-C", str(clone_dir), "checkout", "-q", "--detach", expected_sha])
    return clone_dir


def build_isolated_env(sandbox_root, base_env=None):
    """Build a minimal execution environment with isolated HOME/TMP/Zig cache and zero operator secrets."""
    src = base_env if base_env is not None else os.environ
    env = {k: src[k] for k in SAFE_ENV_KEYS if k in src}
    home_dir = sandbox_root / "home"
    tmp_dir = sandbox_root / "tmp"
    zig_global = sandbox_root / "zig-global-cache"
    zig_local = sandbox_root / "zig-local-cache"
    for folder in (home_dir, tmp_dir, zig_global, zig_local):
        folder.mkdir(parents=True, exist_ok=True)
    env.update({
        "HOME": str(home_dir),
        "TMPDIR": str(tmp_dir),
        "ZIG_GLOBAL_CACHE_DIR": str(zig_global),
        "ZIG_LOCAL_CACHE_DIR": str(zig_local),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    })
    return env


def make_sandbox_wrapper(clone_dir, sandbox_root, docker_image=None, run_as_user=None):
    """Build an argv wrapper that isolates untrusted PR execution inside Docker (--network=none) or another user."""
    if docker_image:
        def wrap_docker(argv, workdir):
            rel = workdir.resolve().relative_to(clone_dir.resolve())
            container_wd = "/work" if str(rel) == "." else f"/work/{rel.as_posix()}"
            return [
                "docker", "run", "--rm", "--network=none", "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "-v", f"{clone_dir.resolve()}:/work",
                "-v", f"{(sandbox_root / 'zig-global-cache').resolve()}:/zig-cache",
                "-e", "HOME=/tmp", "-e", "ZIG_GLOBAL_CACHE_DIR=/zig-cache",
                "-w", container_wd, docker_image, *argv,
            ]
        return wrap_docker
    if run_as_user:
        if not USER_RE.fullmatch(run_as_user):
            raise ValueError(f"invalid --run-as-user name: {run_as_user!r}")
        return lambda argv, _wd: ["sudo", "-n", "-u", run_as_user, "--", *argv]
    return None


def format_pr_comment(meta, suite, results, os_name, zig_ver):
    """Build a minimal PR comment from step exit statuses only (never echoes PR stdout lines)."""
    passed = sum(r.status == "PASS" for r in results)
    failed = sum(r.status == "FAIL" for r in results)
    skipped = sum(r.status == "SKIP" for r in results)
    badge = "PASS" if failed == 0 and passed > 0 else ("FAIL" if failed > 0 else "NO-OP")
    lines = [
        f"### Hardware / PR CI (`{suite}` on `{os_name}/{platform.machine()}`): **{badge}**",
        f"- PR #{meta['number']} head `{meta['head_sha']}` | Zig `{zig_ver or 'unavailable'}` | "
        f"Pass: {passed}, Fail: {failed}, Skip: {skipped}",
        "",
        "| Check | Status | Time |",
        "| --- | --- | --- |",
    ]
    for r in results:
        lines.append(f"| `{r.name}` | {r.status} | {r.seconds:.1f}s |")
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


def run_suite_in_clone(clone_dir, sandbox_root, meta, args):
    """Execute the requested suite inside the isolated clone with stripped env and sandbox wrapper."""
    os_name = ci_local.detect_os()
    zig_bin = ci_local.find_zig(args.zig)
    req_zig = ci_local.required_zig_version(clone_dir)
    base_ref = f"origin/{meta['base_ref']}"
    if args.suite == "fast":
        steps = ci_local.fast_steps(clone_dir, zig_bin, base_ref, meta["number"])
    elif args.suite == "changed":
        scopes = ci_local.ci_scope.classify(ci_local.ci_scope.changed_paths(clone_dir, base_ref))
        steps = ci_local.fast_steps(clone_dir, zig_bin, base_ref, meta["number"]) + ci_local.scoped_steps(
            clone_dir, scopes, os_name, zig_bin)
    elif args.suite == "full":
        steps = ci_local.fast_steps(clone_dir, zig_bin, base_ref, meta["number"]) + ci_local.scoped_steps(
            clone_dir, ci_local.ci_scope.all_scopes(), os_name, zig_bin)
    else:
        steps = ci_local.gpu_steps(args.suite, os_name, zig_bin, args.nvcc, args.sm, args.hipcc, args.hip_arch)
    env = build_isolated_env(sandbox_root)
    wrapper = make_sandbox_wrapper(clone_dir, sandbox_root, args.docker_image, args.run_as_user)
    results = ci_local.run_plan(clone_dir, steps, zig_bin, req_zig, dry_run=args.dry_run, keep_going=args.keep_going,
                                env_override=env, wrap_argv=wrapper)
    return results, os_name, ci_local.zig_version(zig_bin)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, required=True, help="pull request number to check")
    parser.add_argument("--sha", required=True, help="required full 40-char lowercase hex commit SHA to pin")
    parser.add_argument("--suite", choices=SUITES, default="metal", help="check suite to run (default: metal)")
    parser.add_argument("--repo", help="GitHub OWNER/NAME (defaults to origin remote)")
    parser.add_argument("--zig", help="explicit path to zig binary matching .zig-version")
    parser.add_argument("--nvcc", help="path to nvcc for CUDA suites")
    parser.add_argument("--sm", default="120,121", help="comma-separated CUDA SM list (default: 120,121)")
    parser.add_argument("--hipcc", default="/opt/rocm/bin/hipcc", help="path to hipcc for HIP suite")
    parser.add_argument("--hip-arch", default="gfx1100", help="HIP gfx target (default: gfx1100)")
    parser.add_argument("--docker-image", help="run PR commands in Docker with --network=none and --cap-drop=ALL")
    parser.add_argument("--run-as-user", help="run PR commands as a dedicated unprivileged OS user via sudo -n -u")
    parser.add_argument("--allow-unsandboxed-host", action="store_true",
                        help="allow execution without Docker or --run-as-user (still strips env and isolates clone)")
    parser.add_argument("--yes", action="store_true", help="skip interactive confirmation before cloning/running")
    parser.add_argument("--dry-run", action="store_true", help="show planned commands without executing PR code")
    parser.add_argument("--keep-going", action="store_true", help="continue remaining steps after a failure")
    parser.add_argument("--post", action="store_true", help="post minimal status-only summary comment to the PR")
    parser.add_argument("--status", action="store_true", help="post a GitHub commit status (hw-ci/<suite>) to the SHA")
    args = parser.parse_args(argv)
    if args.pr <= 0:
        parser.error("--pr must be positive")
    if not args.dry_run and not (args.docker_image or args.run_as_user or args.allow_unsandboxed_host):
        parser.error("refusing unsandboxed host execution: pass --docker-image IMAGE, --run-as-user USER, "
                     "or --allow-unsandboxed-host")
    root = Path(__file__).resolve().parents[1]
    try:
        repo = args.repo or detect_repo(root)
        meta = fetch_pr_meta(repo, args.pr)
        if meta["state"] and meta["state"] != "open":
            raise ValueError(f"PR #{args.pr} is not open (state={meta['state']!r})")
        verify_sha_pin(meta["head_sha"], args.sha)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(f"PR #{meta['number']} ({repo}) by @{meta['author']}: {meta['title']}")
    print(f"Pinned 40-char SHA: {meta['head_sha']}  |  Suite: {args.suite}")
    if not args.yes:
        verb = "Clone into isolated temp dir (dry-run)" if args.dry_run else "Clone and execute pinned PR commit"
        if input(f"{verb}? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return 1
    remote_url = f"https://github.com/{repo}.git"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"tf-pr-{args.pr}-"))
    clone_dir = tmp_dir / "repo"
    sandbox_root = tmp_dir / "sandbox"
    try:
        checkout_pr_clone(remote_url, meta["base_ref"], args.pr, meta["head_sha"], clone_dir)
        results, os_name, zig_ver = run_suite_in_clone(clone_dir, sandbox_root, meta, args)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    comment = format_pr_comment(meta, args.suite, results, os_name, zig_ver)
    print("\n" + comment)
    ok = not any(r.status == "FAIL" for r in results) and any(r.status == "PASS" for r in results)
    if (args.post or args.status) and not args.dry_run:
        publish_results(repo, meta, args.suite, comment, ok, args.post, args.status)
    return 0 if (ok or args.dry_run) else 1


if __name__ == "__main__":
    sys.exit(main())
