#!/usr/bin/env python3
"""Parse and validate /ci pull-request comment commands strictly before applying ci:<target> labels."""
import argparse
from dataclasses import dataclass
import json
import os
import re
import sys

TARGETS = ("fast", "full", "cuda-compile")
SHA_TOKEN = re.compile(r"^[0-9a-f]{40}$")
ALLOWED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
ALLOWED_PERMISSIONS = {"admin", "maintain", "write"}


@dataclass(frozen=True)
class Command:
    target: str
    sha: str


def parse_comment(body):
    """Return a validated Command if the first non-empty line is a /ci <target> <40-hex-sha> directive, else None."""
    if not body:
        return None
    line = next((row.strip() for row in body.splitlines() if row.strip()), "")
    parts = line.split()
    if not parts or parts[0] != "/ci":
        return None
    if len(parts) != 3:
        raise ValueError(f"usage: /ci <{'|'.join(TARGETS)}> <40-char-head-sha>")
    target = parts[1].lower()
    if target not in TARGETS:
        raise ValueError(f"unsupported /ci target {parts[1]!r}; expected one of: {', '.join(TARGETS)}")
    sha = parts[2].lower()
    if not SHA_TOKEN.fullmatch(sha):
        raise ValueError("a full 40-character lowercase hex commit SHA is required")
    return Command(target=target, sha=sha)


def authorize(command, association, permission, head_sha):
    """Verify write/maintain/admin authorization and exact 40-char SHA match; raise ValueError on mismatch."""
    if not SHA_TOKEN.fullmatch(head_sha or ""):
        raise ValueError("PR head SHA must be a 40-character lowercase hex digest")
    if association not in ALLOWED_ASSOCIATIONS:
        raise ValueError(f"commenter association {association!r} is not authorized to trigger /ci")
    if permission not in ALLOWED_PERMISSIONS:
        raise ValueError(f"repository permission {permission!r} cannot trigger /ci {command.target}")
    if head_sha != command.sha:
        raise ValueError(f"PR head {head_sha[:12]} does not match pinned SHA {command.sha[:12]}")
    return {
        "authorized": "true",
        "target": command.target,
        "label": f"ci:{command.target}",
        "sha": head_sha,
    }


def _write_github_output(path, values):
    """Write single-line key=value outputs, refusing newlines to prevent output injection."""
    for key, val in values.items():
        if "\n" in key or "\r" in key or "\n" in val or "\r" in val:
            raise ValueError(f"newline rejected in output {key!r}")
    with open(path, "a", encoding="utf-8") as handle:
        for key, val in values.items():
            handle.write(f"{key}={val}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-env", default="COMMENT_BODY", help="env var holding the PR comment body")
    parser.add_argument("--association", default="", help="GitHub comment author_association")
    parser.add_argument("--permission", default="", help="GitHub collaborator permission (admin/maintain/write)")
    parser.add_argument("--head-sha", default="", help="resolved 40-char PR head commit SHA")
    parser.add_argument("--github-output", help="GITHUB_OUTPUT file to write validated outputs")
    args = parser.parse_args(argv)
    body = os.environ.get(args.body_env, "")
    try:
        cmd = parse_comment(body)
        if cmd is None:
            result = {"authorized": "false", "reason": "not a /ci command"}
        else:
            result = authorize(cmd, args.association, args.permission, args.head_sha)
    except ValueError as error:
        result = {"authorized": "false", "reason": str(error)}
        if args.github_output:
            _write_github_output(args.github_output, result)
        print(json.dumps(result))
        return 1
    if args.github_output:
        _write_github_output(args.github_output, result)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
