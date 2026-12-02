#!/usr/bin/env python3
"""Parse and validate /ci pull-request comment commands strictly before authorizing workflow dispatch."""
import argparse
from dataclasses import dataclass
import json
import os
import re
import sys

TARGETS = ("fast", "full", "cuda-compile", "cuda-gpu")
ALLOWED_SMS = {"80", "86", "89", "110", "120", "121"}
DEFAULT_SMS = "80,86,89,120,121"
SHA_TOKEN = re.compile(r"^[0-9a-f]{7,40}$")
SM_TOKEN = re.compile(r"^sm=([0-9]+(?:,[0-9]+)*)$")
ALLOWED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
GPU_PERMISSIONS = {"admin", "maintain", "write"}
STANDARD_PERMISSIONS = {"admin", "maintain", "write", "triage"}


@dataclass(frozen=True)
class Command:
    target: str
    sms: str
    sha_prefix: str


def parse_comment(body):
    """Return a validated Command if the first non-empty line is a /ci directive, else None."""
    if not body:
        return None
    line = next((row.strip() for row in body.splitlines() if row.strip()), "")
    parts = line.split()
    if not parts or parts[0] != "/ci":
        return None
    if len(parts) == 1:
        return Command(target="fast", sms=DEFAULT_SMS, sha_prefix="")
    target = parts[1].lower()
    if target not in TARGETS:
        raise ValueError(f"unsupported /ci target {parts[1]!r}; expected one of: {', '.join(TARGETS)}")
    sms = DEFAULT_SMS
    sha_prefix = ""
    for token in parts[2:]:
        sm_match = SM_TOKEN.match(token)
        if sm_match:
            values = sm_match.group(1).split(",")
            bad = [v for v in values if v not in ALLOWED_SMS]
            if bad:
                raise ValueError(f"unsupported SM target(s): {', '.join(bad)}; allowed: {', '.join(sorted(ALLOWED_SMS))}")
            sms = ",".join(dict.fromkeys(values))
            continue
        if SHA_TOKEN.match(token):
            if sha_prefix:
                raise ValueError("at most one commit SHA prefix may be supplied")
            sha_prefix = token
            continue
        raise ValueError(f"unrecognized /ci argument {token!r}")
    return Command(target=target, sms=sms, sha_prefix=sha_prefix)


def authorize(command, association, permission, head_sha):
    """Verify reviewer authorization and optional SHA pin; raise ValueError on any mismatch."""
    if not re.fullmatch(r"[0-9a-f]{40}", head_sha or ""):
        raise ValueError("PR head SHA must be a 40-character lowercase hex digest")
    if association not in ALLOWED_ASSOCIATIONS:
        raise ValueError(f"commenter association {association!r} is not authorized to trigger /ci")
    allowed = GPU_PERMISSIONS if command.target == "cuda-gpu" else STANDARD_PERMISSIONS
    if permission not in allowed:
        raise ValueError(f"repository permission {permission!r} cannot trigger /ci {command.target}")
    if command.sha_prefix and not head_sha.startswith(command.sha_prefix):
        raise ValueError(f"PR head {head_sha[:12]} does not match pinned SHA {command.sha_prefix}")
    return {
        "authorized": "true",
        "target": command.target,
        "sms": command.sms,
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
    parser.add_argument("--permission", default="", help="GitHub collaborator permission (admin/maintain/write/triage)")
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
