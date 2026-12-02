# Contributor and PR CI

TensorFold separates fast PR feedback, full No-GPU host builds, and hardware checks so external contributors get
quick results on ephemeral GitHub-hosted runners without exposing privileged boxes or secrets.

## 1. Automatic checks on every pull request

All PR workflows run on GitHub-hosted ephemeral runners with `permissions: contents: read` and no secrets:

- **`PR fast checks` (`.github/workflows/pr-fast.yml`):** runs in ~1 minute on every PR (including forks):
  `tools/pr_check.py` (600-line cap, lean diff, import cycles, hygiene warnings), `git diff --check`, CUDA primitive
  and PDL SASS fixture checks, CI tool tests, `zig fmt --check`, and Windows portable-name checks.
- **`No GPU` (`.github/workflows/no-gpu.yml`):** classifies changed paths with `tools/ci_scope.py` so docs-, app-, or
  web-only PRs skip irrelevant Linux jobs, runs parallel `pytest -n auto`, and runs the fast Linux Zig host suite
  (`test test-cuda-host test-host-ci-linux-fast`) on PRs while keeping full `test-host-a`, `zig-b`, Windows, macOS,
  and `release-paths` on `main`, nightly, and manual dispatch. Pushes to `main` let an in-progress run finish to save
  fresh caches, `release-paths` and `zig-macos-dev-tools` deduplicate cache keys by shared-source hash, and each
  `lead/train-*` branch keeps its own concurrency group. Full local CI on the landing train remains the merge gate.
- **Scoped workflows:** `app.yml`, `web.yml`, `pack-compare.yml`, and `runtime-feed-checks.yml` run on matching paths
  and all expose `workflow_dispatch` so fork owners can run them manually on their own fork before opening a PR.

## 2. One-command local CI for contributors

Run the same checks locally before pushing with `tools/ci_local.py`:

```sh
python3 tools/ci_local.py --mode fast                # static, lean, fmt, env_names, fixtures
python3 tools/ci_local.py --mode changed --markdown  # fast + only suites touched vs origin/main
python3 tools/ci_local.py --mode full                # full OS No-GPU host suite
python3 tools/ci_local.py --mode gpu --backend metal # local Metal/CUDA/HIP kernel contract
python3 tools/ci_local.py --mode changed --dry-run   # preview commands without running
```

`--markdown` prints a redacted receipt (home paths, hostnames, and non-loopback IPv4 addresses masked) ready to paste
into the PR template.

## 3. On-demand PR checks via `/ci` comments (PR-scoped, no self-hosted runners)

Maintainers with `write`, `maintain`, or `admin` permission can trigger on-demand checks on an open PR by pinning its
exact full 40-character head SHA:

| Command | Who can run | Where it runs | What it checks |
| --- | --- | --- | --- |
| `/ci fast <40-char-sha>` | Write / Maintain / Admin | `ubuntu-24.04` (PR scope) | Fast PR gate on the PR head |
| `/ci full <40-char-sha>` | Write / Maintain / Admin | `ubuntu-24.04` (PR scope) | Full Linux No-GPU Zig host suite (`test-host-a` + `test-host-b`) |
| `/ci cuda-compile <40-char-sha>` | Write / Maintain / Admin | `ubuntu-24.04` (PR scope) | Installs `nvcc` + `cuobjdump`, compiles CUDA fatbins/contract images/CLI, runs `check-pdl-loads` |

Security properties of `.github/workflows/pr-ci-command.yml` and `.github/workflows/pr-ci-labeled.yml`:
- `pr-ci-command.yml` runs ONLY default-branch code, checks `author_association` plus `write`/`maintain`/`admin`
  collaborator permission, requires an exact 40-character `head.sha` match, and only applies the matching `ci:<target>`
  label — it never checks out or executes PR code in `main`'s cache scope.
- `pr-ci-labeled.yml` triggers on `pull_request` (`labeled`, `synchronize`) with `permissions: contents: read`, zero
  secrets, and GitHub-hosted `ubuntu-24.04` runners in the PR's own isolated cache scope.

## 4. Sandboxed local PR checks (`tools/ci_pr_run.py`)

When running host or hardware checks on an untrusted PR commit from a reviewer machine, `tools/ci_pr_run.py` enforces:
- A mandatory full 40-character `--sha` pinned against the open PR's `head.sha` and `FETCH_HEAD`.
- A fresh standalone temporary `git init` clone (never sharing the live repo's `.git` directory or hooks).
- A minimal stripped execution environment with isolated `HOME`, `TMPDIR`, `ZIG_GLOBAL_CACHE_DIR`, and zero operator
  credentials (`GH_TOKEN`, SSH keys, or `$HOME`).
- Mandatory container (`--docker-image`, using `--network=none --cap-drop=ALL`) or dedicated OS user (`--run-as-user`)
  isolation by default; bare host execution is refused unless `--allow-unsandboxed-host` is explicitly passed.
- Minimal status-only PR comments (`--post`) that never echo PR stdout or `SUMMARY` lines.

```sh
python3 tools/ci_pr_run.py --pr 1234 --sha <40-char-head-sha> --suite fast --docker-image ubuntu:24.04
```

## 5. One-time GitHub repository settings

1. **Fork PR auto-runs (Settings -> Actions -> General -> Fork pull request workflows from outside collaborators):**
   choose *"Require approval for first-time contributors who are new to GitHub"* (safe only while no self-hosted runner
   is attached to the repository).
2. **Optional Actions variables:** `TF_CUDA_APT_VERSION` (default `13-0`) and `TF_CUDA_COMPILE_SMS`
   (default `80,86,89,120,121`) customize `/ci cuda-compile`.
3. **SHA pinning (Settings -> Actions -> General):** all workflows pin third-party actions by full commit SHA, so
   requiring full-length commit SHA pinning can be enabled cleanly.
