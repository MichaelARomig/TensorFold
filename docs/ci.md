# Contributor and PR CI

TensorFold separates fast PR feedback, full No-GPU host builds, and GPU/hardware checks so external contributors get
quick results without exposing privileged runners or requiring extra infrastructure.

## 1. Automatic checks on every pull request

All PR workflows run on GitHub-hosted ephemeral runners with `permissions: contents: read` and no secrets:

- **`PR fast checks` (`.github/workflows/pr-fast.yml`):** runs in ~1 minute on every PR (including forks):
  `tools/pr_check.py` (600-line cap, lean diff, import cycles, hygiene warnings), `git diff --check`, CUDA primitive
  and PDL SASS fixture checks, CI tool tests, `zig fmt --check`, and Windows portable-name checks.
- **`No GPU` (`.github/workflows/no-gpu.yml`):** classifies changed paths with the base branch's `tools/ci_scope.py`
  so docs-, app-, or web-only PRs skip the Linux `pytest`, `benchmark-clients`, and `zig` jobs while engine PRs run
  them on a warm `.zig-cache` (`env_names.py` runs after cache restore). Pushes to `main` let an in-progress run
  finish and save fresh caches, `release-paths` and `zig-macos-dev-tools` deduplicate caches by shared-source hash to
  stay under GitHub's 10 GB cache limit, and `lead/train-*` dispatches share one concurrency group so newer trains
  cancel superseded ones.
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

## 3. On-demand PR checks via `/ci` comments (no extra boxes)

Maintainers and collaborators can trigger SHA-pinned checks on any PR (including forks) by commenting on the PR:

| Command | Who can run | Where it runs | What it checks |
| --- | --- | --- | --- |
| `/ci` or `/ci fast [sha]` | Triage / Write / Admin | `ubuntu-24.04` | Fast PR gate on the pinned head SHA |
| `/ci full [sha]` | Triage / Write / Admin | `ubuntu-24.04` | Full Linux No-GPU Zig host suite |
| `/ci cuda-compile [sm=120,121] [sha]` | Triage / Write / Admin | `ubuntu-24.04` (no GPU) | Installs `nvcc` + `cuobjdump`, compiles CUDA fatbins/contract images/CLI, runs `check-pdl-loads` |
| `/ci cuda-gpu [sm=120,121] [sha]` | Write / Admin (`pr-gpu-ci` env) | GitHub-hosted GPU runner (`TF_CUDA_GPU_RUNNER`) | Full `tf-cuda-test kernel-contract` and `kernel-contract-limits` on a live NVIDIA GPU |

Security properties of `.github/workflows/pr-ci-command.yml`:
- The `authorize` job runs only default-branch code, checks both `author_association` and collaborator permission, and
  resolves the PR's immutable 40-character `head.sha`.
- Every `run-*` job has `permissions: contents: read`, `persist-credentials: false`, zero secrets, and aborts if
  `FETCH_HEAD` moved away from the approved SHA.
- The `report` job never checks out PR code and publishes a `ci/<target>` commit status plus PR summary comment from
  GitHub's job results alone.

## 4. Running Metal or CUDA GPU PR checks from an existing machine (no daemon)

When a PR needs real Apple Silicon Metal (`M1`-`M5`) or specialized CUDA (`sm_120`/`sm_121`) hardware that hosted
runners do not provide, run `tools/ci_pr_run.py` directly on an existing machine — no self-hosted runner daemon, no
extra boxes, and no inbound access:

```sh
# Apple Silicon Mac (runs in an isolated detached temp worktree and cleans up automatically):
python3 tools/ci_pr_run.py --pr 1234 --suite metal --post --status

# Existing Linux CUDA box (pin optional --sha prefix to verify reviewed head):
python3 tools/ci_pr_run.py --pr 1234 --suite cuda --nvcc /usr/local/cuda/bin/nvcc --sm 120 --post --status
```

`--post` publishes a redacted PR summary comment (including kernel-contract `SUMMARY` lines), and `--status` posts a
native `hw-ci/<suite>` commit status on the exact tested SHA.

## 5. One-time GitHub repository settings

Configure these in `ashhart/TensorFold` on GitHub so external contributors are not blocked unnecessarily:

1. **Fork PR auto-runs (Settings -> Actions -> General -> Fork pull request workflows from outside collaborators):**
   choose *"Require approval for first-time contributors"* (or *"first-time contributors who are new to GitHub"*). Repeat
   contributors then get automatic `PR fast checks` and `No GPU` runs on every push.
2. **Delegate review approvals (Settings -> Collaborators and teams):** grant trusted regular contributors the
   **Triage** role so they can approve fork runs and trigger `/ci fast`, `/ci full`, and `/ci cuda-compile`.
3. **Optional GitHub-hosted GPU runner (for `/ci cuda-gpu`):**
   - In **Settings -> Actions -> Runners**, add a GitHub-hosted GPU runner (no server management) and set repository
     variable `TF_CUDA_GPU_RUNNER` to its runner label (default `gpu-linux-nvidia`).
   - In **Settings -> Environments**, create `pr-gpu-ci` with Required Reviewers if you want a second approval click
     before paid GPU minutes run.
   - Optional variable `TF_CUDA_APT_VERSION` overrides the apt CUDA toolkit version used by `/ci cuda-compile`
     (default `13-0`).
