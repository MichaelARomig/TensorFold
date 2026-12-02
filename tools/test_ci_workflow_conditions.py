"""Enforce workflow skip boundaries, cache/concurrency invariants, and SHA-pinned /ci security."""
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


class WorkflowConditionTests(unittest.TestCase):
    def test_only_same_repository_landing_trains_can_skip_jobs(self):
        expected_skips = {"app.yml": 5, "no-gpu.yml": 1, "pr-fast.yml": 1, "web.yml": 3, "zig-fmt.yml": 1}
        train_condition = (
            "${{ !(startsWith(github.head_ref, 'lead/train-') && "
            "github.event.pull_request.head.repo.full_name == github.repository) }}"
        )
        for name, expected_count in expected_skips.items():
            with self.subTest(workflow=name):
                workflow = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())
                jobs = workflow["jobs"]
                self.assertTrue(jobs)
                triggers = workflow.get("on", workflow.get(True))
                self.assertIn("pull_request", triggers)
                self.assertIn("workflow_dispatch", triggers)
                count = 0
                for job_name, job in jobs.items():
                    condition = str(job.get("if", ""))
                    if "github.head_ref" in condition or "github.event.pull_request.head.ref" in condition:
                        self.assertEqual(condition, train_condition, job_name)
                        count += 1
                self.assertEqual(count, expected_count)

    def test_heavy_no_gpu_jobs_run_on_main_nightly_and_dispatch_only(self):
        # 29 Nov: these four run on main, the nightly schedule and dispatch; trains run their checks in local CI
        workflow = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())
        for job_name in ("zig-b", "zig-windows", "release-paths", "zig-macos-dev-tools"):
            with self.subTest(job=job_name):
                self.assertEqual(str(workflow["jobs"][job_name].get("if", "")), "${{ github.event_name != 'pull_request' }}")

    def test_no_gpu_pr_jobs_gate_on_base_branch_changes(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())
        jobs = workflow["jobs"]
        self.assertIn("changes", jobs)
        for job_name in ("comfyui-moss-installer", "benchmark-clients", "pytest", "zig"):
            needs = jobs[job_name].get("needs", [])
            if isinstance(needs, str):
                needs = [needs]
            self.assertIn("changes", needs, job_name)

    def test_no_gpu_cache_and_concurrency_prevent_eviction_spiral(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())
        conc = workflow["concurrency"]
        self.assertIn("refs/heads/main", str(conc["cancel-in-progress"]))
        # Several landing trains run at once: each train branch keeps its own group, so trains never cancel each other.
        self.assertNotIn("lead-train", str(conc["group"]))
        self.assertIn("github.ref", str(conc["group"]))
        for job_name in ("release-paths", "zig-macos-dev-tools"):
            for step in workflow["jobs"][job_name]["steps"]:
                if "actions/cache/save" in str(step.get("uses", "")):
                    self.assertNotIn("github.sha", str(step["with"]["key"]), job_name)
                    self.assertIn("cache-hit != 'true'", str(step.get("if", "")), job_name)

    def test_no_gpu_pr_runs_parallel_pytest_and_fast_zig_suite(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())
        pytest_runs = "\n".join(str(s.get("run", "")) for s in workflow["jobs"]["pytest"]["steps"])
        self.assertIn("pytest-xdist", pytest_runs)
        self.assertIn("-n auto", pytest_runs)
        zig_steps = {s.get("name"): s for s in workflow["jobs"]["zig"]["steps"] if s.get("name")}
        self.assertEqual(str(zig_steps["zig build PR fast host suite"].get("if", "")), "${{ github.event_name == 'pull_request' }}")
        self.assertEqual(str(zig_steps["zig build test-host-a"].get("if", "")), "${{ github.event_name != 'pull_request' }}")

    def test_pr_ci_command_enforces_privilege_separation_and_sha_pinning(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/pr-ci-command.yml").read_text())
        self.assertEqual(workflow.get("permissions"), {})
        jobs = workflow["jobs"]
        self.assertIn("authorize", jobs)
        self.assertIn("report", jobs)
        report_steps = jobs["report"]["steps"]
        self.assertFalse(any("actions/checkout" in str(s.get("uses", "")) for s in report_steps))
        for job_name, job in jobs.items():
            if not job_name.startswith("run-"):
                continue
            self.assertEqual(job.get("permissions"), {"contents": "read"}, job_name)
            run_text = "\n".join(str(s.get("run", "")) for s in job["steps"])
            self.assertIn('if [ "$fetched" != "$APPROVED_SHA" ]', run_text, job_name)
            self.assertIn('git checkout --detach "$APPROVED_SHA"', run_text, job_name)
            for step in job["steps"]:
                if "actions/checkout" in str(step.get("uses", "")):
                    self.assertIs(step.get("with", {}).get("persist-credentials"), False, job_name)


if __name__ == "__main__":
    unittest.main()
