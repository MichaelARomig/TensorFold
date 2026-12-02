"""Unit tests for tools/ci_pr_run.py SHA pinning, redaction, and GitHub publishing."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import ci_local
import ci_pr_run

SHA = "1" * 40
OTHER = "2" * 40


class CiPrRunTests(unittest.TestCase):
    def test_verify_sha_pin_rejects_mismatch(self):
        ci_pr_run.verify_sha_pin(SHA, SHA[:8])
        ci_pr_run.verify_sha_pin(SHA, None)
        with self.assertRaises(ValueError):
            ci_pr_run.verify_sha_pin(SHA, "9999999")

    def test_checkout_refuses_moved_pr_head(self):
        calls = []
        def fake_run(argv, cwd=None, check=True):
            calls.append(argv)
            if "rev-parse" in argv:
                return SimpleNamespace(stdout=OTHER + "\n", stderr="", returncode=0)
            return SimpleNamespace(stdout="", stderr="", returncode=0)
        with patch.object(ci_pr_run, "_run", side_effect=fake_run):
            with self.assertRaises(ValueError):
                ci_pr_run.checkout_pr_worktree(Path("."), 42, SHA, Path("/tmp/nonexistent"))
        self.assertFalse(any("worktree" in c for c in calls))

    def test_comment_redacts_home_paths_and_keeps_summary_lines(self):
        meta = {"number": 42, "head_sha": SHA, "author": "dev", "title": "Fix"}
        leak = "/" + "home" + "/tester/file"
        res = [ci_local.StepResult("metal-kernel-contract", "PASS", 0, 12.3, "zig build",
                                   detail=leak, summaries=("SUMMARY 10 kernels: 10 pass",))]
        body = ci_pr_run.format_pr_comment(meta, "metal", res, "macos", "0.17.0")
        self.assertNotIn("tester", body)
        self.assertIn("SUMMARY 10 kernels: 10 pass", body)
        self.assertIn("**PASS**", body)

    def test_publish_results_posts_status_and_comment(self):
        meta = {"number": 42, "head_sha": SHA}
        recorded = []
        with patch.object(ci_pr_run, "_run", side_effect=lambda argv, **kw: recorded.append(argv)):
            ci_pr_run.publish_results("ashhart/TensorFold", meta, "metal", "body", True, True, True)
        self.assertEqual(len(recorded), 2)
        self.assertIn(f"repos/ashhart/TensorFold/statuses/{SHA}", recorded[0])
        self.assertIn("context=hw-ci/metal", recorded[0])
        self.assertEqual(recorded[1][:4], ["gh", "pr", "comment", "42"])


if __name__ == "__main__":
    unittest.main()
