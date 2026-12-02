"""Unit tests for tools/ci_pr_run.py strict SHA pinning, fresh clone, env isolation, and safe comments."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import ci_local
import ci_pr_run

SHA = "1" * 40
OTHER = "2" * 40


class CiPrRunTests(unittest.TestCase):
    def test_verify_sha_pin_requires_exact_full_40_char_sha(self):
        ci_pr_run.verify_sha_pin(SHA, SHA)
        for bad in (None, "", SHA[:7], SHA[:12], OTHER):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ci_pr_run.verify_sha_pin(SHA, bad)

    def test_checkout_uses_fresh_clone_never_worktree_and_refuses_moved_head(self):
        calls = []

        def fake_run(argv, cwd=None, check=True):
            calls.append(argv)
            if "rev-parse" in argv:
                return SimpleNamespace(stdout=OTHER + "\n", stderr="", returncode=0)
            return SimpleNamespace(stdout="", stderr="", returncode=0)

        with tempfile.TemporaryDirectory() as td:
            with patch.object(ci_pr_run, "_run", side_effect=fake_run):
                with self.assertRaises(ValueError):
                    ci_pr_run.checkout_pr_clone("https://github.com/o/r.git", "main", 42, SHA, Path(td) / "clone")
        self.assertTrue(any("init" in c for c in calls))
        self.assertFalse(any("worktree" in c for c in calls))
        self.assertFalse(any("checkout" in c for c in calls))

    def test_isolated_env_strips_tokens_and_operator_home(self):
        with tempfile.TemporaryDirectory() as td:
            env = ci_pr_run.build_isolated_env(
                Path(td),
                base_env={"PATH": "/usr/bin", "GH_TOKEN": "secret", "HOME": "/Users/op", "SSH_AUTH_SOCK": "/tmp/sock"},
            )
            self.assertNotIn("GH_TOKEN", env)
            self.assertNotIn("SSH_AUTH_SOCK", env)
            self.assertNotEqual(env["HOME"], "/Users/op")
            self.assertIn("ZIG_GLOBAL_CACHE_DIR", env)

    def test_docker_sandbox_wrapper_disables_network_and_caps(self):
        with tempfile.TemporaryDirectory() as td:
            clone = Path(td) / "repo"
            clone.mkdir()
            wrap = ci_pr_run.make_sandbox_wrapper(clone, Path(td), docker_image="ubuntu:24.04")
            cmd = wrap(["python3", "tools/pr_check.py"], clone)
            self.assertIn("--network=none", cmd)
            self.assertIn("--cap-drop=ALL", cmd)

    def test_comment_never_echoes_pr_stdout_summaries(self):
        meta = {"number": 42, "head_sha": SHA, "author": "dev", "title": "Fix"}
        res = [ci_local.StepResult("metal-kernel-contract", "PASS", 0, 12.3, "zig build",
                                   detail="leaked detail", summaries=("SUMMARY ghp_secret_token",))]
        body = ci_pr_run.format_pr_comment(meta, "metal", res, "macos", "0.17.0")
        self.assertNotIn("ghp_secret_token", body)
        self.assertNotIn("SUMMARY", body)
        self.assertNotIn("leaked detail", body)
        self.assertIn("**PASS**", body)

    def test_main_refuses_unsandboxed_host_without_explicit_flag(self):
        with self.assertRaises(SystemExit) as ctx:
            ci_pr_run.main(["--pr", "42", "--sha", SHA, "--suite", "fast"])
        self.assertEqual(ctx.exception.code, 2)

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
