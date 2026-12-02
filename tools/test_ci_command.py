"""Unit tests for tools/ci_command.py strict 40-char SHA, write+ auth, and injection controls."""
import unittest
import ci_command

SHA = "a" * 40
OTHER = "b" * 40


class CiCommandTests(unittest.TestCase):
    def test_ignores_ordinary_comments_and_non_directive_mentions(self):
        self.assertIsNone(ci_command.parse_comment("Looks good!"))
        self.assertIsNone(ci_command.parse_comment("Can someone run /ci cuda-compile on this?"))
        self.assertIsNone(ci_command.parse_comment("/ci-other fast " + SHA))

    def test_parses_valid_targets_with_full_40_char_sha(self):
        for target in ("fast", "full", "cuda-compile"):
            cmd = ci_command.parse_comment(f"/ci {target} {SHA}\nThanks!")
            self.assertEqual(cmd, ci_command.Command(target, SHA))

    def test_rejects_missing_short_sha_cuda_gpu_and_shell_metachars(self):
        bad_inputs = [
            "/ci",
            "/ci fast",
            "/ci fast aaaaaaa",
            "/ci fast " + ("a" * 39),
            f"/ci cuda-gpu {SHA}",
            f"/ci unknown {SHA}",
            f"/ci cuda-compile sm=120 {SHA}",
            f"/ci fast {SHA} extra",
            "/ci fast $(id)",
        ]
        for body in bad_inputs:
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    ci_command.parse_comment(body)

    def test_authorization_requires_write_or_higher_and_exact_sha_match(self):
        cmd = ci_command.parse_comment(f"/ci cuda-compile {SHA}")
        ok = ci_command.authorize(cmd, "COLLABORATOR", "write", SHA)
        self.assertEqual(ok["authorized"], "true")
        self.assertEqual(ok["label"], "ci:cuda-compile")
        self.assertEqual(ok["sha"], SHA)
        for bad_perm in ("triage", "read", "none"):
            with self.assertRaises(ValueError):
                ci_command.authorize(cmd, "COLLABORATOR", bad_perm, SHA)
        with self.assertRaises(ValueError):
            ci_command.authorize(cmd, "CONTRIBUTOR", "write", SHA)
        with self.assertRaises(ValueError):
            ci_command.authorize(cmd, "OWNER", "admin", OTHER)


if __name__ == "__main__":
    unittest.main()
