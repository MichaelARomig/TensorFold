"""Unit tests for tools/ci_command.py parser, authorization, and injection controls."""
import unittest
import ci_command

SHA = "a" * 40


class CiCommandTests(unittest.TestCase):
    def test_ignores_ordinary_comments_and_non_directive_mentions(self):
        self.assertIsNone(ci_command.parse_comment("Looks good!"))
        self.assertIsNone(ci_command.parse_comment("Can someone run /ci cuda-compile on this?"))
        self.assertIsNone(ci_command.parse_comment("/ci-other fast"))

    def test_parses_valid_targets_sms_and_sha_prefix(self):
        cmd = ci_command.parse_comment("/ci")
        self.assertEqual(cmd, ci_command.Command("fast", ci_command.DEFAULT_SMS, ""))
        cmd2 = ci_command.parse_comment("/ci cuda-compile sm=120,121,120 aaaaaaa\nThanks!")
        self.assertEqual(cmd2, ci_command.Command("cuda-compile", "120,121", "aaaaaaa"))

    def test_rejects_bad_targets_shell_metachars_and_unknown_sms(self):
        bad_inputs = [
            "/ci unknown",
            "/ci cuda-compile sm=999",
            "/ci cuda-compile sm=120;whoami",
            "/ci fast $(id)",
            "/ci fast aaaaaaa bbbbbbb",
        ]
        for body in bad_inputs:
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    ci_command.parse_comment(body)

    def test_authorization_enforces_roles_permissions_and_sha_pin(self):
        fast = ci_command.parse_comment("/ci fast aaaaaaa")
        gpu = ci_command.parse_comment("/ci cuda-gpu")
        ok = ci_command.authorize(fast, "COLLABORATOR", "triage", SHA)
        self.assertEqual(ok["authorized"], "true")
        self.assertEqual(ok["sha"], SHA)
        with self.assertRaises(ValueError):
            ci_command.authorize(gpu, "COLLABORATOR", "triage", SHA)
        ok_gpu = ci_command.authorize(gpu, "OWNER", "admin", SHA)
        self.assertEqual(ok_gpu["target"], "cuda-gpu")
        with self.assertRaises(ValueError):
            ci_command.authorize(fast, "CONTRIBUTOR", "read", SHA)
        with self.assertRaises(ValueError):
            ci_command.authorize(fast, "OWNER", "admin", "b" * 40)


if __name__ == "__main__":
    unittest.main()
