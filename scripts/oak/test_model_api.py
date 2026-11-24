import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_api import ROLES, check_profile, load_profiles, main, read_key
from schema_api import prepare, send
from test_oak import DRAFT, REQUEST


EXAMPLE_PROFILES = Path(__file__).resolve().parents[2] / 'config' / 'oak-models.example.json'


class RoleApiTests(unittest.TestCase):
    def test_private_file_and_status_do_not_expose_credentials(self):
        profiles = load_profiles(EXAMPLE_PROFILES)
        names = [profile["key_env"] for profile in profiles.values()]
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            keys = Path(temp) / "keys.env"
            keys.write_text(f'{names[0]}="sample-schema-key"\n{names[1]}=\n', encoding="utf-8")
            self.assertEqual(read_key(names[0], keys), "sample-schema-key")
            self.assertIsNone(read_key(names[1], keys))
            stdout = io.StringIO()
            with patch("sys.argv", ["model_api", "--api-config", str(EXAMPLE_PROFILES), "--keys-file", str(keys)]), contextlib.redirect_stdout(stdout):
                main()
            self.assertNotIn("sample-schema-key", stdout.getvalue())
            self.assertIn("schema: deepseek-v4-pro", stdout.getvalue())
            self.assertIn("composition: deepseek-flash", stdout.getvalue())
            self.assertEqual(len({profiles[role]["key_env"] for role in ROLES}), 4)
            self.assertNotEqual(profiles["answer"]["key_env"], profiles["baseline_answer"]["key_env"])
            with self.assertRaises(ValueError):
                check_profile({**profiles["schema"], "base_url": "https://key@api.example.org"})

    def test_schema_dispatch_binds_profile_and_is_one_shot(self):
        profile = {**load_profiles()["schema"], "base_url": "https://api.example.org/v1", "model": "test-flash"}
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            root = Path(temp)
            keys = root / "keys.env"
            keys.write_text(f"{profile['key_env']}=schema-token\n", encoding="utf-8")
            request = root / "source.json"
            request.write_text(json.dumps({**REQUEST, "max_tokens": 8192,
                                           "response_format": {"type": "json_object"}}), encoding="utf-8")
            out = root / "out"
            approved = prepare(request, out, profile, 16384)
            raw = json.dumps({"model": "test-flash", "choices": [{"finish_reason": "stop",
                "message": {"content": json.dumps(DRAFT)}}]}).encode()
            with patch("schema_api.post_completion", return_value=raw) as post:
                with self.assertRaisesRegex(ValueError, "Approval digest mismatch"):
                    send(out, "0" * 64, keys)
                post.assert_not_called()
                send(out, approved, keys)
                with self.assertRaises(FileExistsError):
                    send(out, approved, keys)
                self.assertEqual(post.call_count, 1)
                self.assertEqual(post.call_args.args[0], profile)
                self.assertEqual(json.loads(post.call_args.args[1])["max_tokens"], 16384)
            self.assertTrue((out / "draft.json").is_file())
