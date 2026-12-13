from __future__ import annotations

from hashlib import sha256
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from backend import rf_archive
from backend.rf_archive import ArchiveSetupError, ensure_rf_archive
from backend import render_start


class RFArchiveStartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.payload = b"verified test archive"
        self.target = Path(self.temp.name) / "rf-v2.zip"
        self.env = {
            "OBSCURA_RF_V2_ARCHIVE": str(self.target),
            "OBSCURA_R2_ACCOUNT_ID": "a" * 32,
            "OBSCURA_R2_BUCKET": "private-models",
            "OBSCURA_R2_OBJECT_KEY": "obscura/rf-v2.zip",
            "OBSCURA_R2_ACCESS_KEY_ID": "test-access-key",
            "OBSCURA_R2_SECRET_ACCESS_KEY": "test-secret-key",
        }
        self.size_patch = patch.object(rf_archive, "EXPECTED_ARCHIVE_SIZE", len(self.payload))
        self.hash_patch = patch.object(rf_archive, "EXPECTED_ARCHIVE_SHA256", sha256(self.payload).hexdigest())
        self.size_patch.start()
        self.hash_patch.start()
        self.addCleanup(self.size_patch.stop)
        self.addCleanup(self.hash_patch.stop)

    def make_factory(self, payload=None, *, error=None):
        body = io.BytesIO(self.payload if payload is None else payload)
        client = Mock()
        if error is not None:
            client.get_object.side_effect = error
        else:
            client.get_object.return_value = {"ContentLength": len(body.getvalue()), "Body": body}
        factory = Mock(return_value=client)
        return factory, client, body

    def test_downloads_private_object_verifies_hash_and_sets_exact_file(self):
        factory, client, body = self.make_factory()
        result = ensure_rf_archive(self.env, client_factory=factory)
        self.assertEqual(result, self.target)
        self.assertEqual(result.read_bytes(), self.payload)
        client.get_object.assert_called_once_with(Bucket="private-models", Key="obscura/rf-v2.zip")
        body.close()

    def test_hash_mismatch_fails_and_does_not_leave_partial_or_final_file(self):
        factory, _, _ = self.make_factory(b"x" * len(self.payload))
        with self.assertRaisesRegex(ArchiveSetupError, "SHA-256"):
            ensure_rf_archive(self.env, client_factory=factory)
        self.assertFalse(self.target.exists())
        self.assertEqual(list(Path(self.temp.name).glob("*.download")), [])

    def test_missing_credentials_fails_with_variable_names_only(self):
        env = {"OBSCURA_RF_V2_ARCHIVE": str(self.target)}
        with self.assertRaises(ArchiveSetupError) as raised:
            ensure_rf_archive(env, client_factory=Mock())
        self.assertIn("OBSCURA_R2_ACCESS_KEY_ID", str(raised.exception))
        self.assertNotIn("test-secret-key", str(raised.exception))

    def test_unavailable_storage_fails_safely_and_leaves_no_partial_file(self):
        factory, client, _ = self.make_factory(error=OSError("private transport detail"))
        with self.assertRaisesRegex(ArchiveSetupError, "private R2 storage") as raised:
            ensure_rf_archive(self.env, client_factory=factory)
        self.assertNotIn("private transport detail", str(raised.exception))
        client.get_object.assert_called_once()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(Path(self.temp.name).glob("*.download")), [])

    def test_valid_cached_archive_skips_storage_and_credentials(self):
        self.target.write_bytes(self.payload)
        result = ensure_rf_archive({"OBSCURA_RF_V2_ARCHIVE": str(self.target)}, client_factory=Mock())
        self.assertEqual(result, self.target)

    def test_startup_keeps_api_available_but_points_rf_adapter_at_missing_archive(self):
        seen = {}
        with patch.dict(os.environ, {"PORT": "10000", "OBSCURA_RF_V2_ARCHIVE": str(self.target)}), \
                patch.object(render_start, "ensure_rf_archive", side_effect=ArchiveSetupError("missing R2 variables")), \
                patch.object(render_start.os, "execvp", side_effect=lambda *args: seen.update({"env": os.environ.copy(), "args": args})) as execvp:
            render_start.main()
        self.assertEqual(seen["env"]["OBSCURA_RF_V2_ARCHIVE"], str(self.target))
        self.assertEqual(seen["env"]["PORT"], "10000")
        execvp.assert_called_once_with("gunicorn", ["gunicorn", "--bind", "0.0.0.0:10000", "server:application"])


if __name__ == "__main__":
    unittest.main()
