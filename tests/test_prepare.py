import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ar_mpp import prepare
from ar_mpp.data.download import download_if_missing


class PrepareTests(unittest.TestCase):
    @patch("ar_mpp.data.download.urllib.request.urlopen")
    def test_verify_before_publishing_and_reuse(self, fetch):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data" / "sample.csv"
            digest = hashlib.sha256(b"complete").hexdigest()
            fetch.side_effect = [
                io.BytesIO(b"partial"),
                TimeoutError(),
                io.BytesIO(b"complete"),
            ]
            for error in (ValueError, TimeoutError):
                with self.assertRaises(error):
                    download_if_missing(path, digest)
                self.assertEqual(list(path.parent.iterdir()), [])
            download_if_missing(path, digest)
            download_if_missing(path, digest)
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual(path.read_bytes(), b"complete")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                prepare(path)
            self.assertEqual(path.read_bytes(), b"complete")
