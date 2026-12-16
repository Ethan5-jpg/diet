"""Check archive validation with small synthetic files only."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import check_bundle as c


def archive(key="summary.txt"):
    data = io.BytesIO()
    with ZipFile(data, "w") as f:
        f.writestr(key, b"synthetic")
    return data.getvalue()


class Bundle(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(c.members(archive(), None, {"summary.txt": b"synthetic"}), 1)
        with self.assertRaisesRegex(ValueError, "archive difference"):
            c.members(archive(), None, {"summary.txt": b"different"})
        with self.assertRaisesRegex(ValueError, "archive contents"):
            c.members(archive(), None, {})

    def test_files(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p/"summary.txt").write_bytes(b"synthetic")
            self.assertEqual(c.members(archive(), p, must=["summary.txt"]), 1)
            with self.assertRaisesRegex(ValueError, "missing main"):
                c.members(archive(), p, must=["other"])
            with self.assertRaisesRegex(ValueError, "wrong member"):
                c.members(archive("../summary.txt"), p)
