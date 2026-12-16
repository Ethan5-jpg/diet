"""Tests for comparing two runs without exposing training records."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_runs import compare, paper_files


class Results(unittest.TestCase):
    def test_exclusions(self):
        d = dict(x=[.5, 3, True, "candidate"], seconds=50., selection_sha256="a"*64)
        self.assertEqual(compare(d, dict(d, seconds=26., selection_sha256="b"*64)), 3)
        compare(d, dict(d, x=[.50000000001, 3, True, "candidate"]))
        for bad in [[.501, 3, True, "candidate"], [.5, 3, 1, "candidate"], [.5, 3, False, "candidate"],
                    [.5, 3, True, "other"], [.5, 3], None]:
            with self.assertRaises(ValueError):
                compare(d, dict(d, x=bad))
        with self.assertRaises(ValueError):
            compare({"x": 1.}, {"z": 1.})

    def test_plots_require_identical_rounding(self):
        with TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            a, b = Path(root)/"a", Path(root)/"b"
            for path, value in ((a, ".1"), (b, ".1000000001")):
                d = path/"paper"
                d.mkdir(parents=True)
                (d/"table_stats.csv").write_text("x\n"+value+"\n")
                (d/"plot_constraint.txt").write_text("a 0.1")
            paper_files(a, b)
            (a/"paper/plot_constraint.txt").write_text("a 0.2")
            with self.assertRaisesRegex(ValueError, "plot mismatch"):
                paper_files(a, b)


if __name__ == "__main__":
    unittest.main()
