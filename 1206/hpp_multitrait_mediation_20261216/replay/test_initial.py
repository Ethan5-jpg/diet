"""Regression tests for the separate check of the early diary receipt."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json
import hashlib

import compare_initial as c


class TestHistory(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        self.x, self.y = root/"first", root/"clean"
        old = hashlib.sha256(b"old").hexdigest()
        with_old = patch.object(c, "OLD", old)
        with_old.start()
        self.addCleanup(with_old.stop)
        (self.x/"source_history").mkdir(parents=True)
        (self.x/"source_history"/("diary.py."+old)).write_bytes(b"old")
        for p in [self.x, self.y]:
            (p/"exploratory").mkdir(parents=True)
            self.save(p/"exploratory"/"diary_checked.json", c.sha(c.STUDY/"diary.py"), .1)
        self.f = self.x/"exploratory"/"diary.json"
        self.save(self.f, old, .1)

    def save(self, file, code, value):
        file.write_text(json.dumps(dict(code=code, seconds=1., results={"result": value})))

    def test_pass(self):
        c.history(self.x, self.y)

    def test_changed_value(self):
        self.save(self.f, c.OLD, .11)
        with self.assertRaisesRegex(ValueError, "numeric difference"):
            c.history(self.x, self.y)

    def test_unexpected_file(self):
        (self.x/"exploratory"/"other.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "unexpected historical"):
            c.history(self.x, self.y)

    def test_unverified_code(self):
        self.save(self.f, "wrong", .1)
        with self.assertRaisesRegex(ValueError, "diary version"):
            c.history(self.x, self.y)
