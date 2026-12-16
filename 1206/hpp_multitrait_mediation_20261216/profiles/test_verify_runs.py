from unittest import TestCase
from pathlib import Path
import json
import tempfile
from unittest.mock import patch
import verify_runs as v


class RunVerification(TestCase):
    def setUp(self):
        base=tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        folder=Path(base.name)
        self.source=folder/"code"
        self.source.mkdir()
        self.root=folder/"private"
        self.root.mkdir()
        self.jobs=v.JOBS[:3]
        for job in self.jobs:
            (self.source/(job.script+".py")).write_text("pass # "+job.script)
        self.populate(self.root)

    def populate(self,root):
        for job in self.jobs:
            d=root/job.folder
            d.mkdir()
            meta={job.code:v.digest(self.source/(job.script+".py"))}
            if job.script=="sweep":
                meta["base"]="core"
            if job.script=="lipid_sets":
                meta["base"]=v.digest(self.source/"sweep.py")
            if job.script=="attenuation":
                meta["parent"]=v.digest(root/"lipid_sets/checks.json")
            for name in job.files:
                f=d/(name+".parquet")
                f.write_bytes(b"synthetic")
                meta[name]=v.digest(f)
            (d/job.record).write_text(json.dumps(meta))

    def run_check(self,run=False,root=None):
        return v.audit(root or self.root,"core",run,self.jobs,self.source)

    def test_equivalence_and_changed_output(self):
        second=self.root.parent/"second"
        second.mkdir()
        self.populate(second)
        tree=self.run_check()
        self.assertEqual(len(tree),7)
        self.assertEqual(len(v.compare(tree,self.run_check(root=second))),64)
        f=second/"upf_adjustment/estimates.json"
        f.write_text(f.read_text()+" ")
        with self.assertRaisesRegex(ValueError,"different files"):
            v.compare(tree,self.run_check(root=second))

    def test_script_and_parent_mismatch(self):
        f=self.root/"lipid_sets/checks.json"
        f.write_text(f.read_text()+" ")
        with self.assertRaisesRegex(ValueError,"stale parent"):
            self.run_check()
        (self.source/"sweep.py").write_text("pass # a new version")
        with self.assertRaisesRegex(ValueError,"stale source"):
            self.run_check()

    def test_no_update_on_partial_or_unexpected_content(self):
        with patch.object(v.subprocess,"run") as proc:
            self.run_check(True)
            (self.root/"profiles/new.txt").write_text("unrelated")
            with self.assertRaisesRegex(ValueError,"unexpected file"):
                self.run_check(True)
            proc.assert_not_called()

    def test_output_and_bad_metadata(self):
        f=self.root/"profiles/individual.parquet"
        f.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError,"stale table"):
            self.run_check()
        f.write_bytes(b"synthetic")
        for text in ['{"x": NaN}', '{"y":2,"y":3}', '[]']:
            (self.root/"profiles/checks.json").write_text(text)
            with self.assertRaises(ValueError):
                self.run_check()

    def test_numeric_overflow(self):
        f=self.root/"profiles/checks.json"
        f.write_text(f.read_text()[:-1]+',"coefficient": 2.1e9999}')
        with self.assertRaisesRegex(ValueError,"non-finite JSON number"):
            self.run_check()

    def test_launch_missing_only(self):
        blank=self.root.parent/"blank"
        blank.mkdir()
        with patch.object(v.subprocess,"run",side_effect=RuntimeError("would run")) as proc, patch("builtins.print"):
            with self.assertRaises(ValueError):
                self.run_check(root=blank)
            proc.assert_not_called()
            with self.assertRaisesRegex(RuntimeError,"would run"):
                self.run_check(True,blank)
            self.assertEqual(proc.call_args.kwargs["env"]["W"],str(blank))
            self.assertEqual(proc.call_args.args[0][-1],str(self.source/"sweep.py"))

    def test_coverage(self):
        found={k.stem for k in v.SOURCE.glob("*.py")
               if not k.name.startswith("test_") and k.name!="verify_runs.py"}
        complete=set()
        for job in v.JOBS:
            if job.parent:
                self.assertIn(job.parent,complete)
            self.assertNotIn(job.script,complete)
            complete.add(job.script)
        self.assertEqual(found,complete)
        with self.assertRaises(ValueError):
            v.validate_root(v.BASE)
