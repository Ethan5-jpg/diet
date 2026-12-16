"""Local checks for locks, pairing and replay, using temporary synthetic inputs."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import audit
import evidence
import workflow as w
import integrity
from atlas import combine
from inventory import FAM, PID, ROLE, sha, write
from phenotypes import FUTURE, PANEL, ROLE_NAME
from replicate import summarize


@contextmanager
def folder():
    with tempfile.TemporaryDirectory() as scratch:
        f = Path(scratch)
        s = f/"code"/"example"
        s.mkdir(parents=True)
        p = f/"work"
        (s/"main.py").write_bytes(b"print(123)\n")
        from hashlib import sha256
        digest = sha256(integrity.source_manifest(s)).hexdigest()
        with patch.multiple(w, STUDY=s, WORK=p, PROJECT=f/"project", RAW=f/"data"), \
              patch.dict(os.environ, {"W": str(p)}), patch.dict(integrity.PINS, {s.name: digest}), \
              redirect_stdout(io.StringIO()):
            yield s, p


class Replay(unittest.TestCase):
    def test_manifest(self):
        with folder() as (s, p):
            w.sources()
            (s/"main.py").write_bytes(b"print(2)\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                w.sources()
            (s/"unexpected.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                w.sources()

    def test_destination_and_resume(self):
        with folder() as (s, p):
            with patch.object(w, "WORK", s/"data"):
                with self.assertRaisesRegex(ValueError, "private"):
                    w.destination(False)
            w.destination(False)
            with self.assertRaisesRegex(ValueError, "fresh"):
                w.destination(False)
            w.destination(True)
            w.do("step1", ["main.py"])
            w.do("step1", ["main.py"], resume=True)
            with self.assertRaisesRegex(ValueError, "configuration"):
                w.do("step1", ["other.py"], resume=True)
            fname = p/"reproduction"/w.get(p/"reproduction/step1.json")["log"]
            fname.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "log"):
                w.do("step1", ["main.py"], resume=True)

    def test_meal_reference(self):
        with folder() as (s, p):
            with self.assertRaisesRegex(ValueError, "meal-reference"):
                w.meal_reference()
            a = s.parent.parent/"meal_cgm_exploration"
            b = s.parent/"hpp_meal_partition_20261206"/"reference"
            for root in (a, b):
                for item in ["config/default.json", "hppmeal/cgm.py"]:
                    f = root/item
                    f.parent.mkdir(parents=True)
                    f.write_bytes(b"{}")
                self.assertEqual(w.meal_reference(), root.resolve())
            self.assertEqual(w.meal_reference(a), a.resolve())

    def test_stage_order(self):
        with folder() as (s, work):
            order = []
            def keep(phase, cmd, resume=False):
                order.append(phase)
            flags = type("Options", (), dict(resume=False, skip_legacy=False, meal_reference=None))
            with patch.object(w, "do", keep), patch.object(w, "seal", lambda *a: "seal"), \
                    patch.object(w, "meal_reference", lambda *a: s):
                w.reproduce(flags)
            self.assertEqual(len(order), len(set(order)))
            for sequence in [
                ["unit", "inventory", "features", "scores", "discovery", "fixed", "breadth",
                 "screen", "selection_check", "reserved", "outside", "prospective", "prospective_validate"],
                ["repeat_inputs", "layers", "longitudinal", "attrition", "calendar_support"],
                ["layers", "body_score", "body_refit", "lipid_family", "evidence", "figures", "constraint_figure"],
                ["characteristics", "pair_coverage", "pair_overlap", "residual_check", "pressure_check", "legacy"]]:
                indices = [order.index(k) for k in sequence]
                self.assertEqual(indices, sorted(indices))
            self.assertEqual(order[-1], "audit")

    def test_candidates(self):
        public = dict(selected=[["x", "m", "y"]], paths=50, traits=10, bh05_paths=1, bh05_traits=1,
                      selection_sha256="0"*64)
        private = dict(selected=[dict(x="x", m="m", y="y")], tests=50, endpoints=10, bh=1, bh_endpoints=1)
        w.rebind(public, private)
        for bad in [dict(private, bh=2), dict(private, selected=[dict(y="z", m="m", x="x")])]:
            with self.assertRaises(ValueError):
                w.rebind(public, bad)
        with folder() as (s, p):
            (p/"discovery").mkdir(parents=True)
            (p/"reproduction").mkdir()
            write(p/"discovery/selection.json", private)
            expected = integrity.digest(integrity.extract(private, False))
            with patch.object(integrity, "CHOICES", (expected, "other")):
                lock = Path(w.seal())
                self.assertEqual(w.get(lock)["selection_sha256"], sha(p/"discovery/selection.json"))
                self.assertFalse((s/"selection.json").exists())
                self.assertEqual(w.seal(), str(lock))
            with self.assertRaisesRegex(ValueError, "candidate"):
                w.seal()


        dated = dict(tests=15, traits=4, bh=0, candidate_paths=[["a", "b", "c", "d"]])
        w.rebind(dated, dict(summary=dated), True)
        with self.assertRaises(ValueError):
            w.rebind(dated, dict(summary=dict(dated, candidate_paths=[])), True)

    def test_role_summary(self):
        with folder() as (s, p):
            p.mkdir()
            (s/"replicate.py").write_bytes(b"# test\n")
            (p/"selected.parquet").write_bytes(b"SYNTHETIC\n")
            z = dict(n=220, families=130, a=.3, b=.2, ab=.06, total=.20, direct=.14,
                     pa=.0002, pb=.003, joint=.003, ci_ab=[.02, .12])
            first = {"visit": {n: deepcopy(z) for n in PANEL}, "ordered": {n: deepcopy(z) for n in FUTURE}}
            rows = [dict(z, x="x", m="m", y="y"+str(i)) for i in range(8)]
            expected = {"selected": [[row[k] for k in ["x", "m", "y"]] for row in rows]}
            write(p/"fixed.json", first)
            held = deepcopy(rows)
            held[0] = dict(x="x", m="m", y="y0", families=60, joint=1., status="low support")
            out, selected = summarize(first, deepcopy(first), rows, held)
            out.update(selected=selected, selection_sha256="lock", script=sha(s/"replicate.py"),
                       selected_sha256=sha(p/"selected.parquet"))
            write(p/"replication.json", out)
            with patch.object(audit, "STUDY", s), patch.object(audit, "candidate_lock", return_value=expected):
                audit.role_result(p, "lock")
                out["selected"][1]["global_holm"] = .01
                with patch.object(audit, "get", lambda f: out if f.name == "replication.json" else w.get(f)):
                    with self.assertRaisesRegex(ValueError, "Holm"):
                        audit.role_result(p, "lock")

    def test_family_and_dates(self):
        role = ["discovery"]*5 + ["reserved", "outside"]
        d = pd.DataFrame(dict(role=role, cv_fold=[0, 1, 2, 3, 4, None, None],
                              **{FAM: np.arange(7), PID: np.arange(7), ROLE: [ROLE_NAME[k] for k in role]}))
        d["last"] = pd.Timestamp("2021-02-01")
        d["gut_date"] = pd.Timestamp("2021-02-02")
        for k in FUTURE:
            d["next_"+k] = 1.
            d["next_"+k+"_date"] = pd.Timestamp("2021-02-03")
        d["r_ordered"] = True
        d["r_first"] = pd.Timestamp("2022-01-12")
        d["r_last"] = pd.Timestamp("2022-01-18")
        d["r_gap"] = 365
        d["r_gut_date"] = pd.Timestamp("2022-02-02")
        with patch.object(audit, "joined", lambda: d), redirect_stdout(io.StringIO()):
            audit.population_checks()
            d.loc[1, "next_bmi_date"] = d.gut_date.iloc[1]
            with self.assertRaisesRegex(ValueError, "dates"):
                audit.population_checks()
            d.loc[0, FAM] = 6
            with self.assertRaisesRegex(ValueError, "units"):
                audit.population_checks()

    def test_simultaneous_pairs(self):
        z = dict(n=255, families=190, target=-.11, anchor=.01, gap=.10, gap_ci=[.015, .17], gap_sim=[.01, .18],
                 minus_sim=[-.18, -.04], plus_sim=[-.15, -.02])
        r = dict(pairs={k: deepcopy(z) for k in PANEL[3:]})
        r["pairs"]["waist"]["plus_sim"] = [-.15, .01]
        r["pairs"]["bmi"]["gap_sim"] = [-.03, .2]
        with patch.object(evidence, "role_results", lambda role: r):
            rows = list(evidence.rows_pairs())
            self.assertEqual(len(rows), 15)
            for row in rows:
                self.assertEqual(row["larger"], row["endpoint"] not in ("bmi", "waist"))

    def test_atlas_does_not_shrink(self):
        cols = ["x", "m", "y", "model"]
        prior = pd.DataFrame(dict(x="x", m="m", y=["y", "z"], source=["s1", "s2"]))
        h = prior.assign(model="main", a=.4, b=.2, ab=.08, joint=.001).drop(columns="source").set_index(cols)
        roles = {r: h.add_suffix("_"+r) for r in ["d", "r", "o"]}
        roles["o"].loc[("x", "m", "z", "main"), "a_o"] = -.4
        r = combine(prior, roles)
        self.assertEqual(len(r), 4)
        self.assertEqual(r.complete.sum(), 2)
        self.assertEqual((r.common == 1).sum(), 3)
        self.assertAlmostEqual(r.holm.min(), .004)


if __name__ == "__main__":
    unittest.main()
