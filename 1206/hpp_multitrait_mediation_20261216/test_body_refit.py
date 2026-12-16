from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import body_refit as br

import numpy as np

from body_refit import LABELS, TARGETS, evaluate, setup, train
from body_score import BODY, XS, augment
from paths import path
from refit import resample
from scores import EPS, confounders
from test_body_score import setup as sample


class RefitBody(unittest.TestCase):
    def test_full_receipt_and_resumption(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d)
            src = root/"body_score.json"
            src.write_bytes(b"{}")
            pt = np.ones((2, len(TARGETS), len(LABELS)))
            with patch.multiple(br, ROOT=root/"checks", EXTRA=root), patch.object(br, "prepare", return_value=(0, [1])), \
                 patch.object(br, "verify"), patch.object(br, "draw", return_value=pt), \
                 patch("sys.argv", ["body_refit.py", "--draws", "5"]):
                br.main()
                r = json.loads((br.ROOT/"result_5.json").read_bytes())
                self.assertEqual(r["body_score_digest"], br.sha(src))
                self.assertEqual(r["results"]["reserved"]["fiber_fatmass"]["shift"]["boot"], [1., 1., 1.])
                fp = {k: r[k] for k in ["body_score_digest", "code", "seed"]}
                self.assertEqual(br.chunks(None, pt, 5, False, fp).shape, (5, *pt.shape))
                with self.assertRaisesRegex(ValueError, "prior batch"):
                    br.chunks(None, pt, 5, False, dict(fp, seed=2))

    def test_projection_and_direct_solve(self):
        d, a = sample()
        t = d.loc[d.role.eq("discovery")]
        c = confounders(t, np.ones(len(t), bool))
        logs = np.log(a+EPS)
        sel, w = train(logs[t.index], a[t.index] > 0, t[XS].to_numpy(float), t[BODY].to_numpy(float), c)
        z, _ = augment(d, a)
        z["tag492"], z["mag"] = z.m, z.y
        score = logs[z.index][:, sel]@w
        names = [x+"_"+k for k in ["same", "constrained"] for x in XS]
        for j, name in enumerate(names):
            self.assertAlmostEqual(np.corrcoef(score[:, j], z[name])[0, 1], 1.)
        g, f = setup(z)
        rows = resample(g, np.random.default_rng(12))
        estimates = evaluate(f, score, rows)
        r = z.iloc[rows].reset_index(drop=True)
        for (x, y), h in zip(TARGETS, estimates, strict=True):
            out = dict(zip(LABELS, h))
            for key, name in [("ab", "same"), ("ab_locked", "constrained")]:
                k = path(r, x, x+"_"+name, y, device=y == "mag")
                self.assertAlmostEqual(k["ab"], out[key])


if __name__ == "__main__":
    unittest.main()
