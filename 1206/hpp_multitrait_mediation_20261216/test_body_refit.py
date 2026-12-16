import unittest

import numpy as np

from body_refit import LABELS, TARGETS, evaluate, setup, train
from body_score import BODY, XS, augment
from paths import path
from refit import resample
from scores import EPS, confounders
from test_body_score import setup as sample


class RefitBody(unittest.TestCase):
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
