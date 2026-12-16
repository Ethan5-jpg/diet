"""Synthetic identities. No HPP values, filenames or network access required."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from features import ALCOHOL, SMOKE
from inventory import DISC, FAM, HELD, ROLE
from paths import adjusted, bootstrap, design, gram_fit, many, paired, path
from scores import apply_score, confounders, fit_scores, train_score


def sample(n=450):
    rng = np.random.default_rng(41)
    age = rng.uniform(35, 72, n)
    sex = rng.integers(0, 2, n)
    x = .01*age + .4*sex + rng.normal(size=n)
    m = .3*x + .1*sex + rng.normal(size=n)
    y = -.4*m + .05*x + .3*sex + rng.normal(size=n)
    fam = np.arange(n)//2
    return pd.DataFrame(dict(age_calendar_years=age, sex_code=sex, kcal=rng.uniform(600, 3400, n),
        days=rng.integers(3, 12, n), first=pd.to_datetime("2020-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
        x=x, m=m, y=y, meanCGM=y*.4 + rng.normal(size=n), device=rng.integers(0, 2, n).astype(str),
        cv_fold=np.where(fam < 175, fam % 5, np.nan), eligible=True, gut_observed=True,
        **{FAM: fam, ROLE: np.where(fam < 175, DISC, HELD),
           SMOKE: rng.choice(["a", "b", "c"], n), ALCOHOL: "same"}))


class Paths(unittest.TestCase):
    def test_ols_cluster_and_product(self):
        d = sample()
        t, q, v, g, _ = design(d, "x", "m", "y")
        r = many(q, *v.T, g)
        x, m, y = v.T
        def fit(target, *covs):
            # Independent full design and explicit cluster sandwich, also available
            # in the research environment without the optional statsmodels package.
            z = np.column_stack([q, *covs])
            inv = np.linalg.inv(z.T@z)
            b = inv@z.T@target
            err = target-z@b
            ids = np.unique(g)
            score = np.stack([z[g == i].T@err[g == i] for i in ids])
            n, p = z.shape
            h = len(ids)
            var = inv @ (score.T@score) @ inv.T * (h/(h-1)) * ((n-1)/(n-p))
            se = np.sqrt(var.diagonal())
            return SimpleNamespace(params=b, bse=se, pvalues=2*stats.t.sf(np.abs(b)/se, h-1))
        a, b, c = fit(m, x), fit(y, x, m), fit(y, x)
        self.assertAlmostEqual(float(r["ab"][0]), c.params[-1] - b.params[-2], places=10)
        for k, model in [("a", a), ("b", b), ("c", c)]:
            np.testing.assert_allclose(r["p"+k], model.pvalues[-1], rtol=1.e-7)
            np.testing.assert_allclose(r["s"+k], model.bse[-1], rtol=1.e-7)
        self.assertAlmostEqual(float(r["sd"][0]), b.bse[-2], places=10)

    def test_statsmodels_when_installed(self):
        try:
            import statsmodels.api as sm
        except ModuleNotFoundError as exc:
            if exc.name == "statsmodels":
                raise unittest.SkipTest("Optional comparison against statsmodels") from exc
            raise
        _, q, v, g, _ = design(sample(), "x", "m", "y")
        r = many(q, *v.T, g)
        x, m, y = v.T
        def fit(target, *covs):
            return sm.OLS(target, np.column_stack([q, *covs])).fit(
                cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
        a, b, c = fit(m, x), fit(y, x, m), fit(y, x)
        self.assertAlmostEqual(float(r["ab"][0]), c.params[-1] - b.params[-2], places=10)
        for k, model in [("a", a), ("b", b), ("c", c)]:
            np.testing.assert_allclose(r["p"+k], model.pvalues[-1], rtol=1.e-7)
            np.testing.assert_allclose(r["s"+k], model.bse[-1], rtol=1.e-7)
        self.assertAlmostEqual(float(r["sd"][0]), b.bse[-2], places=10)

    def test_family_refit_and_pairing(self):
        d = sample()
        d.loc[[8, 9, 23], "y"] = np.nan
        t, q, v, g, _ = design(d, "x", "m", ["y", "meanCGM"], device=True)
        b = bootstrap(q, v, g, 4, 13)
        w = np.random.default_rng(13).multinomial(g.max()+1, np.full(g.max()+1, 1./(g.max()+1)), size=4)
        for i in range(4):
            ix = np.repeat(np.arange(len(g)), w[i][g])
            x, m, y, a = v[ix].T
            f = np.linalg.lstsq(np.column_stack([q[ix], x]), m, rcond=None)[0][-1]
            for j, endpoint in enumerate([y, a]):
                coef = np.linalg.lstsq(np.column_stack([q[ix], x, m]), endpoint, rcond=None)[0][-1]
                self.assertAlmostEqual(f*coef*x.std()/endpoint.std(), b["ab"][i, j], places=10)
        p = paired(d, "x", "m", "y", draws=41)
        self.assertEqual(p["n"], len(t))
        self.assertAlmostEqual(abs(p["target"])-abs(p["anchor"]), p["gap"])

    def test_no_target_or_family_feedback(self):
        d = sample()
        r = np.random.default_rng(10)
        ab = r.dirichlet(np.ones(25), size=len(d))
        x, _ = fit_scores(d, ab, "gut", "x", "test", save=False)
        for mask in (d.cv_fold.eq(1), d[ROLE].eq(HELD)):
            u = d.copy()
            u.loc[mask, "x"] *= -13
            u["y"] *= -2
            y, _ = fit_scores(u, ab, "gut", "x", "test", save=False)
            np.testing.assert_allclose(x[mask], y[mask])

    def test_multiplicity(self):
        np.testing.assert_allclose(adjusted([.2, .01, .06], size=5), [.6, .05, .24])
        np.testing.assert_allclose(adjusted([.04, .002, .02], "bh"), [.04, .006, .03])


if __name__ == "__main__":
    unittest.main()
