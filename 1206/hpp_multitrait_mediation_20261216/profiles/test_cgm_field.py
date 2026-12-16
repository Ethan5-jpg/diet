from unittest import TestCase
import numpy as np
import pandas as pd
import cgm_field as c
from test_sweep import cohort
from paths import path


def sample(n,seed):
    d,y=cohort(n,seed)
    g=np.random.default_rng(seed+41)
    d["fatmass"]=-.8*d.gut_fiber+g.normal(size=n)
    t=y[["meanCGM"]].copy()
    t["cgm:base"]=d.gut_fiber+g.normal(size=n)*.2
    t["cgm:second"]=g.normal(size=n)
    t["daySD"]=g.normal(size=n)
    t.loc[t.index[::7],"daySD"]=np.nan
    t["cgm:sparse"]=np.nan
    return d,t


class Field(TestCase):
    def test_training_only(self):
        d,y=sample(620,19)
        a=c.nominate(d,y,"fiber")
        self.assertEqual(a["target"],"cgm:base")
        self.assertNotIn(c.MEAN,a["all"])
        self.assertNotIn("cgm:sparse",a["all"])
        d.loc[0,"role"]="outside"
        with self.assertRaisesRegex(ValueError,"discovery only"):
            c.nominate(d,y,"fiber")

    def test_exact_overlap(self):
        d,y=sample(620,57)
        d["zz"]=y.daySD
        s=d.dropna(subset=["zz"])
        z,_,u=c.paired(d,"fiber",d.zz.to_numpy())
        fixed=path(s,"fiber","gut_fiber","fatmass",device=True)
        alt=path(s,"fiber","gut_fiber","zz",device=True)
        self.assertEqual(z["n"],len(s))
        self.assertAlmostEqual(z["gap"],abs(fixed["ab"])-abs(alt["ab"]))
        np.testing.assert_allclose(u.sum(0),0,atol=1.e-9)
        self.assertIsNone(c.paired(d,"fiber",np.zeros(len(d))))

    def test_pairs_and_ranking(self):
        tr,y=sample(660,17)
        names={x:c.nominate(tr,y,x) for x in c.DIETS}
        weights=c.s.learn(tr,y,["cgm"])
        results={}
        for i,role in enumerate(c.s.EVAL):
            d,t=sample(550,66+i)
            d["role"]=role
            z=c.evaluate(d,t,names,weights,23+i,draws=399)
            self.assertEqual(z["comparisons"],10)
            self.assertEqual(z["focused"],6)
            self.assertGreater(z["critical"],1.96)
            results[role]=z
        r=c.shared(results)
        for v in r.values():
            self.assertFalse(set(v["fat"]).intersection(v["cgm"]))
