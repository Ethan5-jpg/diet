import unittest
import pe_core as p
import pe_records as rd
import pe_diary as di
import numpy as np
import pandas as pd
from types import SimpleNamespace


class Checks(unittest.TestCase):
    def test_outcome_boundary(self):
        t=pd.DataFrame({"y1":pd.to_datetime(["2022-02-01"])},index=[6])
        q=pd.DataFrame({p.PID:6,"research_stage":p.co.AWAY,"date":pd.date_range("2022-02-01",periods=4),
            "energy_kcal":[1000,2000,1000,3000],"fiber_g":[1,10,4,15],"density":[1,5,4,5]})
        self.assertAlmostEqual(rd.summaries(t,q,lo=1).density.iloc[0],14/3.)
        self.assertAlmostEqual(rd.summaries(t,q).ratio.iloc[0],30/7.)
        self.assertTrue(rd.summaries(t,q,hi=-1).density.isna().all())

    def test_comparison(self):
        rng=np.random.default_rng(4536)
        n=92
        raw=rng.normal(size=(n,4))
        c=np.c_[np.ones(n),rng.normal(size=(n,3))]
        g=np.arange(n)//2
        x=raw[:,0]
        z=raw[:,3]
        b=rng.normal(size=n)
        d=rng.binomial(1,.5,size=n).astype(float)
        y=rng.normal(size=(n,2))
        y[:,1]+=b*z*d*4.
        r=SimpleNamespace(t=pd.DataFrame({"x_predicted":x}),g=g,c=c,d=d,y=y,
                          a=SimpleNamespace(raw=raw),sel=np.ones(n,bool))
        v=di.compare(r,pd.DataFrame({"density":b}))
        self.assertEqual(v["nf"],46)
        self.assertGreater(v["rows"]["change"]["diary"]["gap"]["beta"],.5)
        self.assertGreater(v["rows"]["change"]["difference"]["beta"],.5)
