import pe_core as p
import pe_calendar as cal
import pe_longitudinal as ln
import numpy as np
import pandas as pd
import unittest


class Paired(unittest.TestCase):
    def test_lipid(self):
        self.assertEqual(cal.assay_fields(["lipid:pe_34:2","lipid:pe_36:1"]),["pe_34:2","pe_36:1"])

    def test_history(self):
        days=pd.date_range("2020-02-01",periods=5)
        q=pd.DataFrame({p.co.STABLE:[0,1,2,-1,2],"question":days})
        t=pd.DataFrame({"gut_date":days[4],"first":days[2]},index=range(5))
        prior,early,d=ln.history(t,q)
        self.assertEqual(list(prior),[True,True,True,False,False])
        self.assertEqual(d[early].tolist(),[0.,1.])

    def test_distinguish(self):
        n=152
        rng=np.random.default_rng(33)
        d=rng.binomial(1,.4,n).astype(float)
        g=np.arange(n)//2
        a=pd.DataFrame({"fiber":rng.normal(size=n)})
        b=a.copy()
        b["fiber"]+=rng.normal(size=n)+d*.5
        r=ln.change(a,b,np.ones((n,1)),d,g)["fiber"]
        self.assertAlmostEqual(r["changed"][2]-r["stable"][2],r["change"]["beta"])
        self.assertAlmostEqual(r["last"]["beta"]-r["first"]["beta"],r["change"]["beta"])
