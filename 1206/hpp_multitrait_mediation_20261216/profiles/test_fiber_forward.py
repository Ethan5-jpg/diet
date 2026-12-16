import unittest
import fiber_forward as f
import pandas as pd
import numpy as np
from inventory import FAM


class Forward(unittest.TestCase):
    def test_exclude_family(self):
        d=pd.DataFrame({FAM:[0,0,1,2,3,4],"role":["discovery"]*4+["reserved","outside"],
                        "first":1,"last":9,"gut_date":10,"days":4,"fiber":3})
        z=pd.DataFrame({"later":[0,np.nan,np.nan,2,np.nan,np.nan]})
        a,b=f.split(d,{"y":z})
        self.assertEqual(a.tolist(),[False,False,True,False,False,False])
        self.assertEqual(b.sum(),2)
        d.loc[3,"last"]=10
        with self.assertRaises(ValueError):
            f.split(d,{"y":z})

    def test_stable_prevalent_signal(self):
        rng=np.random.default_rng(941)
        n=2000
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        x=rng.normal(size=n)
        m=.8*x+rng.normal(size=n)
        before=m+rng.normal(size=n)
        y=np.column_stack([before,before+.35*rng.normal(size=n)])
        r=f.series(c,x,m,y,np.arange(n)//2)
        self.assertGreater(r["follow"]["ab"],.6)
        self.assertLess(abs(r["conditioned"]["ab"]),.04)
        self.assertLess(abs(r["change"]["ab"]),.04)
        self.assertAlmostEqual(r["follow"]["ab"]-r["prior"]["ab"],r["change"]["ab"])
        y[:,1]+=.55*m
        r=f.series(c,x,m,y,np.arange(n)//2)
        self.assertGreater(r["conditioned"]["ab"],.2)
        self.assertGreater(r["change"]["ab"],.3)

    def test_common_unit(self):
        z=pd.DataFrame({"diary":[1,2,3,4,5,6],"later":[1,2,3,4,5,9]})
        v=f.measures(z,"x","diary")
        self.assertAlmostEqual(v[:,1].std(ddof=1),1)
        self.assertLess(v[:,0].std(ddof=1),.95)
        z["diary"]=0
        with self.assertRaises(ValueError):
            f.measures(z,"tg","diary")

    def test_empty_endpoint_counts(self):
        z=pd.DataFrame({"diary":[1,2],"stool":[1,2],"later":[1,2]})
        t=pd.DataFrame({"m_fwd":[1,2],FAM:[1,2]})
        ans,size,n=f.screen(t,{"a":z})
        self.assertEqual((size,n),(9,0))
        self.assertEqual(ans["unpaired"]["a"]["n"],2)
