import unittest
import pe_windows as w
import pe_core as p
import pandas as pd
import numpy as np


class Windows(unittest.TestCase):
    def test_clock(self):
        t=pd.DataFrame({k:pd.to_datetime(["2020-02-%02d"%v]) for k,v in
                        dict(y0=2,gut_date=5,y1=10,gut2_date=12).items()},index=[9])
        q=pd.DataFrame({p.PID:9,"date":pd.date_range("2020-02-01",periods=14),"research_stage":w.AWAY})
        s=w.schedule(t,q)
        self.assertEqual([s[k].sum() for k in ("preblood","pregut","middle","same","after","chain")],
                         [1,4,4,1,4,0])
        self.assertEqual(w.diet(t,q)["middle"]["three"],"<10")
        t["gut2_date"]=pd.Timestamp("2020-02-09")
        self.assertEqual(int(w.schedule(t,q)["chain"].sum()),3)

    def test_paired_scale(self):
        v=np.array([[1,7],[5,9],[8,4],[2,7]],float)
        z=p.scaled(v)
        self.assertAlmostEqual(np.std(z[:,1],ddof=1),1.)
        self.assertTrue(np.allclose(p.series(z)["change"],np.diff(v).ravel()/v[:,1].std(ddof=1)-
                                    np.diff(v).mean()/v[:,1].std(ddof=1)))

    def test_restriction(self):
        frame=pd.DataFrame({p.co.STABLE:[0,1,2,-3,np.nan]})
        mask,d=p.cs.restrict(frame)
        self.assertEqual(d[mask].tolist(),[0.,1.,1.])
