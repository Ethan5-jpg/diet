import unittest
import product_oof as p
import tg_times as t
import pandas as pd
import numpy as np


class Measurement(unittest.TestCase):
    def test_no_reference_at_prediction(self):
        r=np.random.default_rng(2123)
        c=r.normal(size=(54,4))
        v=r.normal(size=(54,5))
        g=np.arange(54)//2
        changed=v.copy()
        changed[:2,1::2]+=5.
        for clip in (True,False):
            x=p.run(c,v,g,clip,.1)
            y=p.run(c,changed,g,clip,.1)
            np.testing.assert_allclose(x[:2,3:7],y[:2,3:7])
            self.assertGreater(np.sum(np.abs(x[:2,1]-y[:2,1])),.01)

    def test_dates(self):
        s=pd.Timestamp("2020-02-16")
        u=pd.DataFrame(dict(gut_date=[s]),index=[10])
        z=pd.DataFrame({t.PID:10,"tg":[.9,1.,4.,20.],"date":s+pd.to_timedelta([89,90,1095,1096],"D")})
        r=t.multiple(u,z)
        self.assertEqual(r.n.iloc[0],2)
        self.assertAlmostEqual(r["mean"].iloc[0],2.)
        self.assertEqual(r["last"].iloc[0],4.)


if __name__=="__main__":
    unittest.main()
