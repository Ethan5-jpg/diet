import unittest
import fiber_nmr as m
import numpy as np
import pandas as pd


class NMRTests(unittest.TestCase):
    def test_same_day_and_missing(self):
        clock=pd.to_datetime(["2020-11-01","2020-11-02","2020-11-03"])
        rows=pd.DataFrame({"date":clock,m.PID:["z","z","w"],"test":[1,10,100]})
        aligned=m.match(rows,pd.Series(clock[1:],index=["z","a"]))
        self.assertEqual(aligned.loc["z","test"],10)
        self.assertTrue(np.isnan(aligned.loc["a","test"]))
        with self.assertRaises(ValueError):
            m.match(pd.concat([rows,rows]),pd.Series(clock[1:],index=["z","a"]))

    def test_model_centering_and_prediction(self):
        a=np.random.default_rng(120)
        v=a.normal(size=(400,60))
        y=(v[:,0]-v[:,3])*2.
        b,c=m.model(v[:300],y[:300])
        pred=v[300:]@b+c
        self.assertGreater(np.corrcoef(y[300:],pred)[0,1],.9)
        r,d=m.model(v[:300]+3.,y[:300]+9.)
        self.assertTrue(np.allclose((v[300:]+3.)@r+d-9,pred))

    def test_analytic_ratio(self):
        row=pd.DataFrame({k:[1.,2.] for k in ["total_tg","vldl_tg","vldl_p","apob","apoa1","glyca"]})
        row["vldl_tg"]*=3
        a=m.extract(row,[np.zeros(2),np.ones(2)])
        self.assertTrue(np.allclose(a.tg_per_particle,np.log(3.)))
        self.assertTrue((a.apob_apoa1==0).all())
