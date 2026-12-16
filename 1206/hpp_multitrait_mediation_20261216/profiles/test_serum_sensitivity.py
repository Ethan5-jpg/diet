import unittest
import serum_sensitivity as a
import numpy as np
import pandas as pd
from unittest.mock import patch


class SensitivityTests(unittest.TestCase):
    def data(self):
        r=np.random.default_rng(801)
        n=126
        t=pd.DataFrame(r.normal(size=(n,4)),columns=["x_predicted","micro","serum0","serum1"])
        t[a.FAM]=np.arange(n)//2
        t["micro"]+=.6*t.x_predicted
        t["serum1"]+=t.serum0+.6*t.micro
        return t,np.ones((n,1))

    def test_held_subjects(self):
        t,c=self.data()
        r=a.test(t,c)
        z=r["tests"]
        self.assertEqual(r["nf"],63)
        self.assertAlmostEqual(r["outcome_adjusted"],z["follow"]["a"]*z["conditioned"]["b"])
        self.assertAlmostEqual(z["change"]["ab"],z["follow"]["ab"]-z["prior"]["ab"])
        with patch.object(a,"DRAWS",12):
            v=a.stability(t,c)
        self.assertAlmostEqual(z["follow"]["ab"],v["follow"]["value"])
        self.assertGreater(v["follow"]["leave_one_family"][0],0.)

    def test_rank_scale(self):
        t,c=self.data()
        r=a.test(t,c,kind="rank")
        t.serum1=np.exp(t.serum1)
        self.assertEqual(r,a.test(t,c,kind="rank"))

    def test_smoking_frequency(self):
        t=pd.DataFrame(np.ones((3,len(a.RISK))),columns=a.RISK)
        t[a.SMOKE]=["No","Yes","Only occasionally"]
        t[a.ALCOHOL]=["Never","One or twice a week","Daily or almost daily"]
        self.assertEqual(a.habits(t)[:,:3].tolist(),[[0,1,0],[1,0,1],[1,0,1]])
