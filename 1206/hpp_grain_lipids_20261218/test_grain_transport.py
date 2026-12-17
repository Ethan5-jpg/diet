import unittest
import numpy as np
import pandas as pd
import grain_transport as t


class TestTransport(unittest.TestCase):
    def test_dual(self):
        rng=np.random.default_rng(68)
        def sample(n):
            x=rng.normal(size=n)
            z=rng.normal(size=n)
            m=rng.normal(size=(n,2))+.25*x[:,None]+.12*z[:,None]
            return dict(c=np.c_[np.ones(n),z],x=pd.DataFrame(dict(bread=x,whole=(x>0).astype(float))),
                        logs=m,family=np.arange(n))
        a,b=sample(88),sample(350)
        y=rng.normal(size=(88,2))
        y[:5,0]=np.nan
        for key in ("bread","whole"):
            base=t.refit(t.paired_rows(a,key,y),t.paired_rows(b,key),np.arange(88),
                         np.arange(350),key=="whole")
            self.assertTrue(np.allclose(base[10]-base[9],base[7]))
            self.assertTrue(np.allclose(base[12]-base[11],base[8]))
            est=t.med.paths(a["c"][5:],a["x"][key].to_numpy()[5:],a["logs"][5:],y[5:],key=="whole")
            for i,k in ((6,"ab"),(8,"index"),(11,"at_low"),(12,"at_high")):
                self.assertTrue(np.allclose(base[i],[est[j+"."+k] for j in ("E","B","sum","difference")]))
