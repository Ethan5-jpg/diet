import unittest
import pandas as pd
import numpy as np
import gfiner as d


class TestFiner(unittest.TestCase):
    def test_events(self):
        a=pd.DataFrame(dict(group=["bread","bread","side","cereal","bread","wholebread"],
              full=["white pita","tortilla","mixed noodles","bran with sugar","bun","sourdough"],
              kcal=[50,100,0,200,100,200],fiber=[1.5,0,2,4,6,1]))
        labels,z=d.derive(a)
        self.assertEqual(list(labels),["flat","flat","pasta","cereal_other","roll","whole_loaf"])
        self.assertEqual(list(z.pita),[True,False,False,False,False,False])
        self.assertEqual(list(z.dense3),[True,False,False,False,True,False])
        self.assertTrue(z.cream.iloc[3] and z.bun.iloc[4] and z.sour.iloc[5])

    def test_direct(self):
        n=140
        rng=np.random.default_rng(81)
        x=rng.uniform(size=(n,len(d.l.NAMES)+4))
        w=x[:,d.l.NAMES.index("flat")+1]
        v=w*rng.uniform(size=n)
        y=.2*x[:,0]+.7*v-.1*(w-v)+.01*rng.normal(size=n)
        out=d.estimate(np.ones((n,1)),np.arange(n),x,np.c_[y,-y],{"flat.pita":v})
        r=out["flat.pita"]["est"]["E"]
        self.assertAlmostEqual(r["veg"]["beta"]-r["other"]["beta"],r["diff"]["beta"])
        self.assertAlmostEqual(r["diff"]["beta"],.8,delta=.03)
