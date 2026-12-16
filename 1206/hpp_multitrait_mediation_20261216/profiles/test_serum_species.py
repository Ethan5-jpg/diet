import unittest
import serum_species as h
import pandas as pd
import numpy as np


class SpeciesTests(unittest.TestCase):
    def test_masked_partition(self):
        names=["lipid:"+k for k in ["tag_49:2","tag_56:3","fa_18:0","fa_16:0","cer_2","cer_3"]]
        spec=names,np.array([[-3]*6,[3]*6,[0]*6,[1]*6]),np.ones(6),301
        w=pd.DataFrame(np.ones((2,6)),columns=names)
        w.iloc[1,2]=np.nan
        groups,a,u,c=h.class_parts([w,w*2],spec)
        self.assertEqual(a.sum(0).tolist(),[2,2,2])
        self.assertFalse(groups["minus_prior"][0])
        self.assertTrue((groups["split1"]!=groups["split2"]).all())
        self.assertEqual((u@a)[1,0,1],1.)
        self.assertEqual((u@a)[0,1,1],4.)
        self.assertEqual(c.sum(),22)

    def test_additive(self):
        rng=np.random.default_rng(702)
        n=90
        t=pd.DataFrame({h.FAM:np.arange(n),"micro":rng.normal(size=n),
                        "x_predicted":rng.normal(size=n),"age_calendar_years":rng.normal(54,7,n),
                        "sex_code":rng.integers(2,size=n),"gut_date":pd.Timestamp("2020-01-01"),
                        "y1":pd.Timestamp("2022-01-01")})
        u=rng.normal(size=(n,2,6))
        t["serum0"],t["serum1"]=u.sum(2).T
        out=h.contribution(t,u,np.repeat(np.eye(3),2,axis=0))
        for page in out.values():
            self.assertAlmostEqual(sum(page[k]["ab"] for k in h.CLASSES),page["total"]["ab"])
        t.loc[0,"serum0"]+=.01
        with self.assertRaises(ValueError):
            h.contribution(t,u,np.repeat(np.eye(3),2,axis=0))

    def test_multiplicity(self):
        u={"one":dict(tests={k:dict(joint=.01) for k in h.m.TESTS}),"missing":{}}
        h.adjust(u)
        self.assertAlmostEqual(u["one"]["tests"]["change"]["holm"],.06)
        self.assertAlmostEqual(u["one"]["tests"]["change"]["q"],.02)
