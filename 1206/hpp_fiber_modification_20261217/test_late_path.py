import unittest
import late_path as lp
import nmr_detail as nm
import numpy as np
import pandas as pd


class Chronology(unittest.TestCase):
    def test_excludes_ties(self):
        start=pd.Timestamp("2019-03-08")
        t=pd.DataFrame(dict(gut_date=[start],gut2_date=[start+pd.Timedelta(700,"d")]),index=[20])
        df=pd.DataFrame({lp.PID:20,"date":start+pd.to_timedelta([-1,0,400,700,703,780,1090],"D"),
                         "tg":np.arange(7,dtype=float)})
        ans=lp.dates(t,df,"tg").iloc[0]
        self.assertEqual(ans["prior"],0.)
        self.assertEqual(ans["first"],4.)
        self.assertEqual(ans["second"],4.)
        mask=lp.windows(t,df)
        self.assertTrue(mask["first"].iloc[-1])
        self.assertFalse(mask["second"].iloc[-1])

    def test_moderated(self):
        r=np.random.default_rng(5321)
        n=125
        v=r.standard_normal((n,4))
        y=r.standard_normal(n)
        c=np.c_[np.ones(n),r.standard_normal(n)]
        res=lp.point(c,v,y,np.ones(n))
        ref=lp.de.calc(c,v-v.mean(0),y[:,None])[0]
        for k in ("shannon_product","three_product","mediated_int"):
            self.assertAlmostEqual(res[k],ref[k])
        v-=v.mean(0)
        other=lp.point(c,v,y,np.ones(n))
        for k in ("shannon_gap","three_gap","mid"):
            self.assertAlmostEqual(other[k],ref[k])
        changed=lp.point(c,v,y,np.ones(n)*3.)
        self.assertAlmostEqual(changed["mid"],other["mid"])

    def test_units(self):
        table=pd.DataFrame(dict(total_tg=[6.,5.,8.],vldl_tg=[3.,np.nan,5.],vldl_p=[2.,1.,0.]))
        res=nm.fractions(table)
        self.assertEqual(len(res),1)
        self.assertAlmostEqual(res.per_particle.iloc[0],np.log(1.5))
        self.assertAlmostEqual(res.relative.iloc[0],np.log(.5))


if __name__=="__main__":
    unittest.main()
