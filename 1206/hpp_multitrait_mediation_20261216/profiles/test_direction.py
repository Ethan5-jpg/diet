from unittest import TestCase
import numpy as np
import pandas as pd
import direction as u
from test_contrast_boot import synthetic
from test_contrast_time import dates
from paths import clipped,zscore


def example():
    tr,d,ab,_=synthetic()
    d=dates(d)
    d.loc[d.index[:200],"role"]="discovery"
    rng=np.random.default_rng(777)
    assays=[]
    for i in range(2):
        a=pd.DataFrame(index=d.index)
        a["past_lag"],a["future_lag"]=1,1095
        for name in u.ct.ANALYTES:
            a["past_"+name]=rng.normal(size=len(d))
            a["future_"+name]=a["past_"+name]+rng.normal(size=len(d))
        assays.append(a)
    return tr,d,ab,assays


class TimeReversal(TestCase):
    def test_order_reversal_and_common_unit(self):
        r=np.random.default_rng(444)
        a,b,y,w=r.normal(size=(4,710))
        m=.8*a+b
        obs=np.column_stack([.2*m+y,2*m+3*w])
        c=np.column_stack([np.ones(len(a)),r.normal(size=len(a))])
        z,sc=u.contrasts(c,a,m,obs)
        v,sd=u.contrasts(c,a,m,obs[:,::-1])
        self.assertAlmostEqual(sc,sd)
        np.testing.assert_allclose(z,v[[1,0,2,3,5,4,6]]*[1,1,1,-1,1,1,-1])
        y0,y1=clipped(obs).T
        design=np.column_stack([c,a,y0])
        first=np.linalg.lstsq(design,m,rcond=None)[0][-2]
        second=np.linalg.lstsq(np.column_stack([design,m]),y1,rcond=None)[0][-1]
        self.assertAlmostEqual(z[4],first*second/sc)
        self.assertAlmostEqual(z[1]-z[0],z[3])

    def test_independent_fit_and_resampling(self):
        tr,d,ab,t=example()
        data=u.bundle(tr,d,ab,t)
        point,_,_=u.sample(data,0)
        self.assertEqual(u.sample(data,12),u.sample(data,12))
        self.assertNotEqual(u.sample(data,12),u.sample(data,15))
        draws=np.stack([list(u.sample(data,j)[0].values()) for j in range(1,28)])
        self.assertEqual(u.summarize(point,draws)["comparisons"],56)
        split=u.cb.c.split
        lab=tr[["upf","fiber"]].to_numpy()
        unit=split.calibration(lab)
        fit=split.train(tr,ab[:len(tr)],lab,unit)
        score=split.apply_score(ab[len(tr):],fit)
        axes=split.axes(d[["upf","fiber"]].to_numpy(),unit)
        a,b,m=zscore(clipped(np.column_stack([axes,score]))).T
        value,_=u.contrasts(np.column_stack([data[4],b]),a,m,t[0][["past_tg","future_tg"]].to_numpy())
        np.testing.assert_allclose(value,[point["upf/average/tg/"+k] for k in u.STAGES],atol=1.e-8)

    def test_family_and_calendar_guards(self):
        tr,d,ab,t=example()
        with self.assertRaisesRegex(ValueError,"calendar"):
            u.bundle(tr,d,ab,[t[0],t[1].iloc[::-1]])
        t[0]["past_lag"]=0
        with self.assertRaisesRegex(ValueError,"calendar"):
            u.bundle(tr,d,ab,t)
        d.loc[d.index[0],u.FAM]=tr[u.FAM].iloc[0]
        with self.assertRaisesRegex(ValueError,"family exclusion"):
            u.bundle(tr,d,ab,t)
