from unittest import TestCase
import numpy as np
import pandas as pd
from test_sweep import cohort
import split_diet as u
from inventory import PID


def sample():
    n=1600
    data,_=cohort(n,525)
    data.loc[700:1199,"role"]="reserved"
    data.loc[1200:,"role"]="outside"
    data["holdout"]=data.role.eq("outside").astype(float)
    data["days"]=8
    rng=np.random.default_rng(228)
    a=rng.lognormal(size=(n,16))
    signal=data.upf-data.fiber
    a[:,0]=np.exp(signal)
    a/=a.sum(1,keepdims=True)
    daily=pd.DataFrame({PID:np.repeat(np.arange(n),8),"date":np.tile(np.arange(8),n),
                        "density":np.repeat(data.fiber.to_numpy(),8)+rng.normal(size=8*n),
                        "UPF_lower_pp":np.repeat(data.upf.to_numpy(),8)+rng.normal(size=8*n)})
    return data,data.loc[data.role.ne("discovery")].copy(),daily,a


class DiaryContrast(TestCase):
    def test_heldout_days_cannot_train_the_score(self):
        data,d,daily,ab=sample()
        a,ok,cal,diag=u.exposures(data,d,daily,ab)
        daily.loc[daily[PID].ge(700)&daily.date.lt(4),"density"]+=10.
        b,_,_,_=u.exposures(data,d,daily,ab)
        for k in b:
            np.testing.assert_array_equal(a[k][:,2],b[k][:,2])
        np.testing.assert_array_equal(a["chronological_A"],b["chronological_A"])
        self.assertTrue((a["chronological_B"][:,0]>b["chronological_B"][:,0]).all())

    def test_change_and_windows(self):
        data,d,daily,ab=sample()
        a,ok,cal,_=u.exposures(data,d,daily,ab)
        rng=np.random.default_rng(372)
        for k in ["upf","fiber"]:
            d["r_"+k]=d[k]+rng.normal(size=len(d))
        for k in [*u.SHIFT,"d_carb","d_protein","d_sodium"]:
            d[k]=rng.normal(size=len(d))
        for j,k in enumerate(["last","gut_date","r_first","r_last","r_gut_date"]):
            d[k]=d["first"]+pd.Timedelta(days=95*(j+1))
        d["d_carb"]=rng.normal(size=len(d))
        z=u.axes(d[["r_upf","r_fiber"]].to_numpy(),cal)-u.axes(d[["upf","fiber"]].to_numpy(),cal)
        result=u.change(d,cal,z[:,0]+rng.normal(size=len(d)))
        self.assertGreater(result["results"]["nutrients"]["slope"],.65)
        d.loc[d.index[0],"r_first"]=d.gut_date.iloc[0]
        with self.assertRaisesRegex(ValueError,"visit order"):
            u.change(d,cal,z[:,0])

    def test_all_eight_must_agree(self):
        data,d,daily,ab=sample()
        a,ok,cal,_=u.exposures(data,d,daily,ab)
        out={}
        for k in u.s.EVAL:
            f=d.role.eq(k).to_numpy()
            t=d.loc[f]
            r={label:z[f] for label,z in a.items()}
            target=r["chronological_A"][:,2]+np.random.default_rng(21).normal(size=len(t))
            out[k]=u.evaluate(t,ok[f],r,{"heart":(target,None)})
        z=u.compare(out)
        self.assertLess(z["heart/basic"]["holm"],.05)
        self.assertFalse(z["fat/basic"]["available"])
        out["outside"]["heart/basic"]["estimates"]["alternating_A"]["b"]=-1.
        self.assertEqual(u.compare(out)["heart/basic"]["p"],1.)
