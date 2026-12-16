"""Local synthetic validation for the discovery-only trait directions and held-out tests."""
from unittest import TestCase
import numpy as np
import pandas as pd
import sweep as s
from features import SMOKE, ALCOHOL
from paths import path


def cohort(n, seed):
    r = np.random.default_rng(seed)
    x, u, v, c = r.normal(size=(4,n))
    d = pd.DataFrame({k:r.normal(size=n) for k in s.COV})
    d["role"] = "discovery"
    d["age_calendar_years"] = 50+7*c
    d["sex_code"] = r.integers(0,2,n)
    d[s.FAM] = np.arange(n)//2
    d["kcal"], d["days"] = np.exp(7+.15*v), 4+r.integers(1,6,n)
    d["first"] = pd.Timestamp("2021-04-01")+pd.to_timedelta(r.integers(0,600,n),unit="D")
    d[SMOKE], d[ALCOHOL] = np.where(c<0,"no","yes"),"no"
    d["device"] = "one"
    for i,k in enumerate(s.FOLD):
        d[k] = ((np.arange(n)//2)%5 == i).astype(float)
    d["fiber"] = x
    for key in s.X_NAMES:
        d["gut_"+key] = .35*d[key]+.6*u+.18*c
        d[key+"_ordinary"] = d["gut_"+key]
        d[key+"_constrained"] = .32*d[key]+.3*u+.5*r.normal(size=n)
    y = pd.DataFrame({"body:one": u+.4*c+r.normal(size=n), "body:two": -u+.7*r.normal(size=n),
                      "body:sparse":np.where(x>0,x,np.nan),"bmi":d.bmi,"meanCGM":v})
    return d,y


class Sweep(TestCase):
    def test_fixed_training_support_and_fold_isolation(self):
        d,y=cohort(700,55)
        w=s.learn(d,y)
        self.assertEqual(s.fingerprint(w),s.fingerprint(s.learn(d,y)))
        cols,limits,b,n=w["body","fiber"]
        self.assertEqual(list(cols),["body:one","body:two"])
        self.assertTrue(b[0]>0 and b[1]<0)
        d.loc[0,"role"]="outside"
        with self.assertRaisesRegex(ValueError,"discovery"):
            s.learn(d,y)

    def test_scoring_without_retraining(self):
        d,y=cohort(600,121)
        spec=s.learn(d,y)["body","upf"]
        yy=y.copy()
        yy.loc[0,"body:one"]=np.nan
        yy.loc[1,"body:one"]=1.e8
        raw,_=s.score_profile(y,spec)
        z,_=s.score_profile(yy,spec)
        self.assertTrue(np.isnan(z[0]))
        self.assertLess(abs(z[1]),100.)
        np.testing.assert_array_equal(raw[2:],z[2:])

    def test_ridge_against_direct_regression(self):
        r=np.random.default_rng(123)
        y,m,c=r.normal(size=(540,6)),r.normal(size=540),r.normal(size=(540,3))
        c[:,0]=1.
        b=s.ridge_direction(y,m,c)
        dat=np.column_stack([c,y])
        gram=dat.T@dat+np.diag([0]*3+[540]*6)
        np.testing.assert_allclose(b,np.linalg.solve(gram,dat.T@m)[-6:])

    def test_complete_design_retains_all_slots(self):
        w=s.learn(*cohort(700,5))
        d,y=cohort(540,160)
        one,bundle=s.evaluate(d,y,w)
        ref=path(d.assign(y=y["body:one"]),"fiber","fiber_ordinary","y")
        val=one.loc[(one.endpoint=="body:one") & (one.x=="fiber") &
                    (one.method=="ordinary") & (one.model=="basic")].iloc[0]
        for k in ["a","b","ab","joint","sab","sa","sb"]:
            self.assertAlmostEqual(val[k],ref[k])
        r=s.combine(list(y),one,one)
        self.assertEqual(len(r),12*len(y.columns))
        self.assertFalse(r.loc[(r.source=="anth")&(r.model=="extended"),"available"].any())
        a=s.combine(["body:profile","anth:profile","cgm:profile","lipid:profile"],bundle,bundle,True)
        self.assertTrue((a.loc[a.source=="lipid","rep"]==1).all())
        self.assertLess(a.loc[(a.x=="fiber")&(a.source=="body")&(a.method=="ordinary"),"rep_all"].max(),.05)

    def test_unavailable_or_inconsistent(self):
        d,y=cohort(520,314)
        one,_=s.evaluate(d,y,{})
        changed=one.copy()
        changed["b"]=-changed.b
        p=s.combine(list(y),one,changed)
        self.assertTrue((p.rep==1).all())
        self.assertTrue((p.meta==1).all())
        other=s.combine(list(y),one,one.iloc[0:0])
        self.assertTrue((other.rep_all==1).all())
        self.assertEqual(s.block(d.iloc[:120],y.iloc[:120,:1].values,["x"],False,["fiber"]),[])
