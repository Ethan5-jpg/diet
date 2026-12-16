from unittest import TestCase
import pandas as pd
import numpy as np
from test_sweep import cohort
import heart as h


def data(role="outside",seed=17):
    rng=np.random.default_rng(seed)
    d,_=cohort(650,seed)
    d["role"]=role
    d["holdout"]=float(role=="outside")
    d["last"]=d["first"]+pd.Timedelta(days=7)
    d["gut_date"]=d["last"]+pd.Timedelta(days=21)
    d["base_pulse_date"]=d["first"]-pd.Timedelta(days=3)
    d["wave2_pulse_date"]=d.gut_date+pd.Timedelta(days=600)
    d["base_sleepHR_date"],d["base_sleepHR_end"]=d["first"],d["last"]
    d["startCGM"],d["endCGM"]=d["first"],d["last"]
    d["meanCGM"]=90+rng.normal(size=len(d))
    d["sleepHR"]=64+rng.normal(size=len(d))
    d["base_pulse"]=70+3*d.gut_upf+rng.normal(size=len(d))
    d["wave2_pulse"]=d.base_pulse+rng.normal(size=len(d))
    out=[]
    for name,k in [("00_00_visit","base_"),(h.AWAY,"wave2_")]:
        t=pd.DataFrame({h.PID:d.index,"collection_date":d[k+"pulse_date"],"research_stage":name,
                        "hr_bpm":d[k+"pulse"]+rng.normal(size=len(d))})
        out.append(h.align(d,t,name,k))
    cg={x:rng.normal(size=len(d)) for x in h.DIETS}
    return d,*out,cg


class Heart(TestCase):
    def test_only_same_day(self):
        d,left,right,cg=data()
        z=pd.DataFrame({h.PID:d.index,"collection_date":d.base_pulse_date,"research_stage":"b","hr_bpm":left.ecg})
        z.loc[0,"collection_date"]+=pd.Timedelta(days=1)
        z=pd.concat([z,z.iloc[[1]].assign(hr_bpm=41.)])
        a=h.align(d,z,"b","base_")
        self.assertTrue(a.average.iloc[:2].isna().all())
        self.assertTrue(a.seated.notna().all())
        self.assertEqual(a.average.count(),648)
        d.loc[10,"startCGM"]=d.loc[10,"base_pulse_date"]-pd.Timedelta(days=31)
        d.loc[12,"base_sleepHR_end"]=d.loc[12,"base_pulse_date"]+pd.Timedelta(days=31)
        _,ok=h.windows(d,a,cg["upf"])
        self.assertFalse(ok["sensor"][10] or ok["night"][12])

    def test_replicate_and_paired(self):
        by={}
        for i,k in enumerate(h.s.EVAL):
            d,left,right,cg=data(k,69+i)
            r=by[k]=h.cross_section(d,left,cg,i,reps=299)
            self.assertEqual(r["tests"],24)
            for w in r["gaps"].values():
                self.assertTrue(w["bounds"][0]<=w["gap"]<=w["bounds"][1])
        p=h.replicate(by)
        self.assertEqual(len(p),40)
        self.assertLess(p["upf/basic/clinic/average"]["holm"],.05)
        self.assertTrue(all(v["p"]<=v["holm"] for v in p.values()))

    def test_temporal_cutoffs(self):
        d,left,right,cg=data()
        d.loc[0:2,"wave2_pulse_date"]=d.loc[0:2,"gut_date"]+pd.Timedelta(days=89)
        d.loc[3,"base_pulse_date"]=d.loc[3,"first"]
        left.loc[4,["ecg","average","ecg_minus_pulse"]]=np.nan
        r=h.follow(d,left,right,reps=399)
        self.assertEqual(len(r["rows"]),72)
        self.assertEqual([r["counts"][x]["n"] for x in h.SUBSETS],[647,646,645])
        for v in r["rows"].values():
            self.assertLess(v["simultaneous"][0],v["ci"][0])
            self.assertGreaterEqual(v["holm"],v["p"])
