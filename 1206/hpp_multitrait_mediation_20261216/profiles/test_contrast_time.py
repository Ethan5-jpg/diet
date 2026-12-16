from unittest import TestCase
import numpy as np
import pandas as pd
import contrast_time as t
from test_contrast_boot import synthetic


def dates(d):
    return d.assign(last=d["first"]+pd.Timedelta(7,"D"),gut_date=d["first"]+pd.Timedelta(20,"D"),
                    startCGM=d["first"],endCGM=d["first"]+pd.Timedelta(14,"D"))


class TemporalContrast(TestCase):
    def test_strict_order_and_missingness(self):
        d=dates(synthetic()[1].iloc[:7]).reset_index(drop=True)
        day=d["first"]+pd.to_timedelta([-1,0,20,21,21,21,21],unit="D")
        d.loc[3:,"startCGM"]=d.gut_date+pd.Timedelta(1,"D")
        d.loc[3:,"endCGM"]=d.gut_date+pd.Timedelta(4,"D")
        d.loc[4,"startCGM"]=d.loc[4,"gut_date"]
        d.loc[5,"endCGM"]=pd.NaT
        d.loc[6,"last"]=d.loc[6,"gut_date"]
        v=t.calendar(d,day)
        self.assertEqual(list(v.index[v.ordered_both]),[3])
        self.assertEqual(list(v.index[v.prior_both]),[0,1])
        self.assertEqual(list(v.index[v.early_lipid]),[0])
        self.assertEqual(list(v.index[v.lipid_tied]),[2])
        with self.assertRaisesRegex(ValueError,"alignment"):
            t.calendar(d,day[::-1])

    def test_replays_full_comparison(self):
        tr,d,ab,raw=synthetic()
        d=dates(d)
        data=t.cb.bundle(tr,d,ab,raw)
        points,_=t.cb.draw(data,0)
        ref={r:dict(n=int(d.role.eq(r).sum()),rows={k.split("/",1)[1]:dict(ab=v)
              for k,v in points.items() if k.startswith(r+"/")}) for r in t.s.EVAL}
        scores=t.projections(data,d)
        day=d["first"]-pd.Timedelta(10,"D")
        a=t.timed(d,day,scores,ref)
        self.assertEqual(len(a["replication"]),8)
        self.assertEqual(a["family"],12)
        for r,u in a["results"].items():
            self.assertEqual(u["calendar"]["prior_both"],ref[r]["n"])
            self.assertEqual(u["groups"]["ordered_both"]["rows"],{})
            self.assertEqual(u["groups"]["all"]["rows"],u["groups"]["early_lipid"]["rows"])
        with self.assertRaisesRegex(ValueError,"order"):
            t.projections(data,d.iloc[::-1])
        ref[t.s.EVAL[0]]["rows"]["upf/basic/matched"]["ab"]=[100.,100.]
        with self.assertRaisesRegex(ValueError,"replay"):
            t.timed(d,day,scores,ref)

    def test_routine_paired_and_aligned(self):
        tr,d,ab,raw=synthetic()
        d=dates(d)
        axes=t.projections(t.cb.bundle(tr,d,ab,raw),d)[0]
        rng=np.random.default_rng(128)
        a=d.assign(holdout=d.role.eq("outside").astype(float),past_lag=20,future_lag=90)
        for name in t.ANALYTES:
            a["past_"+name]=rng.normal(size=len(d))
            a["future_"+name]=a["past_"+name]+rng.normal(size=len(d))
        z=t.routine(a,d,axes,reps=999)
        b=t.routine(a.iloc[::-1],d,axes,reps=999)
        self.assertEqual(len(z["records"]),16)
        for name,v in z["records"].items():
            self.assertAlmostEqual(v["ab"],b["records"][name]["ab"])
            self.assertGreaterEqual(v["holm"],v["p"])
        a.loc[a.index[0],"future_lag"]=89
        with self.assertRaisesRegex(ValueError,"timing"):
            t.routine(a,d,axes,reps=999)
