"""Measured pre-stool fiber x Shannon in diary cohorts without requiring surveys.

Probe whether the sign difference in nmr_detail transports to families
excluded by the questionnaire selection. Exclude relatives through both
rosters. TG assays, composition and lipidomics remain distinct endpoints.
The two outside-family TG tests form a small conditional replication family.
Broader, overlapping subgroup tests are post-selection diagnostics.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import dxa_timing as dt
import serum_clinical as h
import serum_entry as entry
import numpy as np
import pandas as pd
from inventory import FAM,check

TESTS=("tg","nmr_total_tg")
ALL=(*TESTS,"tg_hdl","nonhdl","nmr_vldl_tg","fat_lean","ag","vat")
SEED=812792


def selection():
    u,cal,info=h.prepare()
    (d,_,_),_,_,_,_,family=info
    diary=entry.partition(u,d,pa.f.fc.eligible(d),family)["diary"]
    people={}
    for k in TESTS:
        pick=diary[pa.risk.SIZE].notna().all(1)&cal[k].loc[diary.index,"later"].notna()
        people[k]=diary.index[pick]
    return people,family


def groups(d,idx,family):
    matched=d.index.isin(idx)
    blocked=d[FAM].isin(d.loc[matched,FAM])|family.loc[d.index].isin(family.loc[idx])
    check(matched.sum()==len(idx) and blocked[matched].all(),"mapping")
    return dict(inside=matched,outside=~blocked)


def eligible(d,z,ref="",complete=False):
    ok=d.m_fwd.notna()&z.later.notna()
    if ref:
        ok &= z[ref].notna()
    if complete:
        ok &= d[io.s.NUTRIENTS+io.s.BEHAV+io.s.MED].notna().all(axis=1)
        for key in pa.p.BASE:
            ok &= pa.p.anchor.before(d,d["base_"+key+"_date"],ref or "stool")&d["base_"+key].gt(0)
    return ok


def target(w,k,ref):
    y=pa.f.measures(w,k,ref)
    r=dict(follow=y[:,-1])
    if ref:
        r.update(prior=y[:,0],change=y[:,1]-y[:,0],conditioned=y[:,1])
    return r


def calculate(t,w,k,ref,complete=False,probe=False):
    check(t["last"].lt(t.gut_date).all() and t.gut_date.lt(w.later_date).all(),"diary sequence")
    if ref:
        cut=t.gut_date if ref=="stool" else t["first"]
        check(w[ref+"_date"].lt(cut).all(),"prior sequence")
    c=pa.p.terms(t,w,ref)[-1] if complete else pa.f.covariates(t,w,ref)
    g,fam=pd.factorize(t[FAM])
    if len(fam)<max(55,2*c.shape[1]):
        return {}
    x,h=io.dosage(t[["fiber","gut_shannon"]].to_numpy(float)).T
    y=target(w,k,ref)
    raw=w.later.to_numpy(float)
    if k in pa.f.LOG:
        raw=np.log(raw)
    scale=float(io.clipped(raw).std(ddof=1)*5/io.clipped(t.fiber.to_numpy(float)).std(ddof=1))
    ans={}
    for time,outcome in y.items():
        cov=np.c_[c,y["prior"]] if time=="conditioned" else c
        r=st.product(cov,x,h,outcome,g,draws=9999,seed=SEED)
        r.update(n=len(g),nf=len(fam),days=float((w.later_date-t.gut_date).dt.days.median()))
        if not ref and k in pa.f.LOG:
            r["pct_per5"]=float(100*np.expm1(scale*r["beta"]))
        if probe:
            r["delete"]=dt.deletions(cov,x,h,outcome,g)
        ans[time]=r
    if ref:
        st.check_clock(ans)
    return ans


def main():
    io.preflight()
    earlier=io.result("nmr_detail")["rows"]
    known,family=selection()
    d,cal,tr,ev,ab,spec=pa.f.input_data()
    check(np.isfinite(d.loc[ev,["fiber","gut_shannon"]].to_numpy(float)).all(),"diary predictors")
    h=-(ab[ev]*np.log(ab[ev],where=ab[ev]>0,out=np.zeros_like(ab[ev]))).sum(1)
    concordance=float(np.corrcoef(h,d.loc[ev,"gut_shannon"].to_numpy(float))[0,1])
    print("ENTROPY",concordance,flush=True)
    check(concordance>.99,"Shannon agreement")
    rows={}
    tests=[]
    for k in ALL:
        z=cal[k]
        part=dict(all=d.index.notna())
        if k in TESTS:
            part.update(groups(d,known[k],family))
            check(len(known[k])==earlier[k+".diary.follow.recorded"]["n"],"earlier participants")
        for ref in ("","stool","diary"):
            for complete in (False,True):
                mask=eligible(d,z,ref,complete)
                for key,subset in part.items():
                    keep=mask&subset
                    if keep.sum()<55:
                        continue
                    prefix=".".join((k,ref or "later","full" if complete else "basic",key))
                    sub=calculate(d.loc[keep],z.loc[keep],k,ref,complete,not complete and k in TESTS and not ref)
                    rows.update({prefix+"."+q:r for q,r in sub.items()})
                    if not ref and not complete and key=="outside" and sub:
                        tests.append(sub["follow"])
    n=int(st.correct(tests,"replication",size=2)) if tests else 0
    hits=int(st.correct(list(rows.values()),"holm"))
    print("TESTS",len(tests),n,len(rows),hits,flush=True)
    for name,row in rows.items():
        k,ref,model,cohort,time=name.split(".")
        if ((ref=="later" and (cohort=="all" or model=="basic")) or
            (k in TESTS and model=="basic" and cohort=="all" and time!="follow") or row["p"]<.001):
            print(name,row["n"],row["nf"],*[round(row[j],6) for j in ("beta","p","score_p","holm")],
                  round(row.get("replication",1.),6))
    io.save(__file__,dict(rows=rows,hits=hits,replication=n,available=len(tests),shannon=concordance),
            ["panels.py","interaction_stats.py","dxa_timing.py","schedule_check.py"],["nmr_detail"])


if __name__=="__main__":
    main()
