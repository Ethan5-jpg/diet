"""Earlier blood as a timing comparator in unrelated diary households.

Compare each questionnaire to measured fiber in the same category. Restrict
blood to before stool. This is a check for pre-existing associations and
does not estimate a prospective indirect effect. A negative result does
not establish causal direction in the later sample.
"""
import gbase as g
import gserum as a
import gproxy as z
import gfocal as f
from gbase import p,check,PID,KEY,read,raw,date
import numpy as np

CASES=(("bread","allbread","pce_38:5"),("flakes","cereal_other","pc_40:8"),
       ("flakes","cereal_other","coenzyme_q10"),("bread","allbread","fa_18:1"),
       ("bread","allbread","fa_22:0_behenic_acid"),("whole","wholebread","tag_52:7"),
       ("oatmeal","oats","tag_54:1"),("granola","granola","tag_43:1"),
       ("granola","granola","tag_60:11"),("white","bread","tag_50:0"))


def first_assays(t,q):
    keys=[s[-1] for s in CASES]
    u=p.co.baseline(read(raw("lipid"),KEY+["collection_date",*keys],t))
    v=u.loc[~u.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
    when=date(v.collection_date)
    mask=(when<t.gut_date)&(q.question<when)
    days=g.rec.da.daily(t)
    days=days.loc[days.research_stage.eq(p.co.FIRST)]
    first=days.groupby(PID).date.min().reindex(t.index)
    last=days.groupby(PID).date.max().reindex(t.index)
    summaries=dict(earlier=g.count(when<t.gut_date),ordered=g.count(mask),
                   diary_after=g.count(mask&(first>when)),diary_before=g.count(mask&(last<when)),
                   to_stool=float((t.gut_date-when).dt.days.loc[mask].median()))
    return v[keys].where(mask,axis=0),summaries


def analyze(c,h,x,m,y,binary):
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<100 or min(np.count_nonzero(x[ok]),np.sum(x[ok]==0) if binary else len(x))<30:
        return
    u=a.exposure(x[ok],binary)
    markers=p.io.dosage(m[ok])
    if not np.isfinite(u).all() or u.std()<1.e-9:
        return
    ctl=c[ok]
    fam=p.groups(h[ok])
    resp=p.zscore(y[ok])
    first=a.marginal(ctl,u,markers,fam)
    model=f.fit(ctl,u,markers,fam,resp,False)
    mod=f.fit(ctl,u,markers,fam,resp)
    return dict(n=len(u),nf=int(fam.max()+1),first=first,b=model,interaction=mod)


def main():
    g.prepare()
    old=g.result("grain_validate")
    g.result("grain_calibrated")
    t,q,h,c,obs=z.donor()
    v=a.inputs()
    check(len(t)==old["n"] and not set(t[g.FAM])&set(v["family"]),"unrelated diary sample")
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index),"first gut")
    m=g.logeb(ab,v["taxa"])
    rep=a.reports(q)
    measured,dates=first_assays(t,q)
    print("CLOCK",dates,flush=True)
    rows={}
    for key,name,lipid in CASES:
        y=measured[lipid].to_numpy(float)
        x=rep[key].to_numpy(float)
        matched=np.where(np.isfinite(x),y,np.nan)
        for label,w in (("survey",x),("diary",obs[name].to_numpy(float))):
            res=analyze(c,h,w,m,matched,label=="survey" and key in a.CHOICES)
            if res is not None:
                rows[lipid+"."+label]=res
    for field in ("b","interaction"):
        tests=[r[field][j] for r in rows.values() for j in g.SPECIES]
        if tests:
            print("FAMILY",field,a.correct(tests,len(CASES)*4))
    for label,row in rows.items():
        print("EARLY",label,row["n"],g.show(*[row[k][j][field] for k in ("interaction","b")
              for j in g.SPECIES for field in ("beta","p")]))
    g.write(__file__,dict(rows=rows,timing=dates),["grain_validate","grain_calibrated"])


if __name__=="__main__":
    main()
