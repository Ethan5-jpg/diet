"""Do individual lipids or body compartments mask a product effect?

Test the joint null within each marker, outcome group and time, preserving
family and assay correlations. Run the locked 118 species separately from
targeted TAG axes, lipid classes and their complements. Use one grouping
for all omnibus corrections, one per cohort for raw molecular max tests.
"""
import study_io as io
import multi_score as ms
import panels as pa
import interaction_stats as st
import serum_species as sp
import numpy as np
import re
from inventory import check


def serum():
    a,t,(_,waves,meta,parts),_=pa.serum()
    w=[v.loc[t.index] for v in waves]
    values={k:np.column_stack([v[k].to_numpy(float) for v in w]) for k in w[0]}
    check(len(values)==meta["fields"]==118,"species")
    yield "species",a,values
    d,_,_,_,_,_,_,_,spec,fit=parts
    training=io.s.training_panel(d.loc[d.role.eq("discovery")]).loc[d.index[fit]]
    tags=[k for k in training if re.fullmatch(r"lipid:tag_\d+:\d+",k)]
    axes,_=sp.axes(training,pa.sf.paired(t,tags))
    groups,by,y,cover=sp.class_parts(w,spec[("lipid","fiber")])
    for k,idx in groups.items():
        if k!="all":
            axes[k]=np.where(cover[:,:,idx].mean(-1)>=.8,y[:,:,idx].sum(-1),np.nan)
    yield "classes",a,axes


def dxa():
    d,cal,*_=pa.f.input_data()
    for ref in ("","stool","diary"):
        panel,t,*_=pa.dxa(d,cal,ref)
        vals={}
        base=cal["fatmass"].loc[t.index]
        for k in pa.f.fc.DXA:
            z=cal[k].loc[t.index]
            days=[ref,"later"] if ref else ["later"]
            same=np.logical_and.reduce([z[day+"_date"].eq(base[day+"_date"]) for day in days])
            raw=z[days].to_numpy(float).copy()
            raw[~same]=np.nan
            if k!="pctfat":
                raw=np.log(raw,where=raw>0,out=np.full_like(raw,np.nan))
            vals[k]=raw
        yield panel.label,panel,vals


def main():
    io.preflight()
    io.result("primary")
    out={}
    all_tests=[]
    all_fields=[]
    for name,a,v in (*serum(),*dxa()):
        for model in (("basic","full") if name in ("classes","species") else ("full",)):
            key=name+"."+model
            rows,w=ms.columns(a,v,model)
            omni=ms.simulate(rows,w)
            out[key]=dict(rows=rows,omni=omni,requested=len(v))
            all_tests.extend(omni)
            all_fields.extend(rows)
            print("TESTED",key,len(rows),len(omni),flush=True)
    passed=int(st.correct(all_tests,"holm"))
    univ=int(st.correct(all_fields,"holm_grid"))
    print("HOLM",len(all_tests),passed,len(all_fields),univ)
    for name,page in out.items():
        row=min(page["omni"],key=lambda r:r["p"])
        hits=sum(r["max_full"]<.05 for r in page["rows"])
        print(name,len(page["rows"]),hits,row)
        for r in sorted(page["rows"],key=lambda r:r["sign"])[:2]:
            print(r["phase"],r["marker"],r["trait"],r["n"],
                  *[round(r[k],6) for k in ("beta","p","sign","max_local","max_full","holm_grid")])
    io.save(__file__,dict(draws=ms.DRAWS,seed=ms.SEED,omnibus=len(all_tests),fields=len(all_fields),
                          passed=passed,univariate=univ,results=out),
            ["panels.py","interaction_stats.py","multi_score.py"],["primary"])


if __name__=="__main__":
    main()
