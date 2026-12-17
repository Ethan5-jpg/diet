"""Locked PE cohort and private, aggregate-only result handling.

W and V identify completed mediation and effect-modification workspaces.
U is a separate private work directory. All data stay in the study environment.
"""
from pathlib import Path
import os
import sys
import json
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/"hpp_fiber_modification_20261217"
sys.path.insert(0,str(PREV))
import study_io as io
import panels as pa
import class_shift as cs
import lysope_specificity as lp
import interaction_stats as st
import serum_cohort as co
import serum_exposure as ex
import lipid_sets
import numpy as np
import pandas as pd
from inventory import PID,FAM,KEY,DAY,RAW,WORK,sha,check,read,date
from features import panel_indices
from paths import clipped,zscore,adjusted,orthogonal
from schedule_check import count

LOCK="5de36b8e7e43ed113f18fe0326de691c6540aa88db8715268368a2b0e8743304"
U=Path(os.environ.get("U",str(WORK.parent/ROOT.name)))
LABELS=("bromii","adolescentis","rectale")
META=co.FORM.parent/"metadata/lifestyle_and_environment_data_dictionary.csv"
MAP=RAW/"metadata/coding_mapping.csv"


def prepare():
    io.preflight()
    check(io.tree(PREV)==LOCK,"unexpected prior code")
    check(U.is_absolute() and not U.is_symlink() and all(not U.resolve().is_relative_to(p.resolve())
          for p in (WORK,io.V,ROOT.parent)),"separate output path")
    U.mkdir(mode=0o700,parents=True,exist_ok=True)
    io.result("class_shift")


def write(script,data,parents=(),files=()):
    src=Path(script).name
    code={src,"pe_core.py"}
    for m in tuple(sys.modules.values()):
        f=getattr(m,"__file__",None)
        if isinstance(f,str) and f.endswith(".py") and Path(f).parent==ROOT:
            code.add(Path(f).name)
    dest=U/(Path(script).stem+".json")
    payload=dict(data=data,code={n:sha(ROOT/n) for n in sorted(code)},
                 parents={k:sha(U/(k+".json")) for k in parents},
                 extra={str(p.relative_to(RAW)):sha(p) for p in files},
                 source=sha(io.V/"class_shift.json"),previous=LOCK,upstream=io.BASE_HASH)
    b=json.dumps(payload,sort_keys=True,indent=1,allow_nan=False).encode()
    check(not dest.is_symlink(),"linked result")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(b)
    check(dest.read_bytes()==b,"existing result differs")
    print("PASS",dest.stem,sha(dest),flush=True)


def result(k):
    path=U/(k+".json")
    check(path.is_file() and not path.is_symlink(),"missing "+k)
    obj=json.loads(path.read_bytes())
    check(obj["source"]==sha(io.V/"class_shift.json") and obj["previous"]==LOCK
          and obj["upstream"]==io.BASE_HASH and k+".py" in obj["code"],"parents")
    for name,h in obj["code"].items():
        check(Path(name).name==name and sha(ROOT/name)==h,"source "+name)
    for n,h in obj["parents"].items():
        check(sha(U/(n+".json"))==h,"dependency "+n)
    for n,h in obj["extra"].items():
        check(sha(RAW/n)==h,"data source "+n)
    return obj["data"]


def scaled(y):
    return (y-y.mean(0))/y[:,1].std(ddof=1)


def align(a,t,waves,parts,ab):
    recipe=parts[-2][("lipid","fiber")]
    pairs,counts=cs.panels(t,waves,recipe)
    names=[k for k in recipe[0] if lipid_sets.species(k)=="pe"]
    ok,d=cs.restrict(t)
    sel=ok&np.isfinite(pairs["pe"]).all(1)
    v=t.loc[sel].copy()
    g,ids=pd.factorize(v[FAM])
    x,m,h,z=io.dosage(a.raw)[sel].T
    raw=ab[:,panel_indices(parts[6])]
    check(np.allclose(np.log1p(raw.sum(1)/1.e-4),a.raw[:,3]),"triad identity")
    c={k:u[sel] for k,u in a.controls.items()}
    y=scaled(pairs["pe"][sel])
    dy=y[:,1]-y[:,0]
    r=lp.moderation(c["full"],x,z,dy,g,d[sel])
    old=io.result("class_shift")["rows"]["pe.full.plant.change"]
    check(len(v)==132 and len(names)==5 and d[sel].sum()==65 and all(
        np.isclose(r[k]["beta"],old[k]["beta"],rtol=1.e-9,atol=1.e-11)
        for k in ("zero","one","gap")),"PE replay")
    return SimpleNamespace(a=a,all=t,t=v,sel=sel,g=g,nf=len(ids),x=x,m=m,h=h,z=z,d=d[sel],
        c=c["full"],controls=c,y=y,dy=dy,ab=ab,raw=raw,parts=parts,recipe=recipe,pairs=pairs,
        names=names,baseline=r,waves=waves)


def cohort():
    a,t,(_,waves,_,parts),ab=pa.serum()
    return align(a,t,waves,parts,ab)


def check_codes():
    meta=pd.read_csv(META,dtype=str).set_index("tabular_field_name")
    table=pd.read_csv(MAP,dtype=str)
    row=meta.loc[co.STABLE]
    code=str(row.iloc[-1]).strip()
    check(code=="100400" and "5 years" in row.description_string,"question dictionary")
    options={str(r.coding).strip():str(r.english).strip() for r in
             table.loc[table.code_number.eq(code)].itertuples()}
    check(options["0"]=="No" and "illness" in options["1"] and "other reasons" in options["2"],
          "history response coding")
    return dict(question=row.description_string,options=options)


def groups(g):
    return pd.factorize(g)[0]


def series(y):
    return dict(prior=y[:,0],follow=y[:,1],change=y[:,1]-y[:,0],conditioned=y[:,1])


def precov(c,d,y,k):
    return np.c_[c,y[:,0],y[:,0]*d] if k=="conditioned" else c


def nums(*args):
    return " ".join(str(round(float(x),6)) for x in args)
