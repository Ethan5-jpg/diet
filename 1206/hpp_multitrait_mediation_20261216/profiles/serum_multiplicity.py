"""Post hoc stress test across stored familywise corrections.

Count each serum module containing a distinct Holm family once. The sources
are explicitly enumerated, including the two methods in one omnibus family.
Apply a further Bonferroni factor for all such families, then one including
the earlier fiber families. Retain every stored term, including duplicates.
Earlier screens outside these prefixes, unadjusted exploratory fits and
bootstrap-only analyses are not covered. This is a sensitivity calculation,
not a global error guarantee for a data-dependent research program.
    python -B profiles/serum_multiplicity.py
"""
import math
import os
from pathlib import Path
import sweep as s
import verify_runs as verify
import fiber_multiplicity as early
from inventory import WORK, check, sha, write

OUT=WORK/"serum_multiplicity"
LABEL="serum_multiplicity"
PREFIX="serum_"
FAMILIES=("forward","sensitivity","species","history","scales","comparators",
          "omnibus","sites","foods","extension","specificity","clinical","acquisition",
          "entry","orthogonal_assay","legacy")
KEYS=("holm","holm_max","holm_sum","holm_grid")


def entries(obj,path=()):
    if isinstance(obj,list):
        for i,w in enumerate(obj):
            yield from entries(w,path+(i,))
    elif isinstance(obj,dict):
        for k,w in obj.items():
            where=path+(k,)
            if k in KEYS:
                check(type(w) in (float,int) and math.isfinite(w) and 0<=w<=1,"Holm value")
                yield where,float(w)
            else:
                check("holm" not in k.lower(),"unknown adjustment key")
                yield from entries(w,where)


def collect(data,more):
    check(type(more) is int and more>=0,"previous multiplicity")
    n=len(FAMILIES)
    check(len(set(FAMILIES))==n and set(FAMILIES)<=set(data),"missing batch")
    out={}
    for name,obj in data.items():
        table=[]
        for path,h in entries(obj):
            table.append(dict(path=list(path),within=h,serum=min(1.,h*n),
                              expanded=min(1.,h*(n+more))))
        check(bool(table)==(name in FAMILIES),"Holm coverage "+name)
        if table:
            out[name]=table
    return out


def inputs():
    data={}
    digests={}
    for job in verify.JOBS:
        if job.script==LABEL:
            break
        if not job.script.startswith(PREFIX):
            continue
        source=WORK/job.folder/job.record
        value=s.get(source)
        check(value[job.code]==sha(verify.SOURCE/(job.script+".py")),"source version")
        data[job.script[len(PREFIX):]]=value
        digests[job.script]=sha(source)
    return data,digests


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=early.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(early.__file__)),"prior family review")
    data,keys=inputs()
    more=ref["multiplier"]
    panels=collect(data,more)
    print("BATCHES",len(data),len(panels),more,len(panels)+more)
    for name,v in panels.items():
        print(name,len(v),min(z["serum"] for z in v),min(z["expanded"] for z in v))
    for w in panels["forward"]:
        print("ORDERED",w)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),inputs=keys,panels=panels,
                    families=len(panels),expanded=len(panels)+more))
    print("SERUM MULTIPLICITY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
