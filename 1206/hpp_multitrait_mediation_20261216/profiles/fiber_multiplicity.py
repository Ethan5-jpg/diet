"""Post hoc multiplicity stress test for the fiber extension.

For every stored Holm result, apply one further Bonferroni factor across
all Holm batches, irrespective of which endpoints were highlighted. Count
the two profile methods, pooled and replication panels, and path and rank
families separately wherever there were separate Holm calls. Some batches
already had extra padding. Reused cells are kept for lookup and must not be
counted as independent discoveries. Excludes earlier (non-fiber-prefix)
exploration, descriptive intervals and stability checks without Holm tests.
This does not retroactively turn data-dependent analyses into confirmation.
    python -B profiles/fiber_multiplicity.py
"""
from pathlib import Path
import os
import math
import sweep as s
import verify_runs as verify
from inventory import WORK, check, sha, write

OUT=WORK/"fiber_multiplicity"
SKIP={"calendar","refits","increment","balances","joint_refit","assay_dates"}
MULTIPLE={"brackets":2*2*2,"markers":2*2}
LABEL="fiber_multiplicity"


def batches(names):
    check(len(names)==len(set(names)) and (SKIP|set(MULTIPLE))<=set(names),"coverage")
    return {k:0 if k in SKIP else MULTIPLE.get(k,1) for k in names}


def entries(obj,path=()):
    """Preserve nested labels, including dots in assay and model names."""
    if isinstance(obj,list):
        for j,val in enumerate(obj):
            yield from entries(val,path+(j,))
    if isinstance(obj,dict):
        for key,val in obj.items():
            here=path+(key,)
            if key=="holm" or key.endswith("_holm"):
                values=val if isinstance(val,list) else [val]
                for j,p in enumerate(values):
                    check(type(p) in (int,float) and math.isfinite(p) and 0.<=p<=1.,"Holm number")
                    yield here+((j,) if isinstance(val,list) else ()),float(p)
            else:
                yield from entries(val,here)


def bound(name,p,count):
    # Restore an upper bound for rounded cells before applying a new penalty.
    if name in ("constraints","deltas"):
        p+=5.01e-13
    if name in ("tracking","taxa"):
        p*=1.+(5.01e-9 if name=="tracking" else 5.01e-11)
    return min(1.,p*count)


def inspect(data):
    batch=batches(list(data))
    size=sum(batch.values())
    summary={}
    for name,record in data.items():
        values=list(entries(record))
        check(bool(values)==bool(batch[name]),"missing or uncounted batch "+name)
        if not values:
            continue
        table=[dict(key=list(key),within=v,across=bound(name,v,size)) for key,v in values]
        summary[name]=dict(batches=batch[name],cells=len(table),minimum=min(z["across"] for z in table),
                           tests=table)
    return batch,size,summary


def inputs():
    items={}
    keys={}
    for job in verify.JOBS:
        if job.script==LABEL:
            break
        if not job.script.startswith("fiber_"):
            continue
        path=WORK/job.folder/job.record
        value=s.get(path)
        check(value[job.code]==sha(verify.SOURCE/(job.script+".py")),"input version")
        items[job.script[6:]]=value
        keys[job.script]=sha(path)
    return items,keys


def main():
    os.umask(0o077)
    s.check_dirs()
    check(not OUT.exists(),"new workspace required")
    data,keys=inputs()
    batch,size,summary=inspect(data)
    print("BATCHES",len(batch),len(summary),size)
    for k,row in summary.items():
        print(k,row["batches"],row["cells"],"min %.6g"%row["minimum"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=keys["fiber_detection"],inputs=keys,
                    multiplier=size,batches=batch,panels=summary))
    print("MULTIPLICITY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
