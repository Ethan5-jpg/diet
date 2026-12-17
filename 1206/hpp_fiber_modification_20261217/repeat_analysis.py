"""Run the additions in a fresh private sibling workspace and verify outputs.

For a first run set W to the completed mediation workspace, V to an empty
private path and run python -B repeat_analysis.py --run. For a fresh replay
use python -B repeat_analysis.py --replay. Use --check to compare both trees.
Default order is topological. Optional positional targets include parents.
No changes are made to the prior analysis or the original results in replay.
Only an aggregate digest and run status are printed by this driver.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from hashlib import sha256
import study_io as io
from inventory import check,sha

DEP={
    "schedule_check":(),
    "primary":("schedule_check",),
    "serum_resample":("primary",),
    "dxa_resample":("primary",),
    "dxa_timing":("primary",),
    "after_stool":("schedule_check",),
    "day_audit":("after_stool",),
    "clinical_later":("day_audit",),
    "trajectory":("after_stool",),
    "predict_follow":("primary",),
    "stable_cv":("predict_follow",),
    "phenotype_scan":("primary",),
    "external_panels":("phenotype_scan",),
    "dxa_regions":("phenotype_scan",),
    "lysope_detail":("phenotype_scan",),
    "lysope_refit":("lysope_detail",),
    "lysope_specificity":("lysope_detail",),
    "history_panel":("lysope_specificity",),
    "class_shift":("history_panel","lysope_specificity"),
    "molecule_cv":("lysope_detail",),
    "real_diary":("primary",),
    "pe_refit":("class_shift",),
    "nmr_detail":("external_panels",),
    "late_path":("clinical_later",),
    "diary_tg":("nmr_detail",),
    "paired_diet":("trajectory",),
    "tg_path":("diary_tg",),
    "product_agreement":("paired_diet",),
    "tg_times":("diary_tg","stable_cv"),
    "product_oof":("product_agreement",),
    "curve_panel":("primary","class_shift","lysope_detail","dxa_regions","diary_tg"),
    "community_serum":("curve_panel",),
    "repeat_tg":("tg_times",),
    "selected_cv":("class_shift","trajectory","dxa_regions","curve_panel"),
    "pe_search":("selected_cv","class_shift"),
}


def sequence(targets):
    todo=set()
    for name in reversed(DEP):
        if name in targets or name in todo:
            todo.add(name)
            todo.update(DEP[name])
    out=[]
    for name,parents in DEP.items():
        check(set(parents)<=set(out),"dependency order")
        out.append(name)
    check(set(targets)<=set(DEP),"unknown request")
    return [k for k in out if not targets or k in todo]


def validate(folder,name):
    p=folder/(name+".json")
    check(p.is_file() and not p.is_symlink(),"missing "+name)
    data=json.loads(p.read_bytes())
    check(data["base"]==io.BASE_HASH and name+".py" in data["code"],"source "+name)
    for k,v in data["code"].items():
        check(Path(k).name==k and k.endswith(".py") and sha(io.HERE/k)==v,"source changed "+k)
    check(set(data["parents"])==set(DEP[name]),"parents "+name)
    for key,value in data["parents"].items():
        check(sha(folder/(key+".json"))==value,"parent changed "+key)
    return data


def distance(a,b,key="data"):
    if type(a) is not type(b):
        raise ValueError("type "+key)
    if isinstance(a,dict):
        check(a.keys()==b.keys(),"keys "+key)
        return max((distance(a[k],b[k],key+"."+k) for k in a),default=0.)
    if isinstance(a,list):
        check(len(a)==len(b),"length "+key)
        return max((distance(x,y,key) for x,y in zip(a,b)),default=0.)
    if isinstance(a,float):
        check(math.isfinite(a) and math.isfinite(b) and
              math.isclose(a,b,rel_tol=1.e-9,abs_tol=1.e-10),"numeric change "+key)
        return abs(a-b)
    check(a==b,"value "+key)
    return 0.


def execute(root,name):
    path=io.HERE/(name+".py")
    check(path.is_file() and not path.is_symlink(),"entry")
    env=dict(os.environ,V=str(root))
    print("BEGIN",name,flush=True)
    with (root/(name+".repeat.log")).open("ab") as f:
        code=subprocess.run([sys.executable,"-B","-u",str(path)],cwd=io.HERE,env=env,
                            stdout=f,stderr=subprocess.STDOUT,check=False).returncode
    check(code==0,"failed "+name)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    options=arg.add_mutually_exclusive_group(required=True)
    for k in ("run","replay","check"):
        options.add_argument("--"+k,action="store_true")
    arg.add_argument("steps",nargs="*")
    p=arg.parse_args()
    todo=sequence(p.steps)
    io.preflight()
    base=io.V
    path=base if p.run else base.with_name(base.name+"_replay")
    check(not path.is_symlink(),"workspace link")
    if not p.check:
        path.mkdir(mode=0o700,exist_ok=True)
        subprocess.run([sys.executable,"-B","-m","unittest","discover","-q"],check=True,
                       cwd=io.HERE,env=dict(os.environ,V=str(path)))
    same=0
    source={}
    replay={}
    maximum=0.
    for name in todo:
        if not p.run:
            a=validate(base,name)
        f=path/(name+".json")
        if not p.check and not f.exists():
            execute(path,name)
        b=validate(path,name)
        if not p.run:
            check(a["code"]==b["code"],"code reference "+name)
            delta=distance(a["data"],b["data"])
        else:
            delta=0.
        maximum=max(maximum,delta)
        source[name]=sha(base/(name+".json"))
        replay[name]=sha(f)
        identical=source[name]==replay[name]
        same+=int(identical)
        print("PASS",name,"exact" if identical else "numeric",delta,flush=True)
    def stamp(d):
        return sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
    print("TOTAL",len(todo),"EXACT",same,"MAX",maximum)
    print("V",stamp(source))
    print("RUN",stamp(replay))
    print("PY",io.tree(io.HERE))


if __name__=="__main__":
    main()
