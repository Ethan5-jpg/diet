"""Verify or recompute the PE experiments, including fit and draw procedures.

Set W and V to the two finished parent workspaces. Set U to a new private
workspace. Use python -B pe_replay.py --run there, then --replay for a
second run under U_replay, and --check to compare all paired results.
Optional names select a subset and its transitive dependencies.
Existing outputs are only validated. Never replace an unequal result.
"""
import argparse
import ast
from graphlib import TopologicalSorter
from hashlib import sha256
import json
import os
import subprocess
import sys
import pe_core as p
from inventory import check,sha


def steps():
    out={}
    for src in sorted(p.ROOT.glob("pe_*.py")):
        if src.stem in ("pe_core","pe_stats","pe_replay"):
            continue
        check(src.is_file() and not src.is_symlink(),"script")
        calls=[n for n in ast.walk(ast.parse(src.read_text(encoding="utf8")))
               if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
               and isinstance(n.func.value,ast.Name) and n.func.value.id=="p"]
        writes=[n for n in calls if n.func.attr=="write"]
        check(len(writes)==1,"one output "+src.stem)
        a=writes[0]
        check(all(k.arg!="parents" for k in a.keywords),"positional dependencies")
        deps=() if len(a.args)<3 else tuple(ast.literal_eval(a.args[2]))
        reads={ast.literal_eval(n.args[0]) for n in calls if n.func.attr=="result"}
        check(set(deps)==reads and len(reads)==len(deps),"dependencies "+src.stem)
        out[src.stem]=deps
    return out


def sequence(dep,targets):
    order=list(TopologicalSorter(dep).static_order())
    check(set(order)==set(dep) and set(targets)<=set(order),"unknown script")
    wanted=set(targets) or set(order)
    for n in reversed(order):
        if n in wanted:
            wanted.update(dep[n])
    return [s for s in order if s in wanted]


def verify(root,name,dep):
    prior=p.U
    try:
        p.U=root
        p.result(name)
        path=root/(name+".json")
        obj=json.loads(path.read_bytes())
        check(set(obj["parents"])==set(dep[name]),"output dependency "+name)
        return sha(path)
    finally:
        p.U=prior


def run(root,todo,dep,mode):
    base=p.U
    env=dict(os.environ,U=str(root))
    if mode!="check":
        root.mkdir(mode=0o700,exist_ok=True)
        subprocess.run([sys.executable,"-B","-m","unittest","discover","-q"],
                       env=env,cwd=p.ROOT,check=True)
    hashes={}
    for name in todo:
        src=p.ROOT/(name+".py")
        f=root/(name+".json")
        if mode!="run":
            h=verify(base,name,dep)
        if mode!="check" and not f.exists():
            dest=root/(name+".repeat.log")
            check(not dest.is_symlink(),"log")
            print("BEGIN",name,flush=True)
            with dest.open("ab") as out:
                subprocess.run([sys.executable,"-B","-u",str(src)],cwd=p.ROOT,env=env,
                               stdout=out,stderr=subprocess.STDOUT,check=True)
        hashes[name]=verify(root,name,dep)
        if mode!="run":
            check(hashes[name]==h,"digest mismatch "+name)
        print("PASS",name,hashes[name][:16],flush=True)
    print("TOTAL",len(todo),mode)
    print("JSON",sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest())
    print("SOURCE",p.io.tree(p.ROOT))


def main():
    args=argparse.ArgumentParser(description=__doc__)
    mode=args.add_mutually_exclusive_group(required=True)
    for opt in ("run","replay","check"):
        mode.add_argument("--"+opt,action="store_const",const=opt,dest="mode")
    args.add_argument("names",nargs="*")
    a=args.parse_args()
    deps=steps()
    todo=sequence(deps,a.names)
    p.prepare()
    root=p.U if a.mode=="run" else p.U.with_name(p.U.name+"_replay")
    check(not root.is_symlink(),"output link")
    run(root,todo,deps,a.mode)


if __name__=="__main__":
    main()
