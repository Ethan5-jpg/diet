"""Verify or recompute the grain and lipid experiments, including fit and draw procedures.

Set W, V and U to the three finished parent workspaces. Set G to a new private
workspace. Use python -B g_replay.py --run there, then --replay for a
second run under G_replay, and --check to compare all paired results.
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
import gbase as g
from inventory import check,sha


def steps():
    out={}
    for src in sorted(g.ROOT.glob("grain_*.py")):
        check(src.is_file() and not src.is_symlink(),"script")
        calls=[n for n in ast.walk(ast.parse(src.read_text(encoding="utf8")))
               if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
               and isinstance(n.func.value,ast.Name) and n.func.value.id=="g"]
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
    prior=g.G
    try:
        g.G=root
        g.result(name)
        path=root/(name+".json")
        obj=json.loads(path.read_bytes())
        check(set(obj["parents"])==set(dep[name]),"output dependency "+name)
        return sha(path)
    finally:
        g.G=prior


def run(root,todo,dep,mode):
    base=g.G
    env=dict(os.environ,G=str(root))
    if mode!="check":
        root.mkdir(mode=0o700,exist_ok=True)
        subprocess.run([sys.executable,"-B","-m","unittest","discover","-q"],
                       env=env,cwd=g.ROOT,check=True)
    hashes={}
    for name in todo:
        src=g.ROOT/(name+".py")
        f=root/(name+".json")
        if mode!="run":
            h=verify(base,name,dep)
        if mode!="check" and not f.exists():
            dest=root/(name+".repeat.log")
            check(not dest.is_symlink(),"log")
            print("BEGIN",name,flush=True)
            with dest.open("ab") as out:
                subprocess.run([sys.executable,"-B","-u",str(src)],cwd=g.ROOT,env=env,
                               stdout=out,stderr=subprocess.STDOUT,check=True)
        hashes[name]=verify(root,name,dep)
        if mode!="run":
            check(hashes[name]==h,"digest mismatch "+name)
        print("PASS",name,hashes[name][:16],flush=True)
    print("TOTAL",len(todo),mode)
    print("JSON",sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest())
    print("SOURCE",g.p.io.tree(g.ROOT))


def main():
    args=argparse.ArgumentParser(description=__doc__)
    mode=args.add_mutually_exclusive_group(required=True)
    for opt in ("run","replay","check"):
        mode.add_argument("--"+opt,action="store_const",const=opt,dest="mode")
    args.add_argument("names",nargs="*")
    a=args.parse_args()
    deps=steps()
    todo=sequence(deps,a.names)
    g.prepare()
    root=g.G if a.mode=="run" else g.G.with_name(g.G.name+"_replay")
    check(not root.is_symlink(),"output link")
    run(root,todo,deps,a.mode)


if __name__=="__main__":
    main()
