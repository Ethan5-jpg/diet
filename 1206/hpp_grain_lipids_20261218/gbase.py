"""Grain source study. Use W, V and U for the three frozen parent studies.

G is a private result location outside all code and parent result directories.
Only aggregate statistics may be written. Never print food labels or IDs.
"""
from pathlib import Path
import sys
import os
import json

ROOT=Path(__file__).resolve().parent
PE=ROOT.parent/"hpp_pe_followup_20261217"
LOCK="6381af8ec4041b88f6259bfe76bd318d0e0ba3475dc6ce118cc7c45ce7a48a97"
sys.path.insert(0,str(PE))
import pe_core as p
import pe_stats as st
import pe_records as rec
import pe_grains as gr
import pe_common_sources as panel
import numpy as np
import pandas as pd
from inventory import PID,FAM,DAY,KEY,read,date,check,raw,sha,shared

G=Path(os.environ.get("G",str(p.WORK.parent/ROOT.name)))
SPECIES=("E","B")
OFFICIAL={"wholebread":"Bread_wholewheat","bread":"Bread",
          "wholeside":"Pasta, Grains and Side dishes_wholewheat",
          "side":"Pasta, Grains and Side dishes","cereal":"Cereals"}
PARENTS=("pe_common_sources","pe_grains","pe_records","pe_grain_paths","pe_grain_serum")


def prepare():
    p.prepare()
    check(p.io.tree(PE)==LOCK,"changed upstream code")
    check(G.is_absolute() and not G.is_symlink() and all(
        not G.resolve().is_relative_to(q.resolve()) and not q.resolve().is_relative_to(G.resolve())
        for q in (ROOT.parent,p.WORK,p.io.V,p.U,p.RAW)),"isolated workspace")
    G.mkdir(mode=0o700,parents=True,exist_ok=True)
    for parent in PARENTS:
        p.result(parent)
    check(p.result("pe_records")["event_hash"]==sha(rec.EVENT),"diary identity")


def base():
    return {n:sha(p.U/(n+".json")) for n in PARENTS}


def write(script,data,parents=()):
    name=Path(script).name
    code={name,"gbase.py"}
    for mod in tuple(sys.modules.values()):
        file=getattr(mod,"__file__",None)
        if isinstance(file,str) and file.endswith(".py") and Path(file).parent==ROOT:
            code.add(Path(file).name)
    payload=dict(data=data,base=base(),upstream=LOCK,code={n:sha(ROOT/n) for n in sorted(code)},
                 parents={s:sha(G/(s+".json")) for s in parents})
    target=G/(Path(script).stem+".json")
    check(not target.is_symlink(),"result must be a regular file")
    b=json.dumps(payload,sort_keys=True,allow_nan=False,indent=1).encode()
    if not target.exists():
        with target.open("xb") as w:
            w.write(b)
    check(target.read_bytes()==b,"existing output differs")
    print("PASS",target.stem,sha(target),flush=True)


def result(name):
    target=G/(name+".json")
    check(target.is_file() and not target.is_symlink(),"missing "+name)
    x=json.loads(target.read_bytes())
    check(x["base"]==base() and x["upstream"]==LOCK and name+".py" in x["code"],"parent study")
    for file,h in x["code"].items():
        check(Path(file).name==file and sha(ROOT/file)==h,"source "+file)
    for dep,h in x["parents"].items():
        check(sha(G/(dep+".json"))==h,"source result "+dep)
    return x["data"]


def show(*args):
    return p.nums(*args)


def logeb(ab,names):
    k=p.panel_indices(names)
    return np.log1p(ab[:,[k[2],k[1]]]/.0001)


def count(a):
    n=int(np.asarray(a,dtype=bool).sum())
    return n if n>=10 else "<10"
