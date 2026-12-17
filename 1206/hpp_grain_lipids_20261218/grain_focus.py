"""Time controls, measurement definitions, simple slopes and alternative adjustment.

Cases were selected after looking at the full survey screen. These are
sensitivity checks, not additional independent tests. All intervals use
the delete-household jackknife on fixed transformations.
"""
import gbase as g
import gfocal as f
import gserum as a
from gbase import p,check
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def dictionary():
    file=g.raw("lipid").parent/"metadata/serum_lipidomics_data_dictionary.csv"
    d=pd.read_csv(file,dtype=str)
    schema=set(pq.read_schema(g.raw("lipid")).names)
    cols=[k for k in ("description_string","units","transformation","field_title","description") if k in d]
    meta={}
    for key,name in f.CASES.values():
        block=d.loc[d.tabular_field_name.eq(name),cols]
        if len(block):
            meta[name]=block.iloc[0].fillna("").to_dict()
            print("ASSAY",name,meta[name])
    extra=d.loc[d.tabular_field_name.isin(schema)].groupby(["units","transformation"]).size()
    print("META",d.shape,len(schema),extra.to_dict(),flush=True)
    return dict(sha=g.sha(file),fields=meta)


def main():
    g.prepare()
    old=g.result("grain_influence")["results"]["molecules"]
    meta=dictionary()
    v=a.inputs()
    post=f.late(v)
    data={}
    for tag,(x,k) in f.CASES.items():
        cover=f.paired(v,x,k)
        print("COVER",tag,cover)
        results={}
        for z,c,x1,m,h,y in f.candidates(v,x,k,post):
            w=f.fit(c,x1,m,h,y)
            b=f.fit(c,x1,m,h,y,False)
            w.update(main=b)
            results[z]=w
            if tag=="pcether" or z in ("primary","prior","delta","match","late"):
                print("CHECK",tag,z,w["n"],g.show(*[w[j][l] for j in g.SPECIES
                      for l in ("beta","p")],w["both"]["p"],w["difference"]["p"],
                      b["E"]["beta"],b["E"]["p"]))
        u=results["primary"]
        for j in g.SPECIES:
            e=old["component"][x+"|"+k+"|"+j]
            check(np.allclose([u[j]["beta"],u[j]["p"]],[e["beta"],e["p"]]),"screen fit")
            check(np.isclose(results["delta"][j]["beta"],results["follow"][j]["beta"]-
                             results["prior"][j]["beta"]),"clock decomposition")
            print("SLOPE",tag,j,g.show(*[v for q in ("q25","q75") for v in
                       [u[j][q]["beta"],*u[j][q]["ci"]]]))
        data[tag]=dict(key=x,lipid=k,coverage=cover,rows=results)
    g.write(__file__,dict(meta=meta,cases=data),["grain_influence"])


if __name__=="__main__":
    main()
