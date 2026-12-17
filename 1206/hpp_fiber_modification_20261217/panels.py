"""Identical rows and prior endpoints to the original follow-up analyses."""
from dataclasses import dataclass

import study_io as io
import numpy as np
import pandas as pd
import fiber_forward as f
import fiber_partition as p
import serum_intervention as iv
import serum_forward as sf
import serum_sensitivity as risk
from inventory import FAM, check
from paths import clipped, zscore


@dataclass
class Panel:
    label: str
    groups: np.ndarray
    controls: dict
    raw: np.ndarray  # fiber density or calibrated proxy, score, Shannon, 3-taxa panel
    y: np.ndarray   # early (when available), later, both in SD of later
    past: np.ndarray
    role: np.ndarray

    def __post_init__(self):
        n = len(self.groups)
        check(all(len(v)==n and np.isfinite(v).all() for v in
                  [*self.controls.values(), self.raw, self.y, self.past]), "complete panel")
        check(self.raw.shape==(n,4) and self.y.shape[1] in (1,2), "measure columns")
        check(len(self.role)==n and (self.past.shape[1]>0)==(self.y.shape[1]==2), "time dimension")
        check(set(self.groups)==set(range(self.nf)), "cluster indexing")

    @property
    def nf(self):
        return int(max(self.groups))+1

    @property
    def primary(self):
        return "basic" if self.label=="serum" else "full"

    def series(self, model):
        c,y = self.controls[model],self.y
        d = {"follow":(c,y[:,-1])}
        if y.shape[1]==2:
            d["prior"] = (c,y[:,0])
            d["change"] = (c,y[:,1]-y[:,0])
            d["conditioned"] = (np.column_stack([c,self.past]),y[:,1])
        return d


def serum():
    t,waves,meta,parts = sf.locked()
    v = risk.enrich(t.loc[iv.strict(t)])
    check(len(v)==133 and (v.question<v.y0).all() and (v.y0<v.gut_date).all()
          and (v.gut_date<v.y1).all(), "strict serum times")
    taxa = parts[6]
    ab, ix = sf.stool(v,taxa)
    check(ix.equals(v.index), "serum gut order")
    m = io.gut_axes(ab,taxa,v.micro.to_numpy(float))
    raw = np.column_stack([v.x_predicted,m])
    y = sf.scaled(v[["serum0","serum1"]].to_numpy(float))
    cov = risk.designs(v)
    designs = dict(basic=cov["basic"],full=cov["combined"],survey=iv.design(v,"size"))
    panel = Panel("serum",pd.factorize(v[FAM])[0],designs,raw,y,y[:,:1],np.zeros(len(v)))
    return panel,v,(t,waves,meta,parts),ab


def dxa(d,cal,ref=""):
    t = d.loc[p.support(d,cal,ref)]
    check((t["last"]<t.gut_date).all() and (t.gut_date<cal["fatmass"].loc[t.index,"later_date"]).all(),
          "DXA chronology")
    data,scale,_ = p.inputs(t,cal,ref)
    designs = dict(basic=data["common"][0],full=data["full"][0],size=data["size"][0])
    raw = t[["fiber","m_fwd","gut_shannon","panel3"]].to_numpy(float)
    future = data["full"][1][:,2]
    y = np.column_stack([data["earlier"][1][:,2],future]) if ref else future[:,None]
    y = (y-y.mean(axis=0))/scale[2]
    past = data["earlier"][1][:,:2] if ref else np.empty((len(t),0))
    if ref:
        past = zscore(past)
    panel = Panel(ref or "later",pd.factorize(t[FAM])[0],designs,raw,y,past,t.role.to_numpy())
    return panel,t,data,scale


def all_panels():
    yield serum()[0]
    d,cal,*_ = f.input_data()
    for ref in ("","stool","diary"):
        yield dxa(d,cal,ref)[0]
