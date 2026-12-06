"""Compare locked clinical/diet predictions with stool main effects and fiber interactions."""
import argparse
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd

HOST = ["age_calendar_years","sex_code","bmi","hba1c"]
MEAL = ["log_energy","carb","fat","protein","fiber_density","hour_sin","hour_cos","log_gap"]
TAXA = ["T023","T046","T068","T096"]
OUTCOMES = {"premeal":"baseline_glucose","postmeal":"net_mean"}
METHODS = ("clinical_diet","stool_main","stool_fiber")
MIN_BEFORE = 100


def design(frame, columns, train):
    values = frame[columns].to_numpy(float)
    values[~np.isfinite(values)] = np.nan
    fill = np.full(len(columns), 0.)
    limits = np.zeros((2,len(columns)))
    has_data = np.isfinite(values[train]).any(axis=0)
    fill[has_data] = np.nanmedian(values[train][:,has_data],axis=0)
    limits[:,has_data] = np.nanquantile(values[train][:,has_data],[.01,.99],axis=0)
    missing = ~np.isfinite(values)
    values = np.clip(np.where(missing,fill,values),limits[0],limits[1])
    mean,scale = values[train].mean(axis=0),values[train].std(axis=0)
    values = (values-mean)/np.where(scale>1e-10,scale,1.0)
    return values,missing[:,missing[train].any(axis=0)].astype(float)


def correction(y, z, protect, train, weights):
    w = weights[train]
    projected = np.linalg.lstsq(protect[train]*w[:,None],z[train]*w[:,None],rcond=None)[0]
    clean = z-protect@projected
    energy = np.sum(w[:,None]**2*clean[train]**2,axis=0)
    clean /= np.where(energy>1e-14,np.sqrt(energy),1.0)
    fitted = clean[train]*w[:,None]
    coef = np.linalg.solve(fitted.T@fitted+.02*np.eye(z.shape[1]),fitted.T@(y[train]*w))
    return clean@coef


def predict(d, outcome, train, test):
    y = d[OUTCOMES[outcome]].to_numpy(float)
    columns = HOST+MEAL+([] if outcome=="premeal" else ["baseline_glucose","pre_slope_per_min"])
    base,missing = design(d,columns,train)
    fiber = base[:,columns.index("fiber_density")]
    squares = base[:,[columns.index(c) for c in ("carb","fiber_density")]]**2
    x = np.column_stack([np.ones(len(d)),base,squares,missing])
    gut,_ = design(d,TAXA,train)
    wt = 1/d.groupby("participant_id")["participant_id"].transform("size").to_numpy(float)
    wt /= wt[train].sum()
    w = np.sqrt(wt)
    coef = np.linalg.lstsq(x[train]*w[train,None],y[train]*w[train],rcond=None)[0]
    main = x@coef
    # The stool correction uses only static host attributes from the held-out person.
    host,host_missing = design(d,HOST,train)
    static = np.column_stack([np.ones(len(d)),host,host_missing])
    add_stool = correction(y-main,gut,static,train,w)
    protect = np.column_stack([x,gut])
    add_interaction = correction(y-main-add_stool,gut*fiber[:,None],protect,train,w)
    return np.column_stack([main[test],(main+add_stool)[test],(main+add_stool+add_interaction)[test]])


def centered(a, people):
    a = np.asarray(a,float)
    p = pd.DataFrame(a)
    return (p-p.groupby(np.asarray(people)).transform("mean")).to_numpy()


def measure(d, predictions, y):
    _, family = np.unique(d.split_unit_id.astype(str),return_inverse=True)
    weight = 1/d.groupby("participant_id").participant_id.transform("size").to_numpy(float)
    error = weight[:,None]*(y[:,None]-predictions)**2
    tss = weight*(y-np.average(y,weights=weight))**2
    rss = error.sum(axis=0)
    delta = np.column_stack([error[:,0]-error[:,1],error[:,0]-error[:,2],error[:,1]-error[:,2]])
    point = 100*delta.sum(axis=0)/tss.sum()
    family_delta = np.array([np.bincount(family,weights=k) for k in delta.T]).T
    family_tss = np.bincount(family,weights=tss)
    rng = np.random.default_rng(2026120612)
    draws = []
    for _ in range(10):
        counts = rng.multinomial(len(family_tss),np.full(len(family_tss),1/len(family_tss)),size=200)
        draws.append(100*(counts@family_delta)/(counts@family_tss)[:,None])
    interval = np.quantile(np.concatenate(draws),[.025,.975],axis=0).T
    return {
        "r2":dict(zip(METHODS,(1-rss/tss.sum()).tolist())),
        "mae_mgdl":dict(zip(METHODS,np.average(np.abs(y[:,None]-predictions),weights=weight,axis=0).tolist())),
        "delta_r2_pp": {k:{"point":float(p),"ci":ci.tolist()} for k,p,ci in zip(
            ("stool_main_minus_base","stool_total_minus_base","fiber_minus_stool_main"),point,interval,strict=True)},
    }


def partitions(d, mode):
    ids = d.split_unit_id.astype(str)
    if mode=="household_cv":
        fold = d.cv_fold.to_numpy(int)
        if set(np.unique(fold))!=set(range(5)) or d.groupby(ids).cv_fold.nunique().max()!=1:
            raise ValueError("Archived discovery family folds did not validate")
        return [(fold!=f,fold==f) for f in range(5)]
    spans = d.groupby(ids).day.agg(["min","max"]).sort_values("min")
    cutoff = spans["min"].iloc[(3*len(spans))//4]
    train = ids.isin(spans.index[spans["max"]<cutoff]).to_numpy()
    test = ids.isin(spans.index[spans["min"]>=cutoff]).to_numpy()
    if train.sum()==0 or test.sum()==0 or not d.loc[train,"day"].max()<d.loc[test,"day"].min():
        raise ValueError("Temporal split has no strictly separated periods")
    return [(train,test)]


def evaluate(d, mode, plans=None):
    if plans is None:
        plans = partitions(d,mode)
    selected = np.logical_or.reduce([t for _,t in plans])
    score = d.loc[selected]
    result = {"people":int(score.participant_id.nunique()),"meals":len(score),
              "families":int(score.split_unit_id.nunique()),"folds":[],"outcomes":{}}
    for train,test in plans:
        if set(d.loc[train,"split_unit_id"]) & set(d.loc[test,"split_unit_id"]):
            raise ValueError("A family is shared by the training and test sets")
        row = dict(train_people=int(d.loc[train,"participant_id"].nunique()),
                   test_people=int(d.loc[test,"participant_id"].nunique()))
        if mode=="later_calendar":
            row.update(last_train_day=str(d.loc[train,"day"].max()),first_test_day=str(d.loc[test,"day"].min()))
        result["folds"].append(row)
    for name,k in OUTCOMES.items():
        fitted = np.full((len(d),len(METHODS)),np.nan)
        for train,test in plans:
            if np.isfinite(fitted[test]).any():
                raise ValueError("Duplicate test prediction")
            fitted[test] = predict(d,name,train,test)
        pred = fitted[selected]
        y = score[k].to_numpy(float)
        if not np.isfinite(pred).all() or not np.isfinite(y).all():
            raise ValueError("Missing outcome or prediction")
        person = score.participant_id
        between = pd.DataFrame(np.column_stack([y,pred])).assign(
            participant_id=person.to_numpy(),split_unit_id=score.split_unit_id.to_numpy()).groupby(
                ["participant_id","split_unit_id"],as_index=False).mean()
        result["outcomes"][name] = {
            "meal_level":measure(score,pred,y),
            "within_person":measure(score,centered(pred,person),centered(y[:,None],person)[:,0]),
            "participant_mean":measure(between,between[[1,2,3]].to_numpy(),between[0].to_numpy()),
        }
        main_only=result["outcomes"][name]["within_person"]["delta_r2_pp"]["stool_main_minus_base"]["point"]
        if abs(main_only)>1e-8:
            raise ValueError("Stool main effect changed within-person scores")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--audit",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--require-hba1c",action="store_true")
    args=parser.parse_args()
    d = pd.read_parquet(args.input)
    scope = "hba1c_available" if args.require_hba1c else "all_eligible"
    date_plan = None
    if args.require_hba1c:
        included = d.hba1c.notna().to_numpy()
        date_plan = [(train[included],test[included]) for train,test in partitions(d,"later_calendar")]
        d = d.loc[included].reset_index(drop=True)
    result = {"data":json.loads(args.audit.read_text()),"analysis_scope":scope,"comparisons":{}}
    if not d.final_role.eq("discovery").all():
        raise ValueError("Non-discovery participant detected")
    if d[["participant_id","split_unit_id","cv_fold","day"]].isna().any().any():
        raise ValueError("Missing validation identity or date")
    if d.groupby("participant_id").split_unit_id.nunique().max()!=1:
        raise ValueError("Non-unique household assignment")
    for mode in ("household_cv","later_calendar"):
        plans = date_plan if mode=="later_calendar" else None
        result["comparisons"][mode] = evaluate(d,mode,plans)
        print("MEAL_RESULT",mode,result["comparisons"][mode]["people"],flush=True)
    before = d.loc[d.known_prior_stool].reset_index(drop=True)
    if before.participant_id.nunique()>=MIN_BEFORE:
        result["comparisons"]["stool_before_cgm"] = evaluate(before,"household_cv")
    else:
        result["prior_stool_status"] = {"people":int(before.participant_id.nunique()),"minimum":MIN_BEFORE}
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print("HPP_MEAL_PARTITION_COMPLETE",flush=True)


if __name__=="__main__":
    main()
