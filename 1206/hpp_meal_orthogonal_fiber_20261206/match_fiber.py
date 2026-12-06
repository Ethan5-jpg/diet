"""Fit and validate fiber modification on matched high- and low-fiber meals."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import fit_fiber as fiber
from fit_fiber import FAMILY, MAIN, PID, Y, main_effect, prior

HOST = fiber.HOST
TESTS = ("matched_compact","matched_kernel")
NAMES = (MAIN,HOST)+TESTS
MEAL_BUILD_SHA = "1d3850d38ef2aabd01b36c876fc7e7d2bf5cd79eec3cdf1a370ef6a4cb0ddd97"


def matched(d):
    """Use dietary and premeal measurements, then forbid sharing any meal across pairs."""
    parts = []
    for _, frame in d.groupby(PID, sort=False):
        dose = frame.fiber_density.to_numpy(float)
        split = np.median(dose)
        lower, upper = np.flatnonzero(dose <= split), np.flatnonzero(dose > split)
        if not len(lower) or not len(upper):
            continue
        date = pd.to_datetime(frame.day).to_numpy(dtype="datetime64[D]")
        link = frame.connection_id.to_numpy()
        stamp = np.arctan2(frame.hour_sin,frame.hour_cos).to_numpy()*12/np.pi

        def gap(v):
            values = np.asarray(v)
            return values[upper][None,:]-values[lower][:,None]

        carbs = abs(gap(frame.carb))/10
        energy = abs(gap(frame.log_energy))/np.log(1.25)
        pre = abs(gap(frame.baseline_glucose))/12
        clock = abs((gap(stamp)+12)%24-12)/2
        days = abs(gap(date)/np.timedelta64(1,"D"))
        gap_dose = gap(dose)
        same_link = link[lower][:,None]==link[upper][None,:]
        have = (days>=1)&(days<=14)&same_link&(gap_dose>=3)&(carbs<=1)&(energy<=1)&(pre<=1)&(clock<=1)
        distance = carbs**2+energy**2+pre**2+clock**2
        r,c = linear_sum_assignment(np.where(have,distance,1e9))
        ok = have[r,c]
        indices = frame.index.to_numpy()
        parts.extend(zip(indices[lower[r[ok]]],indices[upper[c[ok]]]))
    pairs = np.asarray(parts,dtype=int).reshape(-1,2)
    if len(np.unique(pairs)) != 2*len(pairs):
        raise ValueError("A meal was reused in more than one matched contrast")
    return pairs


def outcome_baseline(d, train, static, pcs, person_index, people_train, supported, design):
    y = d[Y].to_numpy(float)
    w = prior.ref.weight(d)
    wt = np.sqrt(w[train]/w[train].sum())
    beta = np.linalg.lstsq(design[train]*wt[:,None],y[train]*wt,rcond=None)[0]
    original = design@beta
    n = len(people_train)
    r = np.bincount(person_index[train],weights=(w*(y-original))[train],minlength=n)
    both = people_train & supported
    host = static[np.flatnonzero(~d[PID].duplicated())]
    extra = prior.original.correction(r,pcs,host,both,np.ones(n)/np.sqrt(both.sum()))
    extra[~supported] = 0.
    return original+extra[person_index],host


def fit_matched(d, train, people, matrices, taxa, project, earlier, later):
    pos = pd.Index(people[PID]).get_indexer(d[PID])
    person_train = people[PID].isin(d.loc[train,PID]).to_numpy(bool)
    linear,kernel,pcs,supported,_ = main_effect.substrate(project,people,person_train,matrices,taxa)
    designs,static,*_ = prior.context_features(d,train)
    base,host = outcome_baseline(d,train,static,pcs,pos,person_train,supported,designs["combined"])
    density,y = d.fiber_density.to_numpy(float),d[Y].to_numpy(float)
    low,high = earlier.T
    scale = np.median(density[high]-density[low])
    dose = (density[high]-density[low])/scale
    target = (y[high]-y[low])-(base[high]-base[low])
    w = prior.ref.weight(d.iloc[high])
    info,moment = fiber.moments(dose,target,pos[high],w,len(people))
    available = person_train & (info > 1e-8)
    joint = available & supported
    age,_,bmi,a1c = host[:,1:5].T
    protected = np.column_stack([host,age**2,bmi**2,a1c**2,age*bmi,age*a1c,bmi*a1c])
    host_full,host_delta = fiber.host_slope(info,moment,protected,available)
    score = moment-info*host_full
    compact = fiber.compact_features(pcs,matrices,person_train)
    mixture = np.column_stack([compact,linear,kernel])/np.sqrt(3)
    slopes = (fiber.ridge_slope(compact,protected,info,score,joint,.12),
              fiber.ridge_slope(mixture,protected,info,score,joint,.08))
    low,high = later.T
    delta = np.minimum((density[high]-density[low])/scale,np.quantile(dose,.99))
    base_delta = base[high]-base[low]
    host_pred = base_delta+.5*delta*host_delta[pos[high]]
    for fit in slopes:
        fit[~supported] = 0.
    result = {MAIN:base_delta,HOST:host_pred}
    result.update({name:host_pred+.5*delta*fit[pos[high]] for name,fit in zip(TESTS,slopes)})
    return base,result


def verify_discovery_trace(d, train, cache):
    builder = HERE.parent/"hpp_meal_partition_20261206/prepare_meals.py"
    if prior.digest(builder)!=MEAL_BUILD_SHA:
        raise ValueError("Original single-connection enrollment code changed")
    # The signed discovery cache records the trace window without storing the connection ID.
    cols = [PID,"day","trace_start_day","trace_end_day"]
    rows = pd.read_parquet(cache,columns=cols).iloc[d.loc[train,"meal_row"].astype(int)]
    pd.testing.assert_frame_equal(rows[[PID,"day"]].reset_index(drop=True),
                                  d.loc[train,[PID,"day"]].reset_index(drop=True))
    complete = rows[["trace_start_day","trace_end_day"]].notna().all(axis=1)
    inside = rows.day.ge(rows.trace_start_day)&rows.day.le(rows.trace_end_day)
    if (not (complete&inside).all()
            or rows[[PID,"trace_start_day","trace_end_day"]].drop_duplicates().duplicated(PID).any()):
        raise ValueError("Single discovery trace cannot be verified")
    d.loc[train,"connection_id"] = "verified_discovery_trace"


def freeze(args):
    d,train,held,_,receipt = prior.inputs(args)
    verify_discovery_trace(d,train,args.cache)
    people = main_effect.get_people(d)
    matrices,taxa,_,_ = prior.verify_and_load(args.project,people,prior.digest)
    fit_pairs,test_pairs = matched(d.loc[train]),matched(d.loc[~train])
    fit_count = int(d.iloc[fit_pairs[:,1]][FAMILY].nunique())
    score_count = int(d.iloc[test_pairs[:,1]][FAMILY].nunique())
    print("MATCHED_SUPPORT",fit_count,len(fit_pairs),score_count,len(test_pairs),flush=True)
    if min(fit_count,score_count)<200:
        raise ValueError("Matched endpoint has fewer than 200 eligible households per role")
    base,results = fit_matched(d,train,people,matrices,taxa,args.project,fit_pairs,test_pairs)
    old_path = args.prior_micro/"predictions_TRE_ONLY.parquet"
    if prior.digest(old_path)!=main_effect.PRIOR_PREDICTION_SHA:
        raise ValueError("Original frozen model changed")
    old = pd.read_parquet(old_path,columns=prior.IDENTITY+[MAIN])
    pd.testing.assert_frame_equal(held[prior.IDENTITY],old[prior.IDENTITY])
    np.testing.assert_allclose(base[~train],old[MAIN],atol=1e-8,rtol=0)
    low,high = (test_pairs-int(train.sum())).T
    pred = held.iloc[high][[PID,FAMILY]].reset_index(drop=True).assign(low=low,high=high,**results)
    if not np.isfinite(pred[list(NAMES)].to_numpy()).all():
        raise ValueError("Some pair predictions failed coverage")
    label = args.work/"pairs_TRE_ONLY.parquet"
    pred.to_parquet(label,index=False)
    fiber_hash = prior.digest(Path(fiber.__file__))
    if fiber_hash != args.fiber_sha:
        raise ValueError("Primary fiber implementation changed")
    prior.write_json(args.work/"pair_lock.json",dict(
        code_sha256=prior.digest(Path(__file__)),fiber_sha256=fiber_hash,pair_sha256=prior.digest(label),
        features_sha256=receipt["feature_sha256"],features_receipt_sha256=prior.digest(args.features/"features_receipt.json"),
        fit_families=fit_count,fit_pairs=len(fit_pairs),test_families=score_count,test_pairs=len(test_pairs),
        test_people=int(pred[PID].nunique()),held_outcomes_read=False,
        dose_median_gap=float(np.median(d.iloc[test_pairs[:,1]].fiber_density.to_numpy()-d.iloc[test_pairs[:,0]].fiber_density.to_numpy())),
        max_premeal_difference=12,max_carb_difference=10,max_meal_clock_hours=2,
        max_energy_ratio=1.25,min_density_difference=3,
    ))
    print("MATCHED_FROZEN",fit_count,len(fit_pairs),score_count,len(test_pairs),flush=True)


def paired_score(d,y,p):
    w = prior.ref.weight(d)
    _,group = np.unique(d[FAMILY],return_inverse=True)
    n = group.max()+1
    resample = np.random.default_rng(631504).multinomial(n,np.full(n,1/n),size=fiber.DRAWS)
    keys = [(HOST,MAIN)]+[(method,ref) for method in TESTS for ref in (MAIN,HOST)]
    losses = (y[:,None]-p)**2
    after,before = ([NAMES.index(key) for key in subset] for subset in zip(*keys))
    gains = losses[:,before]-losses[:,after]
    y = y-np.average(y,weights=w)
    centered = w@y**2
    point = 100*(w@gains)/centered
    fields = np.column_stack([np.ones(len(w)),y,y**2,gains])
    blocks = np.column_stack([np.bincount(group,weights=w*col) for col in fields.T])
    q = resample@blocks
    boot = 100*q[:,3:]/(q[:,[2]]-q[:,[1]]**2/q[:,[0]])
    scale = boot.std(axis=0)
    bound = np.quantile(np.max(abs(boot-point)/np.maximum(scale,1e-12),axis=1),.95)
    return dict(r2=dict(zip(NAMES,(1-(w@losses)/centered).tolist())),
                changes_pp={a+"_vs_"+b:[float(v),float(v-bound*s),float(v+bound*s)]
                            for (a,b),v,s in zip(keys,point,scale)})


def score(args):
    code_path = Path(__file__)
    pair_path = args.work/"pairs_TRE_ONLY.parquet"
    features = args.features/"reserved_features_TRE_ONLY.parquet"
    receipt = args.features/"features_receipt.json"
    lock = json.loads((args.work/"pair_lock.json").read_bytes())
    paths = dict(code_sha256=code_path,fiber_sha256=Path(fiber.__file__),pair_sha256=pair_path,
                 features_sha256=features,features_receipt_sha256=receipt)
    if any(prior.digest(path)!=lock[key] for key,path in paths.items()):
        raise ValueError("Matched predictions or input weights changed before evaluation")
    source = json.loads(receipt.read_bytes())
    if (source["meal_code_sha256"] != prior.digest(prior.REFERENCE/"hppmeal/cgm.py")
            or source["meal_config_sha256"] != prior.digest(prior.REFERENCE/"config/default.json")):
        raise ValueError("Registered outcome definition changed")
    d,p = pd.read_parquet(features),pd.read_parquet(pair_path)
    idx = np.unique(np.r_[p.low.to_numpy(),p.high.to_numpy()])
    held = d.iloc[idx]
    for key in (PID,FAMILY):
        if not np.array_equal(d.iloc[p.low][key],p[key]) or not np.array_equal(d.iloc[p.high][key],p[key]):
            raise ValueError("Matched prediction identity changed")
    cfg,cgm = prior.read_config()
    refs = dict(tuple(prior.index_for(args.dataset,held[PID].unique()).groupby(PID)))
    jobs = ((pid,refs[pid],group) for pid,group in held.groupby(PID))
    y = np.full(len(d),np.nan)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j,result in enumerate(pool.map(partial(prior.labels,dataset=args.dataset,config=cfg,cgm=cgm),jobs),1):
            y[result.index] = result.to_numpy(float)
            if j%300==0:
                print("MATCHED_REPLAY",j,flush=True)
    contrast = y[p.high]-y[p.low]
    if not np.isfinite(contrast).all():
        raise ValueError("Unable to reconstruct the prespecified meals in a pair")
    result = paired_score(p,contrast,p[list(NAMES)].to_numpy(float))
    prior.write_json(args.output,dict(lock=lock,**result,point_interval_order=["point","lower","upper"]))
    print("MATCHED_COMPLETE",len(p),flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","score"))
    for key in ("features","work","project","dataset","cache","validated","discovery-context","prior-micro","output"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--fiber-sha")
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    required = ("features","work")+(("project","cache","validated","discovery_context","prior_micro","fiber_sha")
                                    if args.stage=="freeze" else ("dataset","output"))
    if any(getattr(args,key) is None for key in required):
        parser.error("The selected stage is missing a required path")
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Private pair predictions must stay within the TRE work area")
    main_effect.assert_sources()
    if prior.digest(fiber.MAIN_DIR/"compare_main.py") != fiber.MAIN_CODE_SHA:
        raise ValueError("The baseline helper changed")
    if args.stage=="freeze":
        args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
        freeze(args)
    else:
        if args.output.exists():
            parser.error("Choose a new output")
        score(args)


HERE = Path(__file__).resolve().parent
if __name__=="__main__":
    run()
