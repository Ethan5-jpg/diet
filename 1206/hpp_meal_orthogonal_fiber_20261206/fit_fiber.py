"""Test dietary fiber effect modification with fixed HPP meal and microbiome main effects."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
MAIN_DIR = HERE.parent/"hpp_meal_microbial_main_20261206"
sys.path.insert(0, str(MAIN_DIR))
import compare_main as main_effect
import test_modification as prior

PID, FAMILY, Y, MAIN = prior.PID, prior.FAMILY, prior.Y, prior.MAIN
HOST = "host_fiber"
METHODS = ("compact_ridge", "all_species_ridge", "nonlinear_kernel", "extra_trees",
           "nonlinear_dose", "direct_within_ridge", "ensemble")
NAMES = (MAIN, HOST)+METHODS
SHRINKAGE = (.25,.5,1.)
PRIMARY_MIN_PP = .02
DRAWS = 5000
MAIN_CODE_SHA = "e401ef09e5dc8b2aaa96173376c30425f0eb73d2a8116f700614bc92205a1aef"


def within(values, people):
    return prior.original.centered(values, people)


def fold_windows(d):
    spans = d.groupby(FAMILY).day.agg(["min", "max"]).sort_values("min")
    edges = [spans["min"].iloc[int(q*len(spans))] for q in (.4,.6,.8)]
    for left, end in zip(edges, edges[1:]+[spans["max"].max()+pd.Timedelta(days=1)]):
        train = d[FAMILY].isin(spans.index[spans["max"] < left]).to_numpy(bool)
        test = d[FAMILY].isin(spans.index[(spans["min"] >= left) & (spans["max"] < end)]).to_numpy(bool)
        if not train.any() or not test.any() or d.loc[train,"day"].max() >= d.loc[test,"day"].min():
            raise ValueError("Development requires strictly forward family windows")
        yield train, test, str(left.date())


def nuisance_matrix(d, host, state, diet, info, designs):
    # Include prior food and CGM context. Current fiber and the total fitted response are omitted.
    covariates = ["log_energy","carb","fat","protein","hour_sin","hour_cos","log_gap",
                  "baseline_glucose","pre_slope_per_min"]
    days = designs["same_day"][:, designs["personal_reference"].shape[1]:]
    return np.column_stack([host,d[covariates].to_numpy(float),state,diet,info,days])


def learner():
    return HistGradientBoostingRegressor(max_iter=85, max_leaf_nodes=15, min_samples_leaf=100,
                                        learning_rate=.075, l2_regularization=1., early_stopping=False)


def exposure(d, train):
    fiber = d.fiber_density.to_numpy(float)
    if not np.isfinite(fiber).all() or (fiber < 0).any():
        raise ValueError("Expected registered valid meal fiber densities")
    cap = np.quantile(fiber[train], .99)
    knot = np.quantile(fiber[train], .60)
    capped = np.minimum(fiber,cap)
    values = np.column_stack([capped,np.maximum(capped-knot,0.)])
    scale = values[train].std(axis=0)
    if (scale <= 0).any():
        raise ValueError("Fiber dose basis has no training support")
    return values/scale


def orthogonal(d, x, dose, train, test, weights):
    train_rows, test_rows = np.flatnonzero(train), np.flatnonzero(test)
    target = np.column_stack([d[Y].to_numpy(float),dose])
    prediction = np.full((len(d),target.shape[1]), np.nan)
    folds = GroupKFold(n_splits=3)
    for fit, hold in folds.split(x[train], groups=d.loc[train,FAMILY]):
        a, b = train_rows[fit], train_rows[hold]
        scale = weights[a]/weights[a].mean()
        for j, y in enumerate(target.T):
            prediction[b,j] = learner().fit(x[a],y[a],sample_weight=scale).predict(x[b])
    for j in range(dose.shape[1]):
        model = learner().fit(x[train],dose[train,j],sample_weight=weights[train]/weights[train].mean())
        prediction[test_rows,j+1] = model.predict(x[test_rows])
    train_r = within((target-prediction)[train],d.loc[train,PID])
    dose_test = dose[test]-prediction[test,1:]
    if not np.isfinite(train_r).all() or not np.isfinite(dose_test).all():
        raise ValueError("Outcome and dose nuisance predictions must be complete")
    return train_r[:,0], train_r[:,1:], dose_test


def moments(dose, residual, row, weight, n):
    return (np.bincount(row,weights=weight*dose**2,minlength=n),
            np.bincount(row,weights=weight*dose*residual,minlength=n))


def host_slope(info, moment, host, fits):
    weights = np.sqrt(info[fits]/info[fits].sum())
    z = host[fits]*weights[:,None]
    target = moment[fits]/info[fits]
    coef = np.linalg.solve(z.T@z+.03*np.eye(z.shape[1]),z.T@(target*weights))
    estimated = host@coef
    offset = np.average(estimated[fits],weights=info[fits])
    return estimated, estimated-offset


def compact_features(pcs, matrices, train):
    shannon = np.column_stack([-xlogy(x,x).sum(axis=1) for x in matrices.values()])
    mean, scale = shannon[train].mean(axis=0), shannon[train].std(axis=0)
    scaled = (shannon-mean)/np.maximum(scale,1e-8)
    return np.column_stack([pcs,scaled])/np.sqrt(pcs.shape[1]+scaled.shape[1])


def ridge_slope(shape, protect, info, moment, fits, alpha):
    slope = np.divide(moment,info,out=np.zeros_like(moment),where=info>0)
    return main_effect.ridge(shape,protect,slope,fits,info,(alpha,))[:,0]


def tree_slope(shape, host, info, moment, fits):
    # Each training row is a different person; its score has a measured dose-information weight.
    target = moment[fits]/info[fits]
    model = ExtraTreesRegressor(n_estimators=160,max_depth=4,min_samples_leaf=60,
                               max_features=.7,random_state=6171,n_jobs=2)
    model.fit(shape[fits],target,sample_weight=info[fits])
    s = model.predict(shape)
    w = np.sqrt(info[fits]/info[fits].sum())
    beta = np.linalg.lstsq(host[fits]*w[:,None],s[fits]*w,rcond=None)[0]
    return s-host@beta


def varying(d, train, test, people, matrices, taxa, project):
    row = pd.Index(people[PID]).get_indexer(d[PID])
    if (row < 0).any():
        raise ValueError("Participant mapping failed")
    selector = np.flatnonzero(~d[PID].duplicated())
    p_train = people[PID].isin(d.loc[train,PID]).to_numpy(bool)
    matrices = {site:matrices[site] for site in main_effect.SITES}
    linear,kernel,pcs,supported,_ = main_effect.substrate(project,people,p_train,matrices,taxa)
    designs, static, _, _, _, state, _, diet, info = prior.context_features(d,train)
    host = static[selector]
    np.testing.assert_allclose(host[row],static,atol=1e-10,rtol=0)
    n = len(host)
    y, design, w = d[Y].to_numpy(float), designs["combined"], prior.ref.weight(d)
    fit_weight = np.sqrt(w[train]/w[train].sum())
    beta = np.linalg.lstsq(design[train]*fit_weight[:,None],y[train]*fit_weight,rcond=None)[0]
    context = design@beta
    count = np.bincount(row[train],minlength=n)
    res = np.bincount(row[train],weights=(w*(y-context))[train],minlength=n)
    both_train = p_train & supported
    old = prior.original.correction(res,pcs,host,both_train,np.ones(n)/np.sqrt(both_train.sum()))
    old[~supported] = 0.
    base = context+old[row]
    # Match all microbial branches to the same nonlinear clinical adjustment.
    age, _, bmi, a1c = host[:,1:5].T
    response_host = np.column_stack([host,age**2,bmi**2,a1c**2,age*bmi,age*a1c,bmi*a1c])
    dose = exposure(d,train)
    x = nuisance_matrix(d,static,state,diet,info,designs)
    centered_y, d_fit, d_test = orthogonal(d,x,dose,train,test,w)
    compact = compact_features(pcs,matrices,p_train)
    expanded = np.column_stack([linear,kernel,compact])/np.sqrt(3)
    i, cross = moments(d_fit[:,0],centered_y,row[train],w[train],n)
    fits = p_train & (i > 1e-8)
    joint = fits & supported
    actual_host, hetero_host = host_slope(i,cross,response_host,fits)
    remain = cross-i*actual_host
    compact_slope = ridge_slope(compact,response_host,i,remain,joint,.04)
    species_slope = ridge_slope(linear,response_host,i,remain,joint,.05)
    kernel_slope = ridge_slope(expanded,response_host,i,remain,joint,.05)
    extra_slope = tree_slope(compact,response_host,i,remain,joint)
    # Concentrate the second direction on departures at higher density after accounting for the first slope.
    residual2 = centered_y-d_fit[:,0]*(actual_host+compact_slope)[row[train]]
    i2,cross2 = moments(d_fit[:,1],residual2,row[train],w[train],n)
    fit2 = joint & (i2 > 1e-8)
    hinge_slope = ridge_slope(compact,response_host,i2,cross2,fit2,.10)
    # A second training objective aligns directly with the already frozen prognostic loss.
    direct_y = within((y-base)[train,None],d.loc[train,PID])[:,0]
    _, direct_cross = moments(d_fit[:,0],direct_y,row[train],w[train],n)
    direct_host,_ = host_slope(i,direct_cross,response_host,fits)
    direct_slope = ridge_slope(compact,response_host,i,direct_cross-i*direct_host,joint,.06)
    for slope in (compact_slope,species_slope,kernel_slope,extra_slope,hinge_slope,direct_slope):
        slope[~supported] = 0.
    obs = row[test]
    z = d_test[:,0]
    host_change = .5*z*hetero_host[obs]
    raw = (z*compact_slope[obs],z*species_slope[obs],z*kernel_slope[obs],z*extra_slope[obs],
           z*compact_slope[obs]+d_test[:,1]*hinge_slope[obs],z*direct_slope[obs])
    raw = raw+(np.mean(np.column_stack([raw[0],raw[2],raw[3],raw[5]]),axis=1),)
    corrections = dict(zip(METHODS,raw))
    host_pred = base[test]+host_change
    coverage = dict(train_with_residual_dose_people=int(fits.sum()),
                    unsupported_evaluation_people=int(people.loc[np.unique(obs),PID][~supported[np.unique(obs)]].nunique()),
                    fiber_residual_ratio=float(np.average(d_fit[:,0]**2,weights=w[train])/
                                               np.average(within(dose[train,:1],d.loc[train,PID])[:,0]**2,weights=w[train])))
    return base[test],host_pred,corrections,coverage


def paired(d, y, predictions):
    w = prior.ref.weight(d)
    matrix = np.column_stack([y,predictions])
    result = []
    for values in (matrix, within(matrix,d[PID])):
        v,p = values[:,0],values[:,1:]
        total = w@(v-np.average(v,weights=w))**2
        result.append(100*(1-(w@(v[:,None]-p)**2)/total))
    return np.array(result)


def development(d, matrices, taxa, project):
    people = main_effect.get_people(d)
    windows = []
    for train,test,day in fold_windows(d):
        base,host,corrections,coverage = varying(d,train,test,people,matrices,taxa,project)
        held = d.loc[test]
        matrix = [base,host]+[host+s*corrections[method] for method in METHODS for s in SHRINKAGE]
        raw = paired(held,held[Y].to_numpy(float),np.column_stack(matrix))
        y = raw[:,2:].reshape(2,len(METHODS),len(SHRINKAGE))
        gains = np.stack((y-raw[:,0,None,None],y-raw[:,1,None,None]))
        windows.append(dict(first_day=day, people=int(held[PID].nunique()), families=int(held[FAMILY].nunique()),
                            meals=len(held), host_vs_main_pp=(raw[:,1]-raw[:,0]).tolist(),
                            changes_pp=gains.tolist(), coverage=coverage))
        print("FIBER_FORWARD_WINDOW",day,len(held),flush=True)
    result = np.array([row["changes_pp"] for row in windows])
    averaged = result.mean(axis=0)
    positive_windows = (result.min(axis=(1,2))>0.).sum(axis=0)
    summary, qualified = {}, []
    for i,method in enumerate(METHODS):
        minimum = averaged[:,:,i,:].min(axis=(0,1))
        passing = (minimum >= PRIMARY_MIN_PP) & (positive_windows[i,:] >= 2)
        j = int(np.argmax(np.where(passing,minimum,-np.inf) if passing.any() else minimum))
        summary[method] = dict(shrinkage=SHRINKAGE[j], min_mean_gain_pp=float(minimum[j]),
                               positive_windows=int(positive_windows[i,j]), passes=bool(passing[j]),
                               mean_gains_pp=averaged[:,:,i,j].tolist())
        if passing[j]:
            qualified.append(method)
    selected = max(qualified,key=lambda key:summary[key]["min_mean_gain_pp"]) if qualified else None
    return selected,summary,windows


def freeze(args):
    d,train,held,context_lock,receipt = prior.inputs(args)
    people = main_effect.get_people(d)
    matrices,taxa,registry,source_hashes = prior.verify_and_load(args.project,people,prior.digest)
    n_train = d.loc[train,PID].nunique()
    discovery = {site:matrix[:n_train] for site,matrix in matrices.items()}
    selected,screen,windows = development(d.loc[train].copy(),discovery,taxa,args.project)
    base,host,extra,coverage = varying(d,train,~train,people,matrices,taxa,args.project)
    prior_path = args.prior_micro/"predictions_TRE_ONLY.parquet"
    if prior.digest(prior_path) != main_effect.PRIOR_PREDICTION_SHA:
        raise ValueError("Prior best model changed")
    old = pd.read_parquet(prior_path,columns=prior.IDENTITY+[MAIN,prior.BASE,prior.JOINT])
    pd.testing.assert_frame_equal(held[prior.IDENTITY],old[prior.IDENTITY])
    np.testing.assert_allclose(old[MAIN],base,atol=1e-8,rtol=0)
    np.testing.assert_allclose(old[prior.BASE],context_lock["combined"],atol=1e-8,rtol=0)
    z = {name:host+screen[name]["shrinkage"]*extra[name] for name in METHODS}
    out = held[prior.IDENTITY].assign(**{MAIN:base,HOST:host,"old_linear_interaction":old[prior.JOINT],**z})
    if not np.isfinite(out[list(NAMES)+["old_linear_interaction"]].to_numpy(float)).all():
        raise ValueError("A frozen candidate failed coverage")
    path = args.work/"predictions_TRE_ONLY.parquet"
    out.to_parquet(path,index=False)
    _,dates = prior.timing(args.project,held,registry)
    prior.write_json(args.work/"prediction_lock.json",dict(
        code_sha256=prior.digest(Path(__file__)),prediction_sha256=prior.digest(path),
        main_code_sha256=MAIN_CODE_SHA,prior_prediction_sha256=main_effect.PRIOR_PREDICTION_SHA,
        features_sha256=receipt["feature_sha256"],source_sha256=source_hashes,
        features_receipt_sha256=prior.digest(args.features/"features_receipt.json"),
        held_outcomes_read=False, fit_people=int(n_train), fit_families=int(d.loc[train,FAMILY].nunique()),
        fit_meals=int(train.sum()), choice=selected, screen=screen, windows=windows, dates=dates,
        final_training_coverage=coverage, family_bootstraps=DRAWS,
        criterion="Positive simultaneous bounds against host-only and frozen main in meal and within-person scores",
    ))
    print("FIBER_PREDICTIONS_FROZEN",selected,len(out),flush=True)


def score_metrics(d,y,p,draws=DRAWS):
    w = prior.ref.weight(d)
    names = list(NAMES)+["old_linear_interaction"]
    contrasts = [(HOST,MAIN),("old_linear_interaction",MAIN)]+[
        (method,anchor) for method in METHODS for anchor in (MAIN,HOST)]
    left = [names.index(b) for _,b in contrasts]
    right = [names.index(a) for a,_ in contrasts]
    _, fam = np.unique(d[FAMILY],return_inverse=True)
    n = int(fam.max())+1
    sampled = np.random.default_rng(2026120691).multinomial(n,np.full(n,1/n),size=draws)

    def family(matrix):
        return np.column_stack([np.bincount(fam,weights=w*v) for v in matrix.T])

    points,sampled_gains,levels = [],[],[]
    z = np.column_stack([y,p])
    for data in (z,within(z,d[PID])):
        y0 = data[:,0]-np.average(data[:,0],weights=w)
        error = (data[:,[0]]-data[:,1:])**2
        gains = error[:,left]-error[:,right]
        moment = sampled@family(np.column_stack([np.ones(len(y0)),y0,y0**2]))
        denom = moment[:,2]-moment[:,1]**2/moment[:,0]
        total = w@y0**2
        levels.append(1-(w@error)/total)
        points.append(100*(w@gains)/total)
        sampled_gains.append(100*(sampled@family(gains))/denom[:,None])
    point = np.concatenate(points)
    draws = np.column_stack(sampled_gains)
    scale = draws.std(axis=0)
    limit = np.quantile(np.max(abs(draws-point)/np.maximum(scale,1e-12),axis=1),.95)
    intervals = np.column_stack([point,point-limit*scale,point+limit*scale])
    return {scope:dict(r2=dict(zip(names,level.tolist())),contrasts={
        a+"_vs_"+b:ci.tolist() for (a,b),ci in zip(contrasts,vals)})
            for scope,level,vals in zip(("overall","within"),levels,np.split(intervals,2))}


def score(args):
    lock = json.loads((args.work/"prediction_lock.json").read_bytes())
    prediction = args.work/"predictions_TRE_ONLY.parquet"
    feature = args.features/"reserved_features_TRE_ONLY.parquet"
    receipt = args.features/"features_receipt.json"
    dependencies = dict(code_sha256=Path(__file__),main_code_sha256=MAIN_DIR/"compare_main.py",
                        prediction_sha256=prediction,features_sha256=feature,features_receipt_sha256=receipt)
    if any(prior.digest(path) != lock[key] for key,path in dependencies.items()):
        raise ValueError("Code or a frozen input changed before replay")
    source = json.loads(receipt.read_bytes())
    if (source["meal_code_sha256"] != prior.digest(prior.REFERENCE/"hppmeal/cgm.py")
            or source["meal_config_sha256"] != prior.digest(prior.REFERENCE/"config/default.json")):
        raise ValueError("Registered outcome definition changed")
    held,p = pd.read_parquet(feature),pd.read_parquet(prediction)
    pd.testing.assert_frame_equal(held[prior.IDENTITY],p[prior.IDENTITY])
    cfg,cgm = prior.read_config()
    refs = dict(tuple(prior.index_for(args.dataset,held[PID].unique()).groupby(PID)))
    jobs = ((pid,refs[pid],group) for pid,group in held.groupby(PID))
    y = np.full(len(held),np.nan)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j,result in enumerate(pool.map(partial(prior.labels,dataset=args.dataset,config=cfg,cgm=cgm),jobs),1):
            y[result.index] = result.to_numpy(float)
            if j%400 == 0:
                print("FIBER_REPLAY",j,flush=True)
    if not np.isfinite(y).all():
        raise ValueError("An archived meal outcome could not be reconstructed")
    scores = score_metrics(held,y,p[list(NAMES)+["old_linear_interaction"]].to_numpy(float))
    selected = lock["choice"]
    passed = selected is not None and all(
        scores[scope]["contrasts"][selected+"_vs_"+ref][1]>0
        for scope in ("overall","within") for ref in (MAIN,HOST))
    prior.write_json(args.output,dict(lock=lock,scores=scores,selected_model_validated=bool(passed),
        retained=selected if passed else MAIN,people=int(held[PID].nunique()),
        families=int(held[FAMILY].nunique()),meals=len(held),point_interval_order=["point","lower","upper"]))
    print("FIBER_SCORE_COMPLETE",len(held),bool(passed),flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","score"))
    for key in ("features","work","project","dataset","cache","validated","discovery-context","prior-micro","output"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--workers",type=int,default=16)
    args = parser.parse_args()
    required = ("features","work")+(("project","cache","validated","discovery_context","prior_micro")
                                    if args.stage=="freeze" else ("dataset","output"))
    if any(getattr(args,k) is None for k in required):
        parser.error("The selected stage is missing a required path")
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Participant-level predictions must remain in the private TRE")
    main_effect.assert_sources()
    if prior.digest(MAIN_DIR/"compare_main.py") != MAIN_CODE_SHA:
        raise ValueError("Microbiome main-effect baseline helper changed")
    if args.stage=="freeze":
        args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
        freeze(args)
    else:
        if args.output.exists():
            parser.error("Choose a new scoring output file")
        score(args)


if __name__=="__main__":
    run()
