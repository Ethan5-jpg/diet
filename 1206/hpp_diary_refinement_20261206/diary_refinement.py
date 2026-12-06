"""Retest diary reliability and complementary interactions on fixed Method A predictions."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hpp_locked_interactions_20261206"))
import temporal_borrow as archived
from temporal_borrow import phase1 as locked
import numpy as np

SPLITS = archived.SPLITS + (2026120605, 2026120606)
REFERENCES = ("method_a", "old_blend", "diary_v1")
COMPLEMENTS = ("date", "composition", "diary_bmi", "gut_pc")
NAMES = REFERENCES + ("pooled_variance", "pooled_strong", "half_disagreement") + tuple(
    "v1_add_" + name for name in COMPLEMENTS
) + ("v1_add_consensus", "pooled_add_consensus")
COVERAGE = ("5_or_fewer", "6_or_more")
GATED = ("date_if_covered", "pool_if_covered", "date_and_pool_if_covered")
GATE_SPLITS = ("archive", 2026120607, 2026120608, 2026120609)


def diary_gap(days, rows):
    e = days[["input_row", "date", "E1"]].dropna().sort_values(["input_row","date"])
    g = e.groupby("input_row")
    n = g.E1.transform("size")
    later = g.cumcount() >= n//2
    a = e.loc[(n>=4) & ~later].groupby("input_row").E1.mean().reindex(rows)
    b = e.loc[(n>=4) & later].groupby("input_row").E1.mean().reindex(rows)
    return (a-b).to_numpy(float)


def factors(mean_dose, daily_std, n_days, gap, train):
    variance = daily_std**2
    dof = n_days - 1
    vbar = np.average(variance[train], weights=dof[train])
    pooled_var = (dof * variance + 5*vbar)/(dof+5)
    raw, pooled = variance/n_days, pooled_var/n_days
    half = (n_days//2)*(n_days - n_days//2)/n_days**2 * gap**2
    cap = np.nanquantile(half[train], .95)
    gap_var = np.where(np.isfinite(half), np.minimum(half,cap), pooled)
    repeat = .65*pooled + .35*gap_var

    def relative(noise, exponent):
        signal = max(np.var(mean_dose[train])-np.mean(noise[train]),.1)
        confidence = (signal/(signal+noise))**exponent
        return np.clip(confidence/np.mean(confidence[train]), .5, 1.5)

    return [relative(raw,1), relative(pooled,1), relative(pooled,2), relative(repeat,1)]


def baseline_diagnostics(y, pred):
    centered_y = y - y.mean()
    error = y - pred
    bias = error.mean()
    tss = centered_y @ centered_y
    return dict(
        actual_mean=float(y.mean()),
        predicted_mean=float(pred.mean()),
        baseline_r2=float(1 - error @ error / tss),
        r2_after_test_mean_alignment=float(1 - np.sum((error-bias)**2)/tss),
        squared_error_share_due_to_mean_bias=float(len(y)*bias**2/(error @ error)),
        pearson=float(np.corrcoef(y,pred)[0,1]),
    )


def fit_partition(data, time_windows, gaps, seed, gates=False, *, plan=None, extra_gates=None,
                  borrow_by_period=False, main_only=False):
    extra_gates = {} if extra_gates is None else extra_gates
    if extra_gates and not gates:
        raise ValueError("Additional coverage rules require the coverage-gate comparison")
    names = NAMES + GATED + tuple(extra_gates) if gates else NAMES
    if borrow_by_period:
        names += ("gate_recent_half","gate_period_agreement")
    person, raw, taxa, core, unit, estimators, ecological, two, daily, count = data
    basis, fit, clr, pca, phenotype = estimators
    if plan is None:
        folds = locked.previous.family_partition(person,seed)
        allow_all = np.ones(len(person), dtype=bool)
        schedule = [(f,tuple(i for i in range(5) if i!=f),allow_all) for f in range(5)]
    else:
        folds, schedule = plan
    pid = person.participant_id.to_numpy()
    family = person.split_unit_id.to_numpy()
    dose = person.E1.to_numpy(float)
    supported = np.isfinite(dose) & person.age_calendar_years.notna().to_numpy() & person.sex_code.isin([0,1]).to_numpy()
    response_oof = np.full(len(person), np.nan)
    main_oof = np.full(len(person), np.nan)
    corrections = np.full((len(person),len(names)), np.nan)
    encoder_cache = {}
    eligible_before_microbiome, missing_microbiome = 0, 0
    wave_summary = []

    for outer, blocks, allowed in schedule:
        test_fold = folds == outer
        enc = allowed & np.isin(folds,blocks)

        def encoding(blocks):
            key = (None if plan is None else outer, blocks)
            if key not in encoder_cache:
                trained = allowed & np.isin(folds,blocks)
                encoder_cache[key] = core.microbiome(raw,taxa,pid,trained,clr,pca)
            return encoder_cache[key]

        micro = encoding(blocks)
        y = core.target(person,"D_Glu",enc,phenotype)
        phenotype_support = supported & np.isfinite(y)
        without_profiles = micro["missing"].any(axis=1)
        eligible_before_microbiome += int((test_fold & phenotype_support).sum())
        missing_microbiome += int((test_fold & phenotype_support & without_profiles).sum())
        eligible = phenotype_support & ~without_profiles
        train, test = eligible & enc, eligible & test_fold
        if np.intersect1d(family[train],family[test]).size or not np.all(count[train|test]>=3):
            raise ValueError("Unexpected training or diary membership")
        h = core.host_matrix(person,train,"D_Glu")
        diet,_ = core.diet_basis(dose,enc,unit,h[:,1],h[:,2],basis,False)
        response = np.column_stack([y,diet])

        def nuisance(resp, fit_mask, mb, inner=False):
            adj = [core.host_matrix(person,fit_mask,"D_Glu"),mb["pc"][:,:5],mb["pc"][:,10:15]]
            if inner:
                adj.append(mb["missing"])
            return fit(np.column_stack(adj),mb["z"],resp,fit_mask)["prediction"]

        def cross_residual(resp, fit_mask):
            prediction = np.zeros_like(resp)
            for k in blocks:
                held = fit_mask & (folds==k)
                mb = encoding(tuple(j for j in blocks if j!=k))
                prediction[held] = nuisance(resp,fit_mask & ~held,mb,True)[held]
            return resp-prediction

        residual = cross_residual(response,train)
        full = nuisance(response,train,micro)
        d, dt = residual[:,1:],diet-full[:,1:]
        theta = np.linalg.lstsq(d[train],residual[train,0],rcond=None)[0]
        baseline = full[:,0]+dt@theta
        y_res = residual[:,0]-d@theta
        response_oof[test], main_oof[test] = y[test],baseline[test]
        wave_summary.append(dict(block=outer,train_n=int(train.sum()),test_n=int(test.sum()),
                                 train_families=len(np.unique(family[train])),
                                 test_families=len(np.unique(family[test]))))
        if main_only:
            print("BASELINE_FOLD",seed,outer,int(test.sum()),flush=True)
            continue

        def archived_correction(z, zt):
            model = fit(d,z,residual[:,0],train)
            shift = model["base_coef"]-theta
            return d@shift + z@model["coef"], dt@shift + zt@model["coef"]

        pc = micro["pc"][:,core.SITES["G"]]
        pc = pc-pc[train].mean(axis=0)
        ml_train, ml_test = archived_correction(locked.products(d,pc),locked.products(dt,pc))
        bio = locked.standardized(ecological,train)
        panel_train, panel_test = archived_correction(locked.products(d,bio,True),locked.products(dt,bio,True))
        blend_train, blend_test = archived.orthogonal(d,dt,.25*(ml_train+panel_train),.25*(ml_test+panel_test),train)
        old, *variants = factors(dose,daily[:,0],count,gaps,train)
        inc_tr, incumbent = archived.orthogonal(d,dt,old*blend_train,old*blend_test,train)
        calibrated = [archived.orthogonal(d,dt,f*blend_train,f*blend_test,train)[1] for f in variants]

        # Protect the original dose coefficients, host-by-dose directions, and the incumbent correction.
        bmi = locked.standardized(person.bmi.to_numpy(float),train,clip=True)
        protect = np.column_stack([d,d*bmi[:,None],inc_tr])
        protect_test = np.column_stack([dt,dt*bmi[:,None],incumbent])
        residual_to_beat = y_res-inc_tr

        def complement(moderators, quadratic=False):
            z = locked.products(d,moderators,quadratic)
            zt = locked.products(dt[test],moderators[test],quadratic)
            result = locked.locked_ridge(z,zt,residual_to_beat,protect,protect_test[test],train,.55,
                                        np.ones(z.shape[1]))
            return result

        timing = train & np.isfinite(time_windows).all(axis=1)
        if timing.sum()<100:
            raise ValueError("Insufficient training diaries with paired date halves")
        split = np.zeros_like(time_windows)
        split[timing] = np.clip(time_windows[timing],*np.quantile(time_windows[timing],[.01,.99],axis=0))
        split_resid = cross_residual(split,timing)
        forward = archived.direction_coef(split_resid[:,0],split_resid[:,3],bio,timing)
        backward = archived.direction_coef(split_resid[:,2],split_resid[:,1],bio,timing)
        u, v = bio@forward, bio@backward
        agreement = 1.-np.abs(u-v)/(np.abs(u)+np.abs(v)+1e-10)
        signal = agreement*(u+v)/2
        sd = d[train,0].std()
        date_tr = d[:,0]*signal/sd
        date_va = dt[:,0]*signal/sd
        temporal_signals = ()
        if borrow_by_period:
            recent = timing & (folds == blocks[-1])
            earlier = timing & ~recent

            def date_score(which):
                a = archived.direction_coef(split_resid[:,0],split_resid[:,3],bio,which)
                b = archived.direction_coef(split_resid[:,2],split_resid[:,1],bio,which)
                return bio@((a+b)/2)

            earlier_score,recent_score = date_score(earlier),date_score(recent)
            concordance = 1.-np.abs(earlier_score-recent_score)/(np.abs(earlier_score)+np.abs(recent_score)+1e-10)
            temporal_signals = (.5*(signal+recent_score),signal*concordance)
        _, date_extra = archived.orthogonal(protect,protect_test,date_tr,date_va,train)

        pc_norm = locked.standardized(pc[:,:3],train)
        composition = locked.standardized(two,train)
        composition = composition - bio[:,0]*(bio[train,0]@composition[train])/(bio[train,0]@bio[train,0])
        threshold = locked.standardized(np.maximum(dose-12.5,0.),train)
        # Subtract the dependence of apparent diary variability on mean dose and diary size.
        diary_basis = np.column_stack([np.ones(len(dose)),dose,np.maximum(dose-12.5,0.),np.log1p(count)])
        spread = daily[:,0] - diary_basis@np.linalg.lstsq(diary_basis[train],daily[train,0],rcond=None)[0]
        spread = locked.standardized(spread,train,clip=True)
        extra = np.column_stack([
            date_extra[test],
            complement(np.column_stack([composition, bio[:,1]*threshold]),True),
            complement(np.column_stack([bio[:,0]*spread,bio[:,1]*bmi])),
            complement(pc_norm),
        ])
        consensus = .25*np.mean(extra,axis=1)
        gate_predictions = []
        active_counts = {}
        if gates:
            pool_train = (variants[0]-old)*blend_train
            pool_test = (variants[0]-old)*blend_test

            def covered_additions(high):
                high_train = train & high
                if not high_train.any():
                    raise ValueError("Coverage rule has no training support")
                _, date_high = archived.orthogonal(protect,protect_test,date_tr,date_va,high_train)
                _, pool_high = archived.orthogonal(d,dt,pool_train,pool_test,high_train)
                return np.where(high[test],.25*date_high[test],0.), np.where(high[test],pool_high[test],0.)

            active_counts["gate6"] = int(np.sum((count>=6) & test))
            date_add,pool_add = covered_additions(count>=6)
            gate_predictions = [incumbent[test]+delta for delta in (date_add,pool_add,date_add+pool_add)]
            for name, high in extra_gates.items():
                a,b = covered_additions(high)
                gate_predictions.append(incumbent[test]+a+b)
                active_counts[name] = int(np.sum(high & test))
            if temporal_signals:
                high = count>=6
                for revised in temporal_signals:
                    _, correction = archived.orthogonal(protect,protect_test,d[:,0]*revised/sd,
                                                        dt[:,0]*revised/sd,train & high)
                    gate_predictions.append(incumbent[test]+pool_add+np.where(high[test],.25*correction[test],0.))
        corrections[test] = np.column_stack([
            ml_test[test], blend_test[test], incumbent[test],
            *[x[test] for x in calibrated], incumbent[test,None]+.25*extra,
            incumbent[test]+consensus, calibrated[0][test]+consensus, *gate_predictions,
        ])
        wave_summary[-1]["active"] = active_counts
        print("REFINE_FOLD",seed,outer,int(test.sum()),int(timing.sum()),flush=True)

    ok = np.isfinite(response_oof)
    if main_only:
        for wave in wave_summary:
            held_out = ok & (folds == wave["block"])
            wave.update(baseline_diagnostics(response_oof[held_out],main_oof[held_out]))
        return dict(people=int(ok.sum()),families=len(np.unique(family[ok])),waves=wave_summary,
                    **baseline_diagnostics(response_oof[ok],main_oof[ok])),None,None
    y, error = response_oof[ok], response_oof[ok]-main_oof[ok]
    pred_error = error[:,None]-corrections[ok]
    if not np.isfinite(pred_error).all():
        raise ValueError("A variant did not predict the fixed cohort")
    tss = ((y-y.mean())**2).sum()
    gains = error[:,None]**2 - pred_error**2
    groups, inverse = np.unique(family[ok],return_inverse=True)
    household = np.stack([np.bincount(inverse,weights=v) for v in gains.T])*100/tss
    positive = np.stack([gains[folds[ok]==w["block"]].sum(axis=0) for w in wave_summary])
    for w in wave_summary:
        near = folds[ok] == w["block"]
        wave_tss = ((y[near]-y[near].mean())**2).sum()
        w["main_r2"] = float(1 - np.sum(error[near]**2)/wave_tss)
        w["delta_pp"] = dict(zip(names,(100*gains[near].sum(axis=0)/wave_tss).tolist()))
    stratum = {}
    for k, mask in zip(COVERAGE,(count[ok]<=5,count[ok]>5)):
        ty = y[mask]
        delta = pred_error[mask,2,None]**2 - pred_error[mask]**2
        stratum[k] = dict(n=int(mask.sum()),vs_v1_pp=dict(zip(
            names,(100*delta.sum(axis=0)/np.sum((ty-ty.mean())**2)).tolist())))
    output = dict(split=seed,people=len(y),families=len(groups),main_r2=float(1-error@error/tss),
                  delta_pp=dict(zip(names,household.sum(axis=1).tolist())),
                  positive_folds=dict(zip(names,(positive>0).sum(axis=0).tolist())),
                  coverage=stratum, eligible_before_microbiome=eligible_before_microbiome,
                  missing_microbiome=missing_microbiome, waves=wave_summary,
                  marginal_pearson={"fiber":float(np.corrcoef(dose[ok],y)[0,1]),
                                    "shannon":float(np.corrcoef(ecological[ok,1],y)[0,1]),
                                    "three_species_score":float(np.corrcoef(ecological[ok,0],y)[0,1])})
    return output,groups,household


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",required=True,type=Path)
    parser.add_argument("--reference",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--coverage-gate",action="store_true")
    args=parser.parse_args()
    splits = GATE_SPLITS if args.coverage_gate else SPLITS
    names = NAMES + GATED if args.coverage_gate else NAMES
    fresh = splits[1:] if args.coverage_gate else splits[-2:]
    project, output = args.project_root.resolve(),args.output.resolve()
    if output.is_relative_to(project):
        parser.error("Output must be outside the input project")
    run = project/"collaborator_handoff_20261102_v1/experiments/methodA_final_diet_20261204/v2"
    prior = json.loads(args.reference.read_bytes())
    data = locked.archived_inputs(project,run)
    from model_inputs import inputs
    person, days = inputs(project,run)
    rows = person.input_row.to_numpy()
    np.testing.assert_array_equal(rows,data[0].input_row.to_numpy())
    windows,gaps = archived.early_late(days,rows),diary_gap(days,rows)

    results, aggregated, partition_families = [],[],[]
    for seed in splits:
        split, groups, gains = fit_partition(data,windows,gaps,seed,args.coverage_gate)
        if not args.coverage_gate and (split["people"],split["families"]) != (3029,2782):
            raise ValueError("Historical scoring cohort changed")
        if seed in prior["splits"]:
            old = prior["results"][prior["splits"].index(seed)]
            if (split["people"],split["families"]) != (old["people"],old["families"]):
                raise ValueError("Published reference membership did not reproduce")
            np.testing.assert_allclose(old["main_r2"],split["main_r2"],rtol=0,atol=1e-7)
            for here, there in zip(REFERENCES,("method_a","previous_blend","reliability_blend")):
                np.testing.assert_allclose(split["delta_pp"][here],old["delta_pp"][there],rtol=0,atol=1e-6)
        results.append(split)
        aggregated.append(gains)
        partition_families.append(groups)
        print("REFINE_PARTITION",json.dumps(split,separators=(",",":")),flush=True)
    families = np.unique(np.concatenate(partition_families))
    n = len(families)
    # A family contributes zero paired loss in any partition where its profile is unsupported.
    household = np.zeros((len(names),n))
    for groups, gains in zip(partition_families,aggregated):
        household[:,np.searchsorted(families,groups)] += gains/len(aggregated)
    boot = np.random.default_rng(2026120606).multinomial(n,np.ones(n)/n,size=4000)
    ci_off = locked.previous.simultaneous_ci(household,boot)
    ci_v1 = locked.previous.simultaneous_ci(household-household[[2]],boot)
    table = {}
    for i,name in enumerate(names):
        d = [r["delta_pp"][name] for r in results]
        p = [r["positive_folds"][name] for r in results]
        gap = np.array(d)-[r["delta_pp"]["diary_v1"] for r in results]
        table[name] = dict(all_pp=float(np.mean(d)),fresh_pp=float(np.mean(d[-len(fresh):])),
                           delta_vs_v1=float(np.mean(gap)),by_split=d,positive_folds=p,
                           ci_off=ci_off[i].tolist(),ci_vs_v1=ci_v1[i].tolist(),
                           stable_points=bool(min(d)>=.10 and min(p)>=3),
                           coverage_vs_v1={k:float(np.mean([r["coverage"][k]["vs_v1_pp"][name]
                                                           for r in results])) for k in COVERAGE})
        print("REFINE_RESULT",name,json.dumps(table[name],separators=(",",":")),flush=True)
    output.write_text(json.dumps(dict(splits=list(splits),results=results,summary=table,
                                      new_family_partitions=list(fresh),
                                      confirmation_outcomes_used=False),indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("HPP_COVERAGE_GATED_COMPLETE" if args.coverage_gate else "HPP_DIARY_REFINEMENT_COMPLETE",flush=True)


if __name__=="__main__":
    main()
