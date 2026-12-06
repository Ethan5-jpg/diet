"""Borrow fiber-by-microbiome estimates from nonoverlapping training diary windows."""
import argparse
import json
from pathlib import Path

import locked_interactions as phase1
import numpy as np

SPLITS = ("archive", 2026120601, 2026120602, 2026120603, 2026120604)
NAMES = ("method_a", "previous_blend", "gut_projected", "a_60pct", "date_panel",
         "date_borrow_25pct", "date_replace_panel", "reliability_blend", "date_reliability")
PROJECTED = NAMES[2:]


def early_late(daily, input_rows):
    pairs = daily[["input_row", "date", "E1", "glucose_mean_mg_dL"]].dropna()
    if pairs.duplicated(["input_row", "date"]).any():
        raise ValueError("Duplicated dates within an input row")
    pairs = pairs.sort_values(["input_row", "date"])
    group = pairs.groupby("input_row")
    count = group["date"].transform("size")
    supported = count >= 4
    late = group.cumcount() >= (count // 2)
    two = []
    for side in (~late, late):
        means = pairs.loc[supported & side].groupby("input_row")[["E1", "glucose_mean_mg_dL"]].mean()
        two.append(means.reindex(input_rows).to_numpy(float))
    return np.column_stack(two)


def orthogonal(d_train, d_test, z_train, z_test, train):
    coef = np.linalg.lstsq(d_train[train], z_train[train], rcond=None)[0]
    a = z_train - d_train @ coef
    b = z_test - d_test @ coef
    if not np.allclose(d_train[train].T @ a[train] / train.sum(), 0., atol=5e-10):
        raise ValueError("A correction altered the protected diet directions")
    return a, b


def direction_coef(exposure, response, bio, ok):
    dose = exposure / exposure[ok].std()
    basis = dose[:,None]
    interact = basis * bio
    projected, _ = orthogonal(basis, basis, interact, interact, ok)
    matrix = projected[ok]
    residual = response[ok] - basis[ok,0] * np.linalg.lstsq(basis[ok], response[ok], rcond=None)[0][0]
    return np.linalg.solve(matrix.T @ matrix/len(matrix)+.25*np.eye(matrix.shape[1]), matrix.T @ residual/len(matrix))


def evaluate_partition(data, dates, seed):
    person, raw, taxa, core, unit, estimators, ecology, _, daily, count = data
    basis, fit, clr, pca, phenotype = estimators
    folds = phase1.previous.family_partition(person, seed)
    ids, family = person.participant_id.to_numpy(), person.split_unit_id.to_numpy()
    value = person.E1.to_numpy(float)
    avail = np.isfinite(value) & person.age_calendar_years.notna().to_numpy() & person.sex_code.isin([0,1]).to_numpy()
    cache = {}
    y_oof, main_oof = np.full(len(person),np.nan), np.full(len(person),np.nan)
    corrections = np.full((len(person),len(NAMES)),np.nan)
    projection_errors, timing_counts, direction_agreement = [], [], []

    def encoding(blocks):
        if blocks not in cache:
            cache[blocks] = core.microbiome(raw, taxa, ids, np.isin(folds,blocks), clr,pca)
        return cache[blocks]

    for outer in range(5):
        blocks = tuple(i for i in range(5) if i != outer)
        enc = folds != outer
        micro = encoding(blocks)
        y = core.target(person,"D_Glu",enc,phenotype)
        eligible = avail & np.isfinite(y) & ~micro["missing"].any(axis=1)
        train, test = enc & eligible, ~enc & eligible
        if np.intersect1d(family[train],family[test]).size:
            raise ValueError("Overlap between training and evaluation families")
        host = core.host_matrix(person,train,"D_Glu")
        diet,_ = core.diet_basis(value,enc,unit,host[:,1],host[:,2],basis,False)
        response = np.column_stack([y,diet])

        def nuisance(resp, mask, features, inside):
            adjust = [core.host_matrix(person,mask,"D_Glu"),features["pc"][:,:5],features["pc"][:,10:15]]
            if inside:
                adjust.append(features["missing"])
            return fit(np.column_stack(adjust),features["z"],resp,mask)["prediction"]

        def cross_residual(resp, mask):
            predictions = np.zeros_like(resp)
            for k in blocks:
                within = mask & (folds == k)
                features = encoding(tuple(i for i in blocks if i != k))
                predictions[within] = nuisance(resp,mask & (folds != k),features,True)[within]
            return resp - predictions

        cf = cross_residual(response,train)
        full = nuisance(response,train,micro,False)
        d, dt = cf[:,1:], diet-full[:,1:]
        theta = np.linalg.lstsq(d[train],cf[train,0],rcond=None)[0]
        main = full[:,0] + dt @ theta
        y_oof[test], main_oof[test] = y[test], main[test]

        pc = micro["pc"][:,core.SITES["G"]]
        pc = pc-pc[train].mean(axis=0)
        z, zt = phase1.products(d,pc), phase1.products(dt,pc)
        model = fit(d,z,cf[:,0],train)
        amount = model["coef"]
        g_train = d @ (model["base_coef"]-theta) + z @ amount
        g_test = dt @ (model["base_coef"]-theta) + zt @ amount
        g_lock_tr, g_lock = orthogonal(d,dt,z@amount,zt@amount,train)
        projection_errors.append(float(np.max(np.abs(g_lock[test]-g_test[test]))))

        bio = phase1.standardized(ecology,train)
        main1, main2 = phase1.products(d,bio,True), phase1.products(dt,bio,True)
        panel = fit(d,main1,cf[:,0],train)
        old_p_tr = d @ (panel["base_coef"]-theta) + main1 @ panel["coef"]
        old_p = dt @ (panel["base_coef"]-theta) + main2 @ panel["coef"]
        blend = .25*(g_test+old_p)
        blend_tr, blend_lock = orthogonal(d,dt,.25*(g_train+old_p_tr),blend,train)

        # Estimate each auxiliary response exclusively in eligible training families.
        timing = train & np.isfinite(dates).all(axis=1)
        timing_counts.append(int(timing.sum()))
        if timing.sum() <= 100:
            raise ValueError("Insufficient repeated diary support in training households")
        side = np.zeros_like(dates)
        side[timing] = np.clip(dates[timing], *np.quantile(dates[timing],[.01,.99],axis=0))
        split_resid = cross_residual(side,timing)
        forward = direction_coef(split_resid[:,0],split_resid[:,3],bio,timing)
        backward = direction_coef(split_resid[:,2],split_resid[:,1],bio,timing)
        direction_agreement.append(bool(forward@backward > 0))
        original_scale = d[train,0].std()
        da, db = orthogonal(d,dt,phase1.products(d,bio)/original_scale,
                           phase1.products(dt,bio)/original_scale,train)
        date_tr, date_test = da @ ((forward+backward)/2), db @ ((forward+backward)/2)

        # Weight the correction by diary repeatability, keeping the training-average dose slope protected.
        variance = (daily[:,0]**2) / count
        signal = max(np.var(value[train]) - np.mean(variance[train]), .1)
        reliability = signal / (signal + variance)
        factor = np.clip(reliability / np.mean(reliability[train]), .5, 1.5)
        _, reliable = orthogonal(d,dt,factor*blend_tr,factor*blend_lock,train)
        _, date_reliable = orthogonal(d,dt,factor*(.75*blend_tr+.125*date_tr),
                                      factor*(.75*blend_lock+.125*date_test),train)
        values = [g_test, blend, g_lock, .60*g_lock, .50*date_test,
                  .75*blend_lock+.125*date_test, .25*(g_lock+date_test), reliable, date_reliable]
        corrections[test] = np.column_stack([v[test] for v in values])
        print("DATE_FOLD",seed,outer,int(timing.sum()),flush=True)

    valid = np.isfinite(y_oof)
    if not np.isfinite(corrections[valid]).all():
        raise ValueError("Missing prediction in the Method A cohort")
    error = y_oof[valid] - main_oof[valid]
    tss = np.sum((y_oof[valid]-np.mean(y_oof[valid]))**2)
    gains = error[:,None]**2 - (error[:,None]-corrections[valid])**2
    groups, inv = np.unique(family[valid],return_inverse=True)
    household = 100*np.stack([np.bincount(inv,weights=x) for x in gains.T])/tss
    pos = np.stack([gains[folds[valid]==i].sum(axis=0) for i in range(5)])
    result = dict(split=seed, people=int(valid.sum()), families=len(groups), main_r2=float(1-error@error/tss),
                  delta_pp=dict(zip(NAMES,household.sum(axis=1).tolist())),
                  positive_folds=dict(zip(NAMES,(pos>0).sum(axis=0).tolist())),
                  max_equivalence_error=max(projection_errors), timing_n=timing_counts,
                  temporal_direction_agreement=sum(direction_agreement))
    return result, groups, household


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",required=True,type=Path)
    parser.add_argument("--phase-one",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output.resolve()
    if output.is_relative_to(project):
        parser.error("Output must be outside the source project")
    archive = project/"collaborator_handoff_20261102_v1/experiments/methodA_final_diet_20261204/v2"
    first = json.loads(args.phase_one.read_text())
    data = phase1.archived_inputs(project,archive)
    from model_inputs import inputs
    person, daily = inputs(project,archive)
    np.testing.assert_array_equal(person.input_row.to_numpy(),data[0].input_row.to_numpy())
    windows = early_late(daily,person.input_row.to_numpy())
    results, gains, families = [],[],None
    for seed in SPLITS:
        r, ids, score = evaluate_partition(data,windows,seed)
        if not (r["people"]==first["results"][0]["people"] and r["families"]==first["results"][0]["families"]):
            raise ValueError("Different Method A cohort")
        if families is not None:
            np.testing.assert_array_equal(ids,families)
        families = ids
        if seed in first["splits"]:
            old = first["results"][first["splits"].index(seed)]
            np.testing.assert_allclose(r["main_r2"],old["main_r2"],rtol=0,atol=1e-7)
            for name in NAMES[:2]:
                np.testing.assert_allclose(r["delta_pp"][name],old["delta_pp"][name],rtol=0,atol=1e-6)
        results.append(r)
        gains.append(score)
        print("DATE_PARTITION",json.dumps(r,separators=(",",":")),flush=True)
    combined = np.mean(gains,axis=0)
    n = len(families)
    draws = np.random.default_rng(2026120604).multinomial(n,np.ones(n)/n,size=3000)
    ci = phase1.previous.simultaneous_ci(combined,draws)
    vs_a = phase1.previous.simultaneous_ci(combined-combined[[0]],draws)
    summary = {}
    for j, name in enumerate(NAMES):
        deltas = [r["delta_pp"][name] for r in results]
        positive = [r["positive_folds"][name] for r in results]
        summary[name] = dict(mean_pp=float(combined[j].sum()), by_split=deltas, positive_folds=positive,
                             simultaneous_ci=ci[j].tolist(), ci_vs_method_a=vs_a[j].tolist(),
                             stable_points=bool(min(deltas)>=.10 and min(positive)>=3))
        print("DATE_RESULT",name,round(summary[name]["mean_pp"],4),np.round(deltas,4).tolist(),
              positive,np.round(ci[j],4).tolist(),flush=True)
    output.write_text(json.dumps(dict(splits=list(SPLITS),results=results,summary=summary,
                                      main_effect_locked=list(PROJECTED),confirmation_outcomes_used=False),
                                 indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("HPP_TEMPORAL_BORROW_COMPLETE",flush=True)


if __name__=="__main__":
    main()
