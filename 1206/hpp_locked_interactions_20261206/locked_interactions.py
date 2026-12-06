"""Evaluate fiber-by-microbiome corrections with a frozen Method A mean-CGM baseline."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hpp_fiber_stability_20261205"))
import fiber_stability as previous

import numpy as np

SPLITS = ("archive", 2026120501, 2026120502, 2026120601, 2026120602)
REFERENCES = ("method_a", "previous_blend")
CANDIDATES = (
    "gut10", "gut3", "shannon", "panel", "panel_pc3", "panel_pc3_strong",
    "composition", "dose_shape", "daily_pattern", "bmi_context", "combined",
)
METHODS = REFERENCES + CANDIDATES + ("fixed_ensemble", "training_selected")


def standardized(x, train, clip=False):
    x = np.asarray(x, dtype=float).copy()
    if clip:
        if not np.isfinite(x[train]).any():
            raise ValueError("No valid training values for a moderator")
        median = np.nanmedian(x[train], axis=0)
        lo, hi = np.nanquantile(x[train], [.02, .98], axis=0)
        x = np.clip(np.where(np.isfinite(x), x, median), lo, hi)
    center = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    return (x-center) / np.where(scale > 1e-10, scale, 1.0)


def archived_inputs(project, archive):
    person, raw, taxa, core, unit, estimators = previous.load_inputs(project, archive)
    from model_inputs import inputs

    _, daily = inputs(project, archive)
    days = daily[["input_row", "E1"]].dropna().copy()
    days["excess"] = np.maximum(days.E1 - 12.5, 0.)
    stats = days.groupby("input_row").agg(n=("E1", "size"), spread=("E1", "std"), excess=("excess", "mean"))
    stats = stats.reindex(person.input_row.to_numpy())
    gap = stats.excess.to_numpy() - np.maximum(person.E1.to_numpy(float) - 12.5, 0.)
    daily_summary = np.column_stack([stats.spread.to_numpy(), gap])
    panel = previous.biological_scores(raw["gut"], taxa["gut"])
    features = [k.rsplit("|", 1)[-1].strip().lower().removeprefix("s__") for k in taxa["gut"]]
    species = (("bifidobacterium_adolescentis",), ("eubacterium_rectale", "agathobacter_rectalis"))
    selected = [[i for i, feat in enumerate(features) if feat in aliases] for aliases in species]
    if any(len(matches) != 1 for matches in selected):
        raise ValueError("Historical two-species composition mapping failed")
    pair = np.log1p(raw["gut"][:, [m[0] for m in selected]].sum(axis=1) / .0001)
    return person, raw, taxa, core, unit, estimators, panel, pair, daily_summary, stats.n.to_numpy()


def products(dose, moderators, quadratic=False):
    first = dose[:, [0]] * moderators
    return np.column_stack([first, dose[:, [1]] * moderators]) if quadratic else first


def locked_ridge(train_z, test_z, y_res, train_main, test_main, train, strength, penalty):
    # Apply the training projection to both stages. The frozen dose terms receive no refit.
    projection = np.linalg.lstsq(train_main[train], train_z[train], rcond=None)[0]
    a = train_z[train] - train_main[train] @ projection
    b = test_z - test_main @ projection
    if not np.allclose(train_main[train].T @ a / len(a), 0.0, atol=2e-10):
        raise ValueError("Interaction design changed the protected training dose directions")
    scale = a.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.)
    a, b = a / scale, b / scale
    coef = np.linalg.solve(a.T @ a / len(a) + np.diag(strength * penalty), a.T @ y_res[train] / len(a))
    return b @ coef


def protected_fold(data, folds):
    person, raw, taxa, core, unit, estimators, panel, pair, daily_summary, day_count = data
    basis, fit, clr, pca, phenotype = estimators
    ids, family = person.participant_id.to_numpy(), person.split_unit_id.to_numpy()
    value = person.E1.to_numpy(float)
    available = np.isfinite(value) & person.age_calendar_years.notna().to_numpy() & person.sex_code.isin([0, 1]).to_numpy()
    cache = {}

    def encode(blocks):
        if blocks not in cache:
            cache[blocks] = core.microbiome(raw, taxa, ids, np.isin(folds, blocks), clr, pca)
        return cache[blocks]

    def evaluate(blocks, outer, references):
        train_encoder = np.isin(folds, blocks)
        micro = encode(blocks)
        y = core.target(person, "D_Glu", train_encoder, phenotype)
        supported = available & np.isfinite(y) & ~micro["missing"].any(axis=1)
        train = train_encoder & supported
        test = (folds == outer) & supported
        if np.intersect1d(family[train], family[test]).size:
            raise ValueError("Training and held-out families overlap")
        host = core.host_matrix(person, train, "D_Glu")
        diet, _ = core.diet_basis(value, train_encoder, unit, host[:,1], host[:,2], basis, False)
        response = np.column_stack([y, diet])

        def nuisance(mask, features, inside):
            adjust = [core.host_matrix(person, mask, "D_Glu"), features["pc"][:, :5], features["pc"][:, 10:15]]
            if inside:
                adjust.append(features["missing"])
            return fit(np.column_stack(adjust), features["z"], response, mask)["prediction"]

        full = nuisance(train, micro, False)
        cross_fit = np.zeros_like(response)
        for block in blocks:
            other = tuple(k for k in blocks if k != block)
            predict = train & (folds == block)
            cross_fit[predict] = nuisance(train & (folds != block), encode(other), True)[predict]
        resid = response - cross_fit
        d_train, d_test = resid[:,1:], diet - full[:,1:]
        theta = np.linalg.lstsq(d_train[train], resid[train,0], rcond=None)[0]
        main = full[:,0] + d_test @ theta
        r = resid[:,0] - d_train @ theta

        pcs = micro["pc"][:, core.SITES["G"]]
        bio = standardized(panel, train)
        pc = standardized(pcs, train)
        bmi = standardized(person.bmi.to_numpy(float), train, clip=True)
        if not np.isfinite(panel[train | test]).all():
            raise ValueError("Historical ecological scores do not cover the archived cohort")
        guarded_train = np.column_stack([d_train, d_train * bmi[:,None]])
        guarded_test = np.column_stack([d_test[test], d_test[test] * bmi[test,None]])

        if not np.all(day_count[train | test] >= 3):
            raise ValueError("Archived E1 day support changed")
        # Strip mean-dose and diary-count differences from the two daily descriptors.
        diary_control = np.column_stack([np.ones(len(value)), value, np.maximum(value - 12.5, 0.), np.log1p(day_count)])
        daily_res = daily_summary - diary_control @ np.linalg.lstsq(diary_control[train], daily_summary[train], rcond=None)[0]
        daily_z = standardized(daily_res, train, clip=True)
        two = standardized(pair, train)
        two = standardized(two - bio[:,0] * (bio[train,0] @ two[train] / (bio[train,0] @ bio[train,0])), train)
        hinge = standardized(np.maximum(value - 12.5, 0.), train)

        def both(block, nonlinear=False):
            return products(d_train, block, nonlinear), products(d_test[test], block[test], nonlinear)

        def stack(*pieces):
            return tuple(np.column_stack(z) for z in zip(*pieces))

        def ridge(z, lam, penalty=1.):
            return locked_ridge(*z, r, guarded_train, guarded_test, train, lam,
                                np.broadcast_to(penalty, z[0].shape[1]))

        panel_terms = both(bio, True)
        shared = stack(panel_terms, both(pc[:,:3]))
        standard_penalty = np.array([1., 1., 2.5, 2.5, 2., 2., 2.])
        composition = both(two[:,None], True)
        threshold = both(bio * hinge[:,None])
        daily_terms = both(np.column_stack([bio * daily_z[:,[0]], bio * daily_z[:,[1]]]))
        context = both(bio * bmi[:,None])
        corrections = {
            "gut10": ridge(both(pc), .25),
            "gut3": ridge(both(pc[:,:3]), .25),
            "shannon": ridge(both(bio[:,[1]], True), .18, [1., 3.]),
            "panel": ridge(panel_terms, .18, [1., 1., 2.5, 2.5]),
            "panel_pc3": ridge(shared, .18, standard_penalty),
            "panel_pc3_strong": ridge(shared, .70, standard_penalty),
            "composition": ridge(stack(shared, composition), .18, np.r_[standard_penalty, 2., 5.]),
            "dose_shape": ridge(stack(shared, threshold), .18, np.r_[standard_penalty, 4., 4.]),
            "daily_pattern": ridge(stack(shared, daily_terms), .18, np.r_[standard_penalty, [5.]*4]),
            "bmi_context": ridge(stack(shared, context), .18, np.r_[standard_penalty, 5., 5.]),
            "combined": ridge(stack(shared, composition, threshold, daily_terms, context),
                              .18, np.r_[standard_penalty, 2., 5., [4.]*2, [5.]*6]),
        }
        corrections["fixed_ensemble"] = .5 * np.mean([corrections[k] for k in
                                                      ("panel_pc3", "composition", "daily_pattern", "bmi_context")], axis=0)
        if references:
            centered = pcs - pcs[train].mean(axis=0)
            original = fit(d_train, d_train[:,[0]] * centered, resid[:,0], train)
            original_delta = d_test @ (original["base_coef"] - theta) + d_test[:,0] * (centered @ original["coef"])
            aa, bb = both(bio, True)
            historic = fit(d_train, aa, resid[:,0], train)
            panel_delta = d_test[test] @ (historic["base_coef"] - theta) + bb @ historic["coef"]
            corrections["method_a"] = original_delta[test]
            corrections["previous_blend"] = .25 * (original_delta[test] + panel_delta)
        return test, y[test], main[test], corrections

    return evaluate


def score_partition(data, seed):
    person = data[0]
    folds = previous.family_partition(person, seed)
    run_fold = protected_fold(data, folds)
    y_oof, base_oof = np.full(len(person), np.nan), np.full(len(person), np.nan)
    correction = np.full((len(person), len(METHODS)), np.nan)
    picks = []
    selectable = CANDIDATES + ("fixed_ensemble",)
    for outer in range(5):
        blocks = tuple(i for i in range(5) if i != outer)
        tests = [(outer + 1) % 5, (outer + 2) % 5]
        gains = []
        for v in tests:
            _, y, main, fitted = run_fold(tuple(k for k in blocks if k != v), v, False)
            error = (y-main)[:,None]
            delta = np.column_stack([fitted[k] for k in selectable])
            gains.append(np.sum(error**2 - (error-delta)**2, axis=0))
        signs = np.min(gains, axis=0) > 0.
        training_totals = np.where(signs, np.sum(gains, axis=0), -np.inf)
        selected = selectable[int(np.argmax(training_totals))] if signs.any() else "off"
        test, y, main, fitted = run_fold(blocks, outer, True)
        fitted["training_selected"] = fitted[selected] if selected != "off" else np.zeros(len(y))
        correction[test] = np.column_stack([fitted[k] for k in METHODS])
        y_oof[test], base_oof[test] = y, main
        picks.append(selected)
        print("FOLD", seed, outer, selected, int(test.sum()), flush=True)
    ok = np.isfinite(y_oof)
    y = y_oof[ok]
    if not np.isfinite(correction[ok]).all():
        raise ValueError("A variant lacks predictions on the shared cohort")
    error = y - base_oof[ok]
    tss = ((y-y.mean())**2).sum()
    paired = error[:,None]**2 - (error[:,None] - correction[ok])**2
    groups, inv = np.unique(person.split_unit_id.to_numpy()[ok], return_inverse=True)
    delta = 100 * np.stack([np.bincount(inv, weights=v) for v in paired.T]) / tss
    fold_delta = np.stack([paired[folds[ok]==i].sum(axis=0) for i in range(5)])
    output = dict(split=seed, people=len(y), families=len(groups), main_r2=float(1.-np.sum(error**2)/tss),
                  delta_pp=dict(zip(METHODS, delta.sum(axis=1).tolist())),
                  positive_folds=dict(zip(METHODS, (fold_delta>0).sum(axis=0).tolist())), picks=picks)
    return output, groups, delta


def explain(results, mean_delta, interval, against_method_a):
    summary = {}
    for i, name in enumerate(METHODS):
        deltas = [p["delta_pp"][name] for p in results]
        positive = [p["positive_folds"][name] for p in results]
        summary[name] = dict(mean_pp=float(mean_delta[i]), by_split=deltas, positive_folds=positive,
                             simultaneous_ci=interval[i].tolist(),
                             r2_relative_by_split=[x/(100*p["main_r2"])*100 for x,p in zip(deltas,results)],
                             stable_points=bool(min(deltas)>=.10 and min(positive)>=3),
                             ci_vs_method_a=against_method_a[i].tolist())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    project, output = args.project_root.resolve(), args.output.resolve()
    if output.is_relative_to(project):
        parser.error("Output must be outside the source project")
    archive = project / "collaborator_handoff_20261102_v1/experiments/methodA_final_diet_20261204/v2"
    recorded = json.loads((archive/"results/E1__D_Glu.json").read_text())
    prior = json.loads((Path(__file__).resolve().parents[1]/
                        "hpp_fiber_stability_20261205/fiber_stability_aggregate.json").read_text())
    data = archived_inputs(project, archive)
    results, all_deltas = [], []
    cohort = None
    for seed in SPLITS:
        score, ids, delta = score_partition(data, seed)
        if score["people"] != recorded["people"] or score["families"] != recorded["families"]:
            raise ValueError("Method A roster did not reproduce")
        if cohort is not None:
            np.testing.assert_array_equal(ids, cohort)
        cohort = ids
        if seed in prior["splits"]:
            prev = prior["results"][prior["splits"].index(seed)]
            np.testing.assert_allclose(score["main_r2"], prev["off_r2"], rtol=0, atol=1e-7)
            np.testing.assert_allclose(score["delta_pp"]["method_a"], prev["delta_r2_pp"]["gut_full"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(score["delta_pp"]["previous_blend"], prev["delta_r2_pp"]["blend_half"], rtol=0, atol=1e-6)
        print("PARTITION", seed, json.dumps(score, separators=(",",":")), flush=True)
        results.append(score)
        all_deltas.append(delta)
    combined = np.mean(all_deltas, axis=0)
    n = len(cohort)
    draws = np.random.default_rng(20261206).multinomial(n, np.ones(n)/n, size=3000)
    ci = previous.simultaneous_ci(combined, draws)
    vs_a = previous.simultaneous_ci(combined-combined[[0]], draws)
    summary = explain(results, combined.sum(axis=1), ci, vs_a)
    report = dict(splits=list(SPLITS), models=list(METHODS), results=results, summary=summary,
                  main_effect_locked=list(METHODS[len(REFERENCES):]), confirmation_outcomes_used=False)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for name, s in summary.items():
        print("RESULT", name, "mean", round(s["mean_pp"],4), "splits", np.round(s["by_split"],4).tolist(),
              "folds", s["positive_folds"], "interval", np.round(s["simultaneous_ci"],4).tolist(), flush=True)
    print("HPP_LOCKED_INTERACTIONS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
