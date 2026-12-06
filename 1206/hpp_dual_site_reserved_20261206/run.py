"""Freeze Method A six-day and fixed oral add-on predictions before household scoring."""

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
from types import MappingProxyType

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from cohort import KEY, FAMILY, PREDICTORS, SITES, digest, load_json, outcome, predictors, profiles, roster


PARENT = "hpp_diary_refinement_20261206"
INCUMBENT_SHA = "2625bf9a7a2dcb3c8d048786cf087e731aafa0bb4f90995353d3a2e33e4e5698"
ARCHIVE_RESULT_SHA = "2fc2bfc17b3fdab7210c5c0580d6d60235fb0869de8fbf563e55017952aa740b"
MODELS = ("main", "old_reliability", "gut_gate6", "oral", "gut_gate6_plus_oral")
CONTRASTS = MappingProxyType({
    "old_reliability_vs_main": ("old_reliability", "main"),
    "gut_gate6_vs_main": ("gut_gate6", "main"),
    "gut_gate6_vs_old_reliability": ("gut_gate6", "old_reliability"),
    "oral_vs_main": ("oral", "main"),
    "gut_gate6_plus_oral_vs_main": ("gut_gate6_plus_oral", "main"),
    "gut_gate6_plus_oral_vs_gut_gate6": ("gut_gate6_plus_oral", "gut_gate6"),
})


def freeze_engine(module):
    # Keep every calculation through the original gut correction exactly as archived.
    # Expose predictions before scoring and add one fixed oral correction to the common baseline.
    source = inspect.getsource(module.fit_partition)
    edits = [
        ("borrow_by_period=False, main_only=False):", "borrow_by_period=False, main_only=False, blind=False):"),
        ("phenotype_support = supported & np.isfinite(y)",
         "phenotype_support = supported & (np.isfinite(y) | (test_fold if blind else False))"),
        ("wave_summary[-1][\"active\"] = active_counts",
         """if blind:
            oral = locked.standardized(micro["pc"][:, :3], train)
            oral_basis = locked.products(d, oral)
            locked_main_train = np.column_stack([d, d*bmi[:,None]])
            locked_main_test = np.column_stack([dt, dt*bmi[:,None]])
            oral_adjustment = locked.locked_ridge(
                oral_basis, locked.products(dt[test],oral[test]), y_res, locked_main_train,
                locked_main_test[test], train, .55, np.ones(oral_basis.shape[1]),
            )
            return test, np.column_stack([
                baseline[test], baseline[test]+incumbent[test], baseline[test]+gate_predictions[2],
                baseline[test]+oral_adjustment, baseline[test]+gate_predictions[2]+oral_adjustment,
            ]), wave_summary[0]
        wave_summary[-1]["active"] = active_counts"""),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("Archived incumbent implementation has changed")
        source = source.replace(old, new)
    namespace = dict(vars(module))
    exec(compile(source, str(module.__file__), "exec"), namespace)
    return namespace["fit_partition"]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def predict(project, work):
    previous = Path(__file__).resolve().parent.parent / PARENT
    script, reference = previous / "diary_refinement.py", previous / "coverage_gate_aggregate.json"
    if digest(script) != INCUMBENT_SHA or digest(reference) != ARCHIVE_RESULT_SHA:
        raise ValueError("Unexpected archived six-day version")
    sys.path.insert(0, str(previous))
    import diary_refinement as incumbent

    handoff = project / "collaborator_handoff_20261102_v1"
    run = handoff / "experiments/methodA_final_diet_20261204/v2"
    data = incumbent.locked.archived_inputs(project, run)
    from model_inputs import discovery_projection, inputs, with_keys

    discovery, archived_raw, taxa, core, unit, estimators, ecology, composition, stats, counts = data
    _, days = inputs(project, run)
    rows = discovery.input_row.to_numpy()
    windows = incumbent.archived.early_late(days, rows)
    gaps = incumbent.diary_gap(days, rows)
    print("DISCOVERY_REPLAY_START", flush=True)
    registered = load_json(reference)
    archive_result = registered["results"][registered["splits"].index("archive")]
    engine = freeze_engine(incumbent)
    replay, _, _ = engine(data, windows, gaps, "archive", gates=True)
    if (replay["people"], replay["families"]) != (archive_result["people"], archive_result["families"]):
        raise ValueError("Archived discovery replay changed group eligibility")
    np.testing.assert_allclose(replay["main_r2"], archive_result["main_r2"], atol=1e-8, rtol=0)
    for model in ("diary_v1", "date_and_pool_if_covered"):
        np.testing.assert_allclose(replay["delta_pp"][model], archive_result["delta_pp"][model], atol=1e-6, rtol=0)
    print("DISCOVERY_REPLAY_MATCH", replay["people"], replay["families"], flush=True)

    reserved, role_sha = roster(project, handoff, discovery)
    scope = pd.concat([discovery[KEY + [FAMILY, "final_role"]], reserved], ignore_index=True)
    person, rebuilt_days = predictors(project, scope, discovery_projection, with_keys)
    for label in PREDICTORS:
        first = person[label].iloc[:len(discovery)]
        if label == "smoking_status":
            np.testing.assert_array_equal(first.astype(str), discovery[label].astype(str))
        else:
            np.testing.assert_allclose(first.to_numpy(float), discovery[label].to_numpy(float),
                                       atol=1e-8, rtol=1e-10, err_msg=label)
    outcome_train = outcome(project, discovery, discovery_projection)
    np.testing.assert_allclose(outcome_train, discovery.D_Glu, atol=1e-9, rtol=0)
    raw, support = profiles(project, scope, taxa, discovery, archived_raw, discovery_projection)
    for site in SITES:
        raw[site][:len(discovery)] = archived_raw[site]
    print("INPUT_PARITY_MATCH", len(discovery), len(reserved), flush=True)

    reserved_person = person.iloc[len(discovery):].copy()
    reserved_person["input_row"] = len(discovery) + np.arange(len(reserved))
    reserved_person["cv_fold"] = 5
    reserved_person["D_Glu"] = np.nan
    combined = pd.concat([discovery, reserved_person], ignore_index=True, sort=False)
    test_days = rebuilt_days.merge(reserved_person[KEY + ["input_row"]], on=KEY, validate="many_to_one")
    combined_gap = np.concatenate([gaps, incumbent.diary_gap(test_days, reserved_person.input_row.to_numpy())])
    combined_windows = np.r_[windows, np.full((len(reserved), windows.shape[1]), np.nan)]
    reserved_counts = reserved_person.E1_days.to_numpy(float)
    combined_counts = np.r_[counts, reserved_counts]
    reserved_stats = np.column_stack([reserved_person.spread, np.full(len(reserved), np.nan)])
    combined_stats = np.r_[stats, reserved_stats]
    eco = incumbent.locked.previous.biological_scores(raw["gut"], taxa["gut"])
    training = combined.final_role.eq("discovery").to_numpy()
    if combined.loc[~training, "D_Glu"].notna().any() or np.any(np.isfinite(combined_windows[~training])):
        raise ValueError("Reserved outcomes present before freeze")
    folds = combined.cv_fold.to_numpy(int)
    if set(folds[training]) != set(range(5)):
        raise ValueError("Unexpected discovery folds")
    data = combined, raw, taxa, core, unit, estimators, eco, np.r_[composition, np.zeros(len(reserved))], combined_stats, combined_counts
    test, prediction, fit_audit = engine(
        data, combined_windows, combined_gap, "all_discovery", gates=True, blind=True,
        plan=(folds, [(5, tuple(range(5)), training)]),
    )
    allowed = (reserved_person.E1.notna() & reserved_person.age_calendar_years.notna()
               & reserved_person.sex_code.isin([0, 1])).to_numpy()
    dual = (support["oral"] & support["gut"])[~training]
    np.testing.assert_array_equal(test[~training], allowed & dual)
    if test[training].any() or prediction.shape != (test.sum(), len(MODELS)) or not np.isfinite(prediction).all():
        raise ValueError("Reserved predictions failed cohort or finite checks")
    frozen = combined.loc[test, KEY + [FAMILY]].reset_index(drop=True).assign(days=combined_counts[test].astype(int))
    frozen[list(MODELS)] = prediction
    prediction_path = work / "predictions_TRE_ONLY.parquet"
    frozen.to_parquet(prediction_path, index=False)
    target_train = work / "discovery_target_TRE_ONLY.npz"
    np.savez(target_train, observed=discovery.D_Glu.to_numpy(float))
    audit = dict(
        discovery_replay={name: replay[name] for name in ("people", "families", "main_r2")},
        replay_delta_pp={name: replay["delta_pp"][name] for name in ("diary_v1", "date_and_pool_if_covered")},
        reserved_people=len(reserved), reserved_families=int(reserved[FAMILY].nunique()),
        locked_oral=int(support["oral"][~training].sum()), locked_gut=int(support["gut"][~training].sum()),
        dual_site=int(dual.sum()), dual_site_and_covariates=int((dual & allowed).sum()),
        predicted_people=len(frozen), predicted_families=int(frozen[FAMILY].nunique()),
        predicted_gate6_people=int(frozen.days.ge(6).sum()), fit=fit_audit,
        role_roster_sha256=role_sha, incumbent_source_sha256=INCUMBENT_SHA,
        archived_summary_sha256=ARCHIVE_RESULT_SHA, frozen_prediction_sha256=digest(prediction_path),
        discovery_target_sha256=digest(target_train), run_sha256=digest(Path(__file__)),
        cohort_sha256=digest(Path(__file__).with_name("cohort.py")),
        prediction_stage_read_reserved_D_Glu_values=False, prior_reserved_use=True,
    )
    write_json(work / "prediction_lock.json", audit)
    print("RESERVED_PREDICTION_LOCKED", len(frozen), frozen[FAMILY].nunique(), flush=True)


def compare(frozen, y, draws=4000):
    e = y[:, None] - frozen[list(MODELS)].to_numpy(float)
    index = {name: i for i, name in enumerate(MODELS)}
    centered = y - y.mean()
    tss = centered @ centered
    groups, inverse = np.unique(frozen[FAMILY].astype(str), return_inverse=True)
    weights = np.random.default_rng(2026120611).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    hh_n = np.bincount(inverse)
    hh_y = np.bincount(inverse, weights=centered)
    hh_y2 = np.bincount(inverse, weights=centered**2)
    boot_tss = weights @ hh_y2 - (weights @ hh_y)**2 / (weights @ hh_n)
    deltas = {}
    for name, (higher, lower) in CONTRASTS.items():
        paired = e[:, index[lower]]**2 - e[:, index[higher]]**2
        people_by_family = np.bincount(inverse, weights=paired)
        bootstrap = 100 * (weights @ people_by_family) / boot_tss
        deltas[name] = dict(pp=float(100 * paired.sum() / tss), ci95_pp=np.quantile(bootstrap, [.025, .975]).tolist())
    return dict(
        people=len(y), families=len(groups), r2=dict(zip(MODELS, (1 - (e**2).sum(axis=0) / tss).tolist())),
        actual_minus_prediction_mean_mgdL=dict(zip(MODELS, e.mean(axis=0).tolist())),
        rmse_mgdL=dict(zip(MODELS, np.sqrt(np.mean(e**2, axis=0)).tolist())),
        contrasts=deltas,
    )


def score(project, work, output):
    from importlib import import_module

    run = project / "collaborator_handoff_20261102_v1/experiments/methodA_final_diet_20261204/v2"
    sys.path.insert(0, str(run))
    from model_inputs import discovery_projection

    lock = load_json(work / "prediction_lock.json")
    pred_file = work / "predictions_TRE_ONLY.parquet"
    target_file = work / "discovery_target_TRE_ONLY.npz"
    if (digest(pred_file) != lock["frozen_prediction_sha256"] or digest(target_file) != lock["discovery_target_sha256"]
            or digest(Path(__file__)) != lock["run_sha256"]
            or digest(Path(__file__).with_name("cohort.py")) != lock["cohort_sha256"]):
        raise ValueError("Prediction inputs or implementation changed after freeze")
    model_core = import_module("model_core")
    *_, phenotype = model_core.loaded_fit(project, run.parents[1] / "estimand_shift_20261104_v1")
    frozen = pd.read_parquet(pred_file)
    raw_reserved = outcome(project, frozen, discovery_projection)
    with np.load(target_file, allow_pickle=False) as data:
        discovery = data["observed"]
    all_y = np.r_[discovery, raw_reserved]
    train = np.arange(len(all_y)) < len(discovery)
    fitted, _ = phenotype(all_y, np.arange(len(all_y)), train, "D_Glu")
    y = fitted[~train]
    ok = np.isfinite(y)
    valid = frozen.loc[ok].reset_index(drop=True)
    outcome_supported = np.isfinite(raw_reserved)
    report = dict(
        endpoint="person-level mean CGM glucose, D_Glu",
        exposure="mean fiber g/1000 kcal over qualified same-day food and CGM dates, minimum 3",
        confirmation="existing HPP reserved household replication; historically scored by v5",
        bootstrap_draws=4000, result_interval="pointwise percentile household paired interval",
        data_lock=lock, outcome_eligible_people=int(outcome_supported.sum()),
        excluded_by_archived_target_transform=int((outcome_supported & ~ok).sum()),
        overall=compare(valid, y[ok]),
        by_coverage={label: compare(valid.loc[group], y[ok][group])
                     for label, group in (("3_to_5", valid.days.lt(6)), ("6_or_more", valid.days.ge(6)))},
    )
    write_json(output, report)
    print("RESERVED_SCORE_COMPLETE", len(valid), valid[FAMILY].nunique(), flush=True)
    print(json.dumps(report["overall"], separators=(",", ":")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict", "score"])
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project, work = args.project_root.resolve(), args.work.resolve()
    if work.is_relative_to(project.parent):
        parser.error("Use a private, TRE-only work directory outside the shared study")
    if args.stage == "predict":
        work.mkdir(mode=0o700, parents=True, exist_ok=False)
        predict(project, work)
    else:
        if args.output is None or args.output.exists():
            parser.error("Use a new path for the aggregate score output")
        score(project, work, args.output)


if __name__ == "__main__":
    main()
