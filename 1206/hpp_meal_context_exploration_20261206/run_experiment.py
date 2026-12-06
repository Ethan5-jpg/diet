"""Freeze and evaluate the meal-context and conditional microbiome branches."""

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE.parent/"hpp_meal_reference_refinement_20261206"
sys.path.insert(0, str(REF))
import refine_reference as ref
from audit_shift import PID, digest, original, split_cache, write_json
from context_model import BASES, INCUMBENT, INTERACTIONS, WINNER, fit

REF_SHA = "73b569c0fcdf93344f4a0e6b6255b8ce5862c6207e798d6e73c13aaad444e39e"
LEVELS = ("base", "stool", "fiber")
Y, ID = ref.Y, ref.ID
EXTRA_HOSTS = (INCUMBENT, "combined")


def paired_values(d, y, stored, uncertainty=True):
    compared = {name: (INCUMBENT+"__base", name+"__base") for name in BASES[1:]}
    compared.update({host+"__"+tag: (host+"__fiber", host+"__"+tag)
                     for host in EXTRA_HOSTS for tag in INTERACTIONS})
    w = ref.weight(d)
    center = y - np.average(y, weights=w)
    error = {key: (y-value)**2 for key, value in stored.items()}
    gain = np.column_stack([error[lo]-error[hi] for lo, hi in compared.values()])
    delta = (100*w@gain)/(w@center**2)
    out = {name: dict(pp=float(value)) for name, value in zip(compared, delta)}
    if uncertainty:
        _, household = np.unique(d.split_unit_id.astype(str), return_inverse=True)
        sum_by_house = np.column_stack([np.bincount(household, weights=w*v) for v in gain.T])
        moments = np.column_stack([np.bincount(household, weights=w*v)
                                   for v in (np.ones(len(w)), center, center**2)])
        n = len(moments)
        count = np.random.default_rng(2026120614).multinomial(n, np.full(n, 1/n), size=4000)
        a = count@moments
        samples = 100*(count@sum_by_house)/(a[:, 2]-a[:, 1]**2/a[:, 0])[:, None]
        scale = samples.std(axis=0)
        bound = np.quantile(np.max(np.abs(samples-delta)/np.maximum(scale, 1e-10), axis=1), .95)
        for i, key in enumerate(compared):
            out[key].update(ci95_pp=np.quantile(samples[:, i], [.025, .975]).tolist(),
                            simultaneous95_pp=(delta[i]+bound*scale[i]*np.array([-1, 1])).tolist())
    return out


def flatten(scores):
    result = {}
    for key, value in scores.items():
        if key in BASES:
            result.update({key+"__"+tag: value[:, i] for i, tag in enumerate(LEVELS)})
        else:
            result[key] = value
    return result


def development(d):
    spans = d.groupby("split_unit_id").day.agg(["min", "max"]).sort_values("min")
    edges = [spans["min"].iloc[int(len(spans)*q)] for q in (.4, .6, .8)]
    records = []
    for left, right in zip(edges, edges[1:]+[spans["max"].max()+pd.Timedelta(days=1)]):
        train = d.split_unit_id.isin(spans.index[spans["max"] < left]).to_numpy()
        evaluate = d.split_unit_id.isin(spans.index[(spans["min"] >= left) & (spans["max"] < right)]).to_numpy()
        if not train.any() or not evaluate.any() or d.loc[train, "day"].max() >= d.loc[evaluate, "day"].min():
            raise ValueError("The three archived development windows must have forward dates")
        _, predictions, _ = fit(d, train, evaluate)
        held = d.loc[evaluate]
        result = paired_values(held, held[Y].to_numpy(float), flatten(predictions), uncertainty=False)
        records.append(dict(
            first_day=str(left.date()), end_before=str(right.date()), people=int(held[PID].nunique()),
            families=int(held.split_unit_id.nunique()), meals=len(held), comparisons=result,
        ))
        print("CONTEXT_FORWARD_WINDOW", str(left.date()), len(held), flush=True)
    return records


def freeze(cache, context_dir, prior, work):
    if digest(REF/"refine_reference.py") != REF_SHA:
        raise ValueError("The best reference version changed")
    d, early, late = ref.load_inputs(cache)
    f = context_dir/"context_TRE_ONLY.parquet"
    source = json.loads((context_dir/"context_receipt.json").read_bytes())
    if (source["context_sha256"] != digest(f) or source["cache_sha256"] != digest(cache)
            or source["own_code_sha256"] != digest(HERE/"diet_context.py")):
        raise ValueError("Diary context does not match the historical meal cache")
    features = pd.read_parquet(f)
    pd.testing.assert_frame_equal(features[["meal_row", PID]], d[["meal_row", PID]])
    d = pd.concat([d, features.drop(columns=["meal_row", PID])], axis=1)
    early_scores = development(d.loc[early].reset_index(drop=True))
    write_json(work/"forward.json", early_scores)
    _, scores, info = fit(d, early, late)
    prediction = d.loc[late, ID].reset_index(drop=True).assign(**flatten(scores))
    if not np.isfinite(prediction.drop(columns=ID).to_numpy(float)).all():
        raise ValueError("Missing predictions in a context branch")
    prior_path = prior/"predictions_TRE_ONLY.parquet"
    prior_lock = json.loads((prior/"lock.json").read_bytes())
    if prior_lock["predictions_sha256"] != digest(prior_path) or prior_lock["candidate"] != WINNER:
        raise ValueError("The best earlier reference receipt changed")
    old = pd.read_parquet(prior_path)
    pd.testing.assert_frame_equal(prediction[ID], old[ID])
    np.testing.assert_allclose(
        scores[INCUMBENT], old[[WINNER+"_"+key for key in original.METHODS]].to_numpy(float),
        atol=1e-8, rtol=0,
    )
    path = work/"predictions_TRE_ONLY.parquet"
    prediction.to_parquet(path, index=False)
    write_json(work/"freeze.json", dict(
        cache_sha256=digest(cache), prediction_sha256=digest(path), source_sha256=digest(Path(__file__)),
        model_sha256=digest(HERE/"context_model.py"), forward_sha256=digest(work/"forward.json"),
        training_people=int(d.loc[early, PID].nunique()), held_people=int(prediction[PID].nunique()),
        held_families=int(prediction.split_unit_id.nunique()), held_meals=len(prediction),
        support=dict(zip(("past_same_day_cgm", "earlier_diary_6h", "prior_fiber_24h", "reference"),
                         info.mean(axis=0).tolist())),
        context_receipt=source, held_postmeal_used_before_freeze=False,
    ))
    print("CONTEXT_ALL_BRANCHES_FROZEN", len(prediction), flush=True)


def score(cache, work, output):
    lock = json.loads((work/"freeze.json").read_bytes())
    path = work/"predictions_TRE_ONLY.parquet"
    for key, f in (("cache_sha256", cache), ("prediction_sha256", path), ("source_sha256", Path(__file__)),
                   ("model_sha256", HERE/"context_model.py"), ("forward_sha256", work/"forward.json")):
        if lock[key] != digest(f):
            raise ValueError(f"Analysis changed after freeze: {key}")
    d, _, late = split_cache(cache, [Y])
    held = d.assign(meal_row=np.arange(len(d))).loc[late].reset_index(drop=True)
    predictions = pd.read_parquet(path)
    pd.testing.assert_frame_equal(held[ID], predictions[ID])
    y = held[Y].to_numpy(float)
    values = {k: predictions[k].to_numpy(float) for k in predictions if k not in ID}
    delta = paired_values(held, y, values)
    centered = original.centered(y[:, None], held[PID])[:, 0]
    center_values = original.centered(np.column_stack(list(values.values())), held[PID])
    within = paired_values(held, centered, dict(zip(values, center_values.T)), uncertainty=False)
    w = ref.weight(held)
    tss = w@((y-np.average(y, weights=w))**2)
    baselines = {}
    for name in BASES:
        error = y-values[name+"__base"]
        baselines[name] = dict(r2=float(1-(w@error**2)/tss), mae_mgdl=float(np.average(abs(error), weights=w)),
                               mean_error_mgdl=float(np.average(error, weights=w)))
    write_json(output, dict(freeze=lock, early=json.loads((work/"forward.json").read_bytes()),
                            held=delta, held_within_person=within, baselines=baselines))
    print("CONTEXT_BRANCH_SCORE_COMPLETE", len(held), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    for key in ("cache", "work"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key in ("context", "prior", "output"):
        parser.add_argument("--"+key, type=Path)
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Use a private TRE directory outside the shared study")
    if args.stage == "freeze":
        if args.context is None or args.prior is None:
            parser.error("The raw diary context and earlier prediction receipt are required")
        args.work.mkdir(mode=0o700, parents=True, exist_ok=False)
        freeze(args.cache, args.context, args.prior, args.work)
    else:
        if args.output is None or args.output.exists():
            parser.error("Provide a new aggregate output path")
        score(args.cache, args.work, args.output)


if __name__ == "__main__":
    main()
