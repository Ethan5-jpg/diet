"""Score fixed dual-site fiber interactions on the W20 meal household holdout."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/x) for x in ("hpp_meal_context_reserved_20261206", "hpp_meal_context_exploration_20261206",
                                     "hpp_meal_reference_refinement_20261206")]
import refine_reference as ref
from audit_shift import digest, original, write_json
from context_model import features as context_features
from prepare_reserved import FAMILY, KEY, IDENTITY, PID, REFERENCE, index_for, labels, read_config
from microbial_inputs import encoders, timing, verify_and_load

Y = ref.Y
BASE = "context"
MAIN = "both_site_main"
JOINT = "both_site_pcs"
NAMES = (BASE, MAIN, "oral_pcs", "gut_pcs", JOINT, "four_gut_taxa", "both_site_by_premeal_state")
CONTRASTS = {
    "both_site_main_vs_context": (MAIN, BASE),
    "oral_fiber": ("oral_pcs", MAIN),
    "gut_fiber": ("gut_pcs", MAIN),
    "both_site_fiber": (JOINT, MAIN),
    "four_gut_taxa_fiber": ("four_gut_taxa", MAIN),
    "additional_premeal_state_interaction": ("both_site_by_premeal_state", JOINT),
    "combined_vs_gut_fiber": (JOINT, "gut_pcs"),
}
PRIMARY = "both_site_fiber"
SHAS = {
    ROOT/"hpp_meal_context_exploration_20261206/context_model.py": "66f233ce5b0b16f7e985f53afcb6926290f7534479e2cd94da916268711a7839",
    ROOT/"hpp_meal_context_reserved_20261206/validate_reserved.py": "4df01361d11642dfd0b96303e229f7446545973c509d4c73e3621bad2c62bb73",
    ROOT/"hpp_meal_context_reserved_20261206/prepare_reserved.py": "9f9e1ef0801198435ade5b5c8896af2f4a992d002e069e8e521f642cbec23375",
}


def verify_reference():
    if any(digest(path) != value for path, value in SHAS.items()):
        raise ValueError("An established HPP model or window implementation changed")


def fit_modification(d, tr, held, transformed):
    designs, static, _, fiber, _, state, _, _, _ = context_features(d, tr)
    design = designs["combined"]
    y = d[Y].to_numpy(float)
    w = ref.weight(d)
    w = np.sqrt(w/w[tr].sum())
    coef = np.linalg.lstsq(design[tr]*w[tr, None], y[tr]*w[tr], rcond=None)[0]
    main_context = design@coef
    oral, gut, four = (transformed[key] for key in ("oral", "gut", "four_gut"))
    micro = np.column_stack([oral, gut, four])
    with_main = main_context+original.correction(y-main_context, micro, static, tr, w)
    protect = np.column_stack([design, micro])
    residual = y-with_main

    def interact(scores):
        return original.correction(residual, scores*fiber[:, None], protect, tr, w)

    both = np.column_stack([oral, gut])
    products = both*fiber[:, None]
    joint = with_main+interact(both)
    conditional_protect = np.column_stack([protect, products, both*state[:, None], state*fiber])
    contextual = joint+.5*original.correction(y-joint, products*state[:, None], conditional_protect, tr, w)
    return {
        BASE:main_context[held], MAIN:with_main[held],
        "oral_pcs":(with_main+interact(oral))[held], "gut_pcs":(with_main+interact(gut))[held],
        JOINT:joint[held], "four_gut_taxa":(with_main+interact(four))[held],
        "both_site_by_premeal_state":contextual[held],
    }


def inputs(args):
    reserved_path = args.features/"reserved_features_TRE_ONLY.parquet"
    receipt = json.loads((args.features/"features_receipt.json").read_bytes())
    parent = json.loads((args.validated/"prediction_lock.json").read_bytes())
    prior = args.validated/"predictions_TRE_ONLY.parquet"
    if (receipt["feature_sha256"] != digest(reserved_path) or parent["features_sha256"] != digest(reserved_path)
            or parent["predictions_sha256"] != digest(prior) or parent["cache_sha256"] != digest(args.cache)):
        raise ValueError("The independently evaluated W20 predictors or cohort changed")
    reserved = pd.read_parquet(reserved_path)
    frozen = pd.read_parquet(prior)
    pd.testing.assert_frame_equal(reserved[IDENTITY], frozen[IDENTITY])
    d, early, _ = ref.load_inputs(args.cache)
    old = args.discovery_context/"context_TRE_ONLY.parquet"
    signature = json.loads((args.discovery_context/"context_receipt.json").read_bytes())
    if digest(old) != signature["context_sha256"] or digest(args.cache) != signature["cache_sha256"]:
        raise ValueError("Historical discovery diary features changed")
    context = pd.read_parquet(old)
    pd.testing.assert_frame_equal(d[["meal_row", PID]], context[["meal_row", PID]])
    d = pd.concat([d, context.drop(columns=["meal_row", PID])], axis=1).loc[early].reset_index(drop=True)
    if set(d[PID]) & set(reserved[PID]) or set(d[FAMILY]) & set(reserved[FAMILY]):
        raise ValueError("Discovery families and the reserved meal cohort overlap")
    joined = pd.concat([d, reserved], ignore_index=True, sort=False)
    tr = np.arange(len(joined)) < len(d)
    if not joined.loc[~tr, Y].isna().all() or (len(d), d[PID].nunique()) != (57158, 2788):
        raise ValueError("The training target or blindness contract was violated")
    return joined, tr, reserved, frozen, receipt


def freeze(args):
    verify_reference()
    d, tr, reserved, frozen, receipt = inputs(args)
    people = d[[PID, FAMILY]].drop_duplicates(PID).reset_index(drop=True)
    people["cohort"], people["research_stage"] = "10k", "00_00_visit"
    person_train = people[PID].isin(d.loc[tr, PID]).to_numpy(bool)
    matrices, taxa, locked, shas = verify_and_load(args.project, people, digest)
    encoded, audit = encoders(args.project, people, person_train, matrices, taxa)
    timing_map, date_audit = timing(args.project, reserved, locked)
    ordered = pd.Index(people[PID]).get_indexer(d[PID])
    if (ordered < 0).any():
        raise ValueError("A frozen person had no W13 projection")
    seen_four = d.loc[tr].drop_duplicates(PID)[original.TAXA].to_numpy(float)
    if len(seen_four) != person_train.sum() or not np.isfinite(seen_four).all():
        raise ValueError("The historical four-taxon features are not available")
    predicted = fit_modification(d, tr, ~tr, {key: arr[ordered] for key, arr in encoded.items()})
    np.testing.assert_allclose(predicted[BASE], frozen["combined"], rtol=0, atol=1e-8)
    out = reserved[IDENTITY].assign(**predicted).merge(timing_map, on=PID, how="left", validate="many_to_one")
    if not np.isfinite(out[list(NAMES)].to_numpy(float)).all():
        raise ValueError("An interaction was not predicted on the shared W20 cohort")
    path = args.work/"predictions_TRE_ONLY.parquet"
    out.to_parquet(path, index=False)
    corrs = [np.corrcoef(seen_four[:, i], encoded["four_raw_clr"][person_train, i])[0, 1] for i in range(4)]
    write_json(args.work/"prediction_lock.json", dict(
        code_sha256=digest(Path(__file__)), microbial_inputs_sha256=digest(HERE/"microbial_inputs.py"),
        features_sha256=receipt["feature_sha256"], predictions_sha256=digest(path),
        prepared_receipt_sha256=digest(args.features/"features_receipt.json"),
        original_context_prediction_sha256=digest(args.validated/"predictions_TRE_ONLY.parquet"),
        training_cache_sha256=digest(args.cache), source_sha256=shas, encoders=audit,
        historical_four_clr_pearson=corrs, timing=date_audit,
        qced_presensor_subgroup_minimum_families=100,
        fit_people=int(person_train.sum()), fit_families=int(d.loc[tr,FAMILY].nunique()),
        scored_people=int(out[PID].nunique()), scored_families=int(out[FAMILY].nunique()), scored_meals=len(out),
        primary=PRIMARY, contrast_order=list(CONTRASTS), held_y_read_for_fitting=False,
        criterion="Joint fiber interaction simultaneous lower bound >0 in both raw meal and within-person R2",
    ))
    print("DUAL_SITE_MEAL_PREDICTIONS_FROZEN", len(out), out[PID].nunique(), out[FAMILY].nunique(), flush=True)


def summarize(d, y, p, draws=5000):
    w = ref.weight(d)
    _, groups = np.unique(d[FAMILY].astype(str), return_inverse=True)
    n = int(groups.max())+1
    sampled = np.random.default_rng(2026120617).multinomial(n, np.full(n, 1/n), size=draws)
    names = list(NAMES)
    i = {key:j for j,key in enumerate(names)}
    left = [i[before] for _,before in CONTRASTS.values()]
    right = [i[after] for after,_ in CONTRASTS.values()]

    def families(matrix):
        return np.column_stack([np.bincount(groups, weights=w*col) for col in matrix.T])

    result = {}
    for scope in ("meal_level", "within_person"):
        if scope == "within_person":
            y = original.centered(y[:,None], d[PID])[:,0]
            p = original.centered(p, d[PID])
        normal = y - np.average(y, weights=w)
        err = y[:, None]-p
        err2 = err**2
        gains = err2[:, left]-err2[:, right]
        base_tss = w@normal**2
        moment = sampled@families(np.column_stack([np.ones(len(d)), normal, normal**2]))
        denom = moment[:,2]-moment[:,1]**2/moment[:,0]
        boot = 100*(sampled@families(gains))/denom[:,None]
        pp = 100*(w@gains)/base_tss
        scale = boot.std(axis=0)
        bound = np.quantile(np.max(abs(boot-pp)/np.maximum(scale,1e-12),axis=1),.95)
        contrast = {key:dict(pp=float(point), ci95_pp=np.quantile(boot[:,j],[.025,.975]).tolist(),
                             simultaneous95_pp=(point+np.array([-1,1])*bound*scale[j]).tolist())
                    for j,(key,point) in enumerate(zip(CONTRASTS,pp))}

        change = p[:,i[JOINT]]-p[:,i[MAIN]]
        if scope == "meal_level":
            change -= np.average(change, weights=w)
            base = err[:,i[MAIN]]-np.average(err[:,i[MAIN]], weights=w)
        else:
            base = err[:,i[MAIN]]
        moment_j = families(np.column_stack([change*base,change**2]))
        bs = sampled@moment_j
        alignment = moment_j.sum(axis=0)
        contrast_slope = dict(slope=float(alignment[0]/alignment[1]),
                              ci95=np.quantile(bs[:,0]/bs[:,1],[.025,.975]).tolist())
        result[scope] = dict(r2=dict(zip(names,(1-(w@err2)/base_tss).tolist())),
                             changes=contrast, joint_direction=contrast_slope)
    if abs(result["within_person"]["changes"]["both_site_main_vs_context"]["pp"]) > 1e-8:
        raise ValueError("Static microbial main effects changed the within-person score")
    return dict(people=int(d[PID].nunique()), families=n, meals=len(d), **result)


def score(args):
    verify_reference()
    lock_path = args.work/"prediction_lock.json"
    lock = json.loads(lock_path.read_bytes())
    prediction = args.work/"predictions_TRE_ONLY.parquet"
    feature = args.features/"reserved_features_TRE_ONLY.parquet"
    feature_receipt = args.features/"features_receipt.json"
    sources = dict(code_sha256=Path(__file__), microbial_inputs_sha256=HERE/"microbial_inputs.py",
                   features_sha256=feature, predictions_sha256=prediction, prepared_receipt_sha256=feature_receipt)
    if any(lock[key] != digest(path) for key,path in sources.items()):
        raise ValueError("An artifact changed after prediction freeze")
    source = json.loads(feature_receipt.read_bytes())
    if (source["meal_code_sha256"] != digest(REFERENCE/"hppmeal/cgm.py")
            or source["meal_config_sha256"] != digest(REFERENCE/"config/default.json")):
        raise ValueError("Registered meal outcome definition changed")
    held = pd.read_parquet(feature)
    p = pd.read_parquet(prediction)
    pd.testing.assert_frame_equal(held[IDENTITY], p[IDENTITY])
    cfg, cgm = read_config()
    refs = dict(tuple(index_for(args.dataset, held[PID].unique()).groupby(PID)))
    jobs = ((pid,refs[pid],group) for pid,group in held.groupby(PID))
    y = np.full(len(held), np.nan)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j,r in enumerate(pool.map(partial(labels,dataset=args.dataset,config=cfg,cgm=cgm),jobs),1):
            y[r.index] = r.to_numpy(float)
            if j%250 == 0:
                print("DUAL_SITE_MEAL_REPLAY",j,flush=True)
    if not np.isfinite(y).all():
        raise ValueError("Outcome replay did not fill all frozen meal rows")
    predictors = p[list(NAMES)].to_numpy(float)
    overall = summarize(held,y,predictors)
    result = {}
    for key, use in (("both_samples_before_cgm",p.both_before_cgm.to_numpy(bool)),
                     ("libre_pro_iq",held.device.eq("abbott_freestyle_libre_pro_iq").fillna(False).to_numpy(bool))):
        n = int(held.loc[use,FAMILY].nunique())
        result[key] = (summarize(held.loc[use],y[use],predictors[use],draws=2000) if n >= 100
                       else dict(people=int(held.loc[use,PID].nunique()),families=n,meals=int(use.sum()),too_small=True))
    verdict = all(overall[scope]["changes"][PRIMARY]["simultaneous95_pp"][0] > 0
                  for scope in ("meal_level","within_person"))
    write_json(args.output,dict(lock=lock,overall=overall,subgroups=result,passes_primary_rule=bool(verdict)))
    print("DUAL_SITE_MEAL_SCORE_COMPLETE",len(held),held[PID].nunique(),bool(verdict),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze","score"])
    for key in ("features","work","project","dataset","cache","validated","discovery-context","output"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--workers",type=int,default=16)
    args = parser.parse_args()
    required = ("features","work")+(("project","cache","validated","discovery_context") if args.stage=="freeze" else
                                   ("dataset","output"))
    if any(getattr(args,name) is None for name in required):
        parser.error("The selected stage is missing an input or output path")
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Keep participant-level files within the private TRE work area")
    if args.stage=="freeze":
        args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
        freeze(args)
    else:
        if args.output.exists():
            parser.error("Choose a new score output")
        score(args)


if __name__=="__main__":
    main()
