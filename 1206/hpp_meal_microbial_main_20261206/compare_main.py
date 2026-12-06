"""Compare training-only dual-site microbiome main-effect models on frozen HPP meals."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import pandas as pd
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"hpp_meal_microbiome_reserved_20261206"
sys.path.insert(0, str(PREVIOUS))
import test_modification as prior
from microbial_inputs import FOUR, NPC, SITES, pc_scores, timing, verify_and_load

BASE, MAIN, PID, FAMILY, Y = prior.BASE, prior.MAIN, prior.PID, prior.FAMILY, prior.Y
CANDIDATES = ("clr_ridge", "clr_site_kernel", "clr_reliability", "pc_plus_clr")
ALPHAS = (0.003, 0.01, 0.03, 0.1, 0.3)
NAMES = (BASE, MAIN)+CANDIDATES
BOOTSTRAPS = 5000
VERIFIED_SHA = {
    "test_modification.py": "08e0d395c8f7e14b6235f61986f1a63772e81d8b42ba4c5f6e47b30d229f9c46",
    "microbial_inputs.py": "092b0c082f9a1cc8fb67a062678ce586c7db2974ac7752c4c1e538daf9a02e69",
}
PRIOR_PREDICTION_SHA = "196c7763c62ea9fcabac0cbc78011d6449c73fa20aa8859aa70b799125060fa9"


def assert_sources():
    prior.verify_reference()
    if any(prior.digest(PREVIOUS/name) != sha for name, sha in VERIFIED_SHA.items()):
        raise ValueError("Verified prior microbiome source changed")


def substrate(project, people, person_train, matrices, taxa):
    preprocess = project/"scripts/preprocessing_20261030_v1"
    if str(preprocess) not in sys.path:
        sys.path.insert(0, str(preprocess))
    from preprocessing_v1_20261030 import MicrobiomeCLR

    fit_ids = people.loc[person_train, PID].tolist()
    linear, nonlinear, pcs, sizes = [], [], [], {}
    both_supported = np.ones(len(people), dtype=bool)
    for j, site in enumerate(SITES):
        clf = MicrobiomeCLR().fit(matrices[site][person_train], taxa[site], fit_ids, site=site)
        transformed = clf.transform(matrices[site], taxa[site], site=site)
        supported = transformed["supported"]
        both_supported &= supported
        z = transformed["values"]
        if z.shape[1] < NPC:
            raise ValueError(f"{site} retained fewer than five informative axes")
        sizes[site] = z.shape[1]
        scores = np.zeros((len(z), NPC))
        scores[supported] = pc_scores(z[supported], person_train[supported])
        pcs.append(scores)
        z = np.where(supported[:, None], z/np.sqrt(z.shape[1]), 0.)
        linear.append(z)
        rng = np.random.default_rng(46022+j)
        sample = z[person_train & supported]
        pair = rng.integers(len(sample), size=(4096, 2))
        distance = np.linalg.norm(sample[pair[:, 0]]-sample[pair[:, 1]], axis=1)
        width = np.median(distance)
        if width <= 0 or not np.isfinite(width):
            raise ValueError(f"{site} kernel bandwidth is undefined")
        omega = rng.normal(size=(z.shape[1], 256))/width
        phase = rng.uniform(0, 2*np.pi, 256)
        nonlinear.append(np.sqrt(2/256)*np.cos(z@omega+phase))
    four_raw = historical_four(matrices["gut"], taxa["gut"])
    four = (four_raw-four_raw[person_train].mean(axis=0))/four_raw[person_train].std(axis=0)
    return (np.column_stack(linear)/np.sqrt(2), np.column_stack(nonlinear)/np.sqrt(2),
            np.column_stack(pcs+[four]), both_supported, sizes)


def historical_four(full, taxa):
    leaf = [name.rsplit("|", 1)[-1].removeprefix("s__") for name in taxa]
    if any(leaf.count(name) != 1 for name in FOUR):
        raise ValueError("The historical taxa do not map uniquely to W13")
    logs = np.log(full/full.sum(axis=1, keepdims=True)+1e-6)
    return logs[:, [leaf.index(name) for name in FOUR]]-logs.mean(axis=1, keepdims=True)


def ridge(z, protected, residual, train, weights, alphas):
    w = np.sqrt(weights[train]/weights[train].sum())
    train_design = protected[train]*w[:, None]
    beta = np.linalg.lstsq(train_design, z[train]*w[:, None], rcond=None)[0]
    clean = z-protected@beta
    fit = clean[train]*w[:, None]
    eig, axes = eigh(fit.T@fit)
    cross = axes.T@(fit.T@(residual[train]*w))
    return (clean@axes)@(cross[:, None]/(np.maximum(eig, 0)[:, None]+np.array(alphas)))


def fit(d, training, people, matrices, taxa, project, alphas):
    row_person = pd.Index(people[PID]).get_indexer(d[PID])
    person_train = people[PID].isin(d.loc[training, PID]).to_numpy(bool)
    selector = np.flatnonzero(~d[PID].duplicated())
    if not np.array_equal(row_person[selector], np.arange(len(people))):
        raise ValueError("Person and meal order disagree")
    designs, static, *_ = prior.context_features(d, training)
    x, y = designs["combined"], d[Y].to_numpy(float)
    w = np.sqrt(prior.ref.weight(d))
    beta = np.linalg.lstsq(x[training]*w[training, None], y[training]*w[training], rcond=None)[0]
    context = x@beta
    train_count = np.bincount(row_person[training], minlength=len(people))
    train_sum = np.bincount(row_person[training], weights=(y-context)[training], minlength=len(people))
    residual = train_sum/np.maximum(train_count, 1)
    host = static[selector]
    np.testing.assert_allclose(host[row_person], static, atol=1e-10, rtol=0)
    linear, nonlinear, pcs, supported, sizes = substrate(project, people, person_train, matrices, taxa)
    micro_train = person_train & supported
    pc_main = prior.original.correction(residual, pcs, host, micro_train,
                                        np.ones(len(people))/np.sqrt(micro_train.sum()))
    pc_main[~supported] = 0
    equal = np.ones(len(people))
    # Shrink the contribution of noisy individual means in fitting only.
    reliability = train_count/(train_count+12)
    joined = np.column_stack([linear, nonlinear])/np.sqrt(2)
    terms = (
        (linear, host, residual, equal, 0.),
        (joined, host, residual, equal, 0.),
        (linear, host, residual, reliability, 0.),
        (linear, np.column_stack([host, pcs]), residual-pc_main, equal, pc_main[:, None]),
    )
    predictions = {BASE: context, MAIN: context+pc_main[row_person]}
    for name, (z, protected, target, weights, anchor) in zip(CANDIDATES, terms):
        person_delta = anchor+ridge(z, protected, target, micro_train, weights, alphas[name])
        person_delta[~supported] = 0
        predictions[name] = context[:, None]+person_delta[row_person]
    return predictions, sizes, supported[row_person]


def get_people(d):
    people = d[[PID, FAMILY]].drop_duplicates(PID).reset_index(drop=True)
    people["cohort"], people["research_stage"] = "10k", "00_00_visit"
    return people


def develop(d, matrices, taxa, project):
    spans = d.groupby(FAMILY).day.agg(["min", "max"]).sort_values("min")
    edges = [spans["min"].iloc[int(len(spans)*q)] for q in (.4, .6, .8)]
    windows = []
    people = get_people(d)
    for left, right in zip(edges, edges[1:]+[spans["max"].max()+pd.Timedelta(days=1)]):
        train = d[FAMILY].isin(spans.index[spans["max"] < left]).to_numpy(bool)
        test = d[FAMILY].isin(spans.index[(spans["min"] >= left) & (spans["max"] < right)]).to_numpy(bool)
        if not train.any() or not test.any() or d.loc[train,"day"].max() >= d.loc[test,"day"].min():
            raise ValueError("Early validation windows must be forward in time and family disjoint")
        p, _, support = fit(d, train, people, matrices, taxa, project, dict.fromkeys(CANDIDATES, ALPHAS))
        y = d.loc[test,Y].to_numpy(float)
        w = prior.ref.weight(d.loc[test])
        w /= w.sum()
        denom = w@(y-w@y)**2
        orig_err = y-p[MAIN][test]
        orig_sse = w@(orig_err-w@orig_err)**2
        values = {}
        for name in CANDIDATES:
            err = y[:, None]-p[name][test]
            values[name] = (100*(orig_sse-w@((err-w@err)**2))/denom).tolist()
        windows.append(dict(first_day=str(left.date()), end_before=str(right.date()),
                            people=int(d.loc[test,PID].nunique()), families=int(d.loc[test,FAMILY].nunique()),
                            meals=int(test.sum()),
                            unsupported_people=int(d.loc[test & ~support,PID].nunique()),
                            centered_gain_vs_pc_pp=values))
        print("MICROBIAL_MAIN_WINDOW", str(left.date()), int(test.sum()), flush=True)

    selected_alpha, screen = {}, {}
    for name in CANDIDATES:
        gains = np.array([window["centered_gain_vs_pc_pp"][name] for window in windows])
        means = gains.mean(axis=0)
        best = int(np.argmax(means))
        selected_alpha[name] = (ALPHAS[best],)
        screen[name] = dict(alpha=ALPHAS[best], mean_centered_gain_pp=float(means[best]),
                            positive_windows=int((gains[:,best] > 0).sum()))
    passing = [name for name in CANDIDATES if screen[name]["positive_windows"] >= 2
               and screen[name]["mean_centered_gain_pp"] >= .05]
    selected = max(passing, key=lambda name: screen[name]["mean_centered_gain_pp"]) if passing else MAIN
    return selected, selected_alpha, screen, windows


def freeze(args):
    d, train, held, frozen, receipt = prior.inputs(args)
    people = get_people(d)
    matrices, taxa, registry, sources = verify_and_load(args.project, people, prior.digest)
    discovery = {site: matrix[:d.loc[train,PID].nunique()] for site,matrix in matrices.items()}
    selected, alphas, screen, windows = develop(d.loc[train].copy(), discovery, taxa, args.project)
    p, sizes, supported = fit(d, train, people, matrices, taxa, args.project, alphas)
    if not supported.all():
        raise ValueError("Joint CLR support changed in the final W20 fit")
    np.testing.assert_allclose(p[BASE][~train], frozen["combined"], atol=1e-8, rtol=0)
    old_file = args.prior_micro/"predictions_TRE_ONLY.parquet"
    if prior.digest(old_file) != PRIOR_PREDICTION_SHA:
        raise ValueError("Independent check of the previous dual-site prediction changed")
    old = pd.read_parquet(old_file, columns=prior.IDENTITY+[MAIN])
    pd.testing.assert_frame_equal(held[prior.IDENTITY], old[prior.IDENTITY])
    np.testing.assert_allclose(p[MAIN][~train], old[MAIN], atol=1e-8, rtol=0)
    _, dates = timing(args.project, held, registry)
    out = held[prior.IDENTITY].assign(**{name:p[name][~train].reshape(-1) for name in NAMES})
    if not np.isfinite(out[list(NAMES)].to_numpy()).all():
        raise ValueError("Prediction coverage changed on W20")
    path = args.work/"predictions_TRE_ONLY.parquet"
    out.to_parquet(path, index=False)
    prior.write_json(args.work/"prediction_lock.json", dict(
        code_sha256=prior.digest(Path(__file__)), prediction_sha256=prior.digest(path),
        previous_predictions_sha256=PRIOR_PREDICTION_SHA, source_sha256=sources,
        features_sha256=receipt["feature_sha256"],
        features_receipt_sha256=prior.digest(args.features/"features_receipt.json"),
        fit_people=int(d.loc[train,PID].nunique()), fit_families=int(d.loc[train,FAMILY].nunique()),
        fit_meals=int(train.sum()), sizes=sizes, timings=dates, alphas_grid=ALPHAS,
        screen=screen, selected=selected, windows=windows, held_outcomes_read=False,
        candidate_order=NAMES, bootstraps=BOOTSTRAPS, scores_locked_before_outcome_replay=True,
    ))
    print("MICROBIAL_MAIN_FROZEN", selected, len(out), flush=True)


def metrics(d, y, p, draws=BOOTSTRAPS):
    w = prior.ref.weight(d)
    families, group = np.unique(d[FAMILY].astype(str), return_inverse=True)
    n = len(families)
    reps = np.random.default_rng(266031).multinomial(n, np.full(n, 1/n), size=draws)
    mean_y = y-y.mean()
    err = y[:,None]-p
    delta = p-p[:,[0]]
    if np.max(abs(prior.original.centered(delta, d[PID]))) > 1e-8:
        raise ValueError("A static correction changed meal predictions within a person")
    by_family = lambda v: np.column_stack([np.bincount(group, weights=w*x) for x in v.T])
    sizes = by_family(np.column_stack([np.ones(len(d)), mean_y, mean_y**2]))
    err1, err2 = by_family(err), by_family(err**2)
    contrast = [(name, BASE) for name in NAMES[1:]]+[(name, MAIN) for name in CANDIDATES]
    after = [NAMES.index(a) for a,_ in contrast]
    before = [NAMES.index(b) for _,b in contrast]

    def evaluate(m, e, s, center):
        denom = m[:,[2]]-m[:,[1]]**2/m[:,[0]]
        sse = s-e**2/m[:,[0]] if center else s
        r2 = 1-sse/denom
        pp = 100*(r2[:,after]-r2[:,before])
        return r2, pp

    m_boot, e_boot, s_boot = reps@sizes, reps@err1, reps@err2
    scores = {}
    for name, center in (("overall", False), ("cohort_centered", True)):
        r2, point = evaluate(sizes.sum(axis=0, keepdims=True), err1.sum(axis=0, keepdims=True),
                             err2.sum(axis=0, keepdims=True), center)
        _, boot = evaluate(m_boot, e_boot, s_boot, center)
        point = point[0]
        scale = boot.std(axis=0)
        bound = np.quantile(np.max(abs(boot-point)/np.maximum(scale,1e-12), axis=1), .95)
        scores[name] = dict(r2=dict(zip(NAMES,r2[0].tolist())), contrasts={
            a+"_vs_"+b: dict(pp=float(point[j]), simultaneous95_pp=(
                point[j]+np.array([-1,1])*bound*scale[j]).tolist())
            for j,(a,b) in enumerate(contrast)})
    mean = pd.DataFrame(np.column_stack([y,p])).groupby(d[PID].to_numpy()).mean().to_numpy()
    ybar, pbar = mean[:,0], mean[:,1:]
    scores["person_mean_centered_r2"] = dict(zip(NAMES,(1-(ybar[:,None]-pbar).var(axis=0)/ybar.var()).tolist()))
    return scores


def score(args):
    lock = json.loads((args.work/"prediction_lock.json").read_bytes())
    pred = args.work/"predictions_TRE_ONLY.parquet"
    feat = args.features/"reserved_features_TRE_ONLY.parquet"
    receipt = args.features/"features_receipt.json"
    paths = dict(code_sha256=Path(__file__), prediction_sha256=pred,
                 features_sha256=feat, features_receipt_sha256=receipt)
    if any(prior.digest(path) != lock[key] for key,path in paths.items()):
        raise ValueError("A frozen input or prediction changed")
    source = json.loads(receipt.read_bytes())
    if (source["meal_code_sha256"] != prior.digest(prior.REFERENCE/"hppmeal/cgm.py")
            or source["meal_config_sha256"] != prior.digest(prior.REFERENCE/"config/default.json")):
        raise ValueError("Registered outcome definition changed")
    held, prediction = pd.read_parquet(feat), pd.read_parquet(pred)
    pd.testing.assert_frame_equal(held[prior.IDENTITY], prediction[prior.IDENTITY])
    cfg, cgm = prior.read_config()
    index = dict(tuple(prior.index_for(args.dataset, held[PID].unique()).groupby(PID)))
    jobs = ((pid,index[pid],group) for pid,group in held.groupby(PID))
    y = np.full(len(held), np.nan)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j, result in enumerate(pool.map(partial(prior.labels,dataset=args.dataset,config=cfg,cgm=cgm),jobs),1):
            y[result.index] = result.to_numpy(float)
            if j%400 == 0:
                print("MICROBIAL_MAIN_REPLAY", j, flush=True)
    if not np.isfinite(y).all():
        raise ValueError("Some frozen meal outcomes could not be reproduced")
    scores = metrics(held, y, prediction[list(NAMES)].to_numpy(float))
    comparison = lock["selected"]+"_vs_"+MAIN
    confirmed = lock["selected"] != MAIN and all(
        scores[scope]["contrasts"][comparison]["simultaneous95_pp"][0] > 0
        for scope in ("overall","cohort_centered"))
    prior.write_json(args.output, dict(lock=lock, scores=scores,
        people=int(held[PID].nunique()), families=int(held[FAMILY].nunique()), meals=len(held),
        retained=lock["selected"] if confirmed else MAIN, selected_model_improved=bool(confirmed)))
    print("MICROBIAL_MAIN_COMPLETE", len(held), bool(confirmed), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","score"))
    for key in ("features","work","project","dataset","cache","validated","discovery-context","prior-micro","output"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    required = ("features","work")+(("project","cache","validated","discovery_context","prior_micro")
                                      if args.stage=="freeze" else ("dataset","output"))
    if any(getattr(args,key) is None for key in required):
        parser.error("An input or output path for the requested stage is missing")
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Private predictions must remain in the TRE work area")
    assert_sources()
    if args.stage == "freeze":
        args.work.mkdir(mode=0o700, parents=True, exist_ok=False)
        freeze(args)
    else:
        if args.output.exists():
            parser.error("Choose a new score output")
        score(args)


if __name__ == "__main__":
    main()
