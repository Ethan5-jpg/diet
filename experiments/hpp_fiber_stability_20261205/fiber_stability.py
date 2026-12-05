"""Check repeatable HPP fiber-by-microbiome gains against the archived Method A baseline."""
import argparse
import json
import os
import sys
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
import numpy as np
from scipy.special import xlogy

SPLITS = ("archive", 2026120501, 2026120502)
NAMES = ("gut_full", "gut_half", "panel_full", "panel_half", "blend_half", "gut_calibrated")


def biological_scores(raw, labels):
    possible = [
        ("ruminococcus_bromii",), ("bifidobacterium_adolescentis",),
        ("eubacterium_rectale", "agathobacter_rectalis"),
    ]
    ends = [name.rsplit("|", 1)[-1].lower().removeprefix("s__") for name in labels]
    columns = []
    for match in possible:
        candidates = [i for i, name in enumerate(ends) if name in match]
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous or missing prior taxa: {match}; n={len(candidates)}")
        columns.append(candidates[0])
    total = raw.sum(axis=1)
    good = np.isfinite(raw).all(axis=1) & (raw >= 0).all(axis=1) & np.isclose(total, 1, rtol=0, atol=.001)
    z = np.full((len(raw),2), np.nan)
    z[good,0] = np.log1p(raw[good][:,columns].sum(axis=1)/.0001)
    prob = raw[good] / total[good,None]
    z[good,1] = -xlogy(prob,prob).sum(axis=1)
    return z


def load_inputs(project, run):
    sys.path.insert(0, str(run))
    import model_core as core
    from model_inputs import UNITS, inputs

    source_root = project / "data_qc/w20_simplified_20261101_v2"
    previous = run.parents[1] / "estimand_shift_20261104_v1"
    basis, _, fit, clr, pca, phenotype = core.loaded_fit(project, previous)
    person, _ = inputs(project, run)
    if not person.final_role.eq("discovery").all() or not person.split_unit_id.notna().all():
        raise ValueError("Out-of-scope discovery roster or missing family identifiers")
    raw, taxa = {}, {}
    for site in ("oral", "gut"):
        with np.load(source_root / (site+"_raw_TRE_ONLY.npz"), allow_pickle=False) as source:
            raw[site] = source["abundance"]
        taxa[site] = json.loads((source_root / (site+"_taxa.json")).read_text())
    return person, raw, taxa, core, UNITS["E1"], (basis, fit, clr, pca, phenotype)


def family_partition(person, seed):
    if seed == "archive":
        return person.cv_fold.to_numpy(int)
    _, inv = np.unique(person.split_unit_id.astype(str), return_inverse=True)
    permutation = np.random.default_rng(seed).permutation(int(inv.max())+1)
    return (permutation % 5)[inv]


def make_fold_evaluator(data, folds):
    person, raw, taxa, core, unit, (basis, fit, clr, pca, phenotype) = data
    fixed = biological_scores(raw["gut"], taxa["gut"])
    ids = person.participant_id.to_numpy()
    fam = person.split_unit_id.to_numpy()
    value = person.E1.to_numpy(float)
    base_support = np.isfinite(value) & person.age_calendar_years.notna().to_numpy() & person.sex_code.isin([0,1]).to_numpy()
    cache = {}

    def encoding(blocks):
        key = tuple(sorted(blocks))
        if key not in cache:
            cache[key] = core.microbiome(raw, taxa, ids, np.isin(folds,key), clr, pca)
        return cache[key]

    def evaluate(training_blocks, test_block, panel):
        train_encoder = np.isin(folds, training_blocks)
        f = encoding(training_blocks)
        y = core.target(person,"D_Glu",train_encoder,phenotype)
        eligible = base_support & np.isfinite(y) & ~f["missing"].any(axis=1)
        tr, va = train_encoder & eligible, (folds==test_block) & eligible
        if np.intersect1d(fam[tr],fam[va]).size:
            raise ValueError("Training and test families overlap")
        h = core.host_matrix(person,tr,"D_Glu")
        bt, _ = core.diet_basis(value,train_encoder,unit,h[:,1],h[:,2],basis,False)
        response = np.column_stack([y,bt])

        def nuisance(mask, feature, inner):
            adj = [core.host_matrix(person,mask,"D_Glu"),
                   feature["pc"][:,:5],feature["pc"][:,10:15]]
            if inner:
                adj.append(feature["missing"])
            return fit(np.column_stack(adj),feature["z"],response,mask)["prediction"]

        full = nuisance(tr,f,False)
        cf = np.zeros_like(response)
        for slot in training_blocks:
            inside = tuple(k for k in training_blocks if k!=slot)
            keep = (folds==slot) & tr
            inner = nuisance(np.isin(folds,inside) & tr,encoding(inside),True)
            cf[keep] = inner[keep]
        residual = response-cf
        safe = residual[:,1:]
        rb = bt-full[:,1:]
        theta = np.linalg.lstsq(safe[tr],residual[tr,0],rcond=None)[0]
        base = full[:,0]+rb @ theta
        pc = f["pc"][:,core.SITES["G"]]
        pc = pc-pc[tr].mean(axis=0)
        g = fit(safe,safe[:,[0]] * pc,residual[:,0],tr)
        gut = full[:,0] + rb @ g["base_coef"] + rb[:,0]*(pc @ g["coef"])
        corrections = [gut[va]-base[va]]
        if panel:
            if not np.isfinite(fixed[tr|va]).all():
                raise ValueError("Historical panel does not cover the exact Method A sample")
            zz = (fixed-fixed[tr].mean(axis=0))/fixed[tr].std(axis=0)
            za = np.column_stack([safe[:,[0]]*zz,safe[:,[1]]*zz])
            zb = np.column_stack([rb[:,[0]]*zz,rb[:,[1]]*zz])
            b = fit(safe,za,residual[:,0],tr)
            bio = full[:,0]+rb @ b["base_coef"]+zb @ b["coef"]
            corrections.append(bio[va]-base[va])
        return va,y[va],base[va],corrections
    return evaluate


def scores_one(data, seed):
    person = data[0]
    folds = family_partition(person,seed)
    fit_fold = make_fold_evaluator(data,folds)
    n = len(person)
    measured, base = np.full(n,np.nan), np.full(n,np.nan)
    predictions = np.full((n,len(NAMES)), np.nan)
    scales = []
    for f in range(5):
        training = tuple(k for k in range(5) if k!=f)
        cal = (f+1)%5
        _, yc, bc, (dc,) = fit_fold(tuple(k for k in training if k!=cal),cal,False)
        scale = float(np.clip(dc @ (yc-bc)/(dc @ dc),0,1)) if dc @ dc>0 else 0.
        scales.append(scale)
        va, y, b, (g,p) = fit_fold(training,f,True)
        measured[va], base[va] = y,b
        predictions[va] = b[:,None] + np.column_stack([g,.5*g,p,.5*p,.25*(g+p),scale*g])
    ix = np.flatnonzero(np.isfinite(measured))
    if not np.isfinite(predictions[ix]).all():
        raise ValueError("Missing OOF predictions")
    y = measured[ix]
    ss = ((y-y.mean())**2).sum()
    base_error = (y-base[ix])**2
    delta = base_error[:,None]-(y[:,None]-predictions[ix])**2
    families, inv = np.unique(person.split_unit_id.to_numpy()[ix],return_inverse=True)
    fold_improvement = np.stack([delta[folds[ix]==j].sum(axis=0) for j in range(5)])
    famdelta = np.stack([np.bincount(inv,weights=k) for k in delta.T])*100/ss
    result = dict(people=len(ix),families=len(families),off_r2=float(1-base_error.sum()/ss),
                  delta_r2_pp=dict(zip(NAMES,famdelta.sum(axis=1).tolist())),
                  positive_folds=dict(zip(NAMES,(fold_improvement>0).sum(axis=0).tolist())),
                  train_calibration_scale=scales)
    return result,families,famdelta


def simultaneous_ci(delta, draws):
    point = delta.sum(axis=1)
    boot = draws @ delta.T
    se = boot.std(axis=0,ddof=1)
    scale = np.where(se>0,se,1.)
    size = np.quantile(np.max(np.abs(boot-point)/scale,axis=1),.95)
    return np.column_stack((point-size*se,point+size*se))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path, help="Read-only HPP input project")
    parser.add_argument("--output", required=True, type=Path, help="Aggregate JSON in your own TRE study")
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output.resolve()
    if output.is_relative_to(project):
        parser.error("Choose an output in your own TRE study, outside the input project")
    run = project / "collaborator_handoff_20261102_v1/experiments/methodA_final_diet_20261204/v2"
    data = load_inputs(project, run)
    orig = json.loads((run / "results/E1__D_Glu.json").read_text())
    results, groups, deltas = [], [], []
    for seed in SPLITS:
        result,fams,delta = scores_one(data,seed)
        if not (result["people"]==orig["people"] and result["families"]==orig["families"]):
            raise ValueError(f"Different roster for {seed}: {result['people']} / {result['families']}")
        if seed=="archive":
            original = orig["method_a"]
            np.testing.assert_allclose(result["off_r2"],original["M_R2"],atol=1e-7,rtol=0)
            np.testing.assert_allclose(result["delta_r2_pp"]["gut_full"],100*original["G"]["out_of_fold_increment"]["estimate"],atol=1e-5,rtol=0)
        print("PARTITION",seed,result,flush=True)
        results.append(result)
        groups.append(fams)
        deltas.append(delta)
    for ids in groups[1:]:
        np.testing.assert_array_equal(ids,groups[0])
    combined = np.mean(deltas,axis=0)
    n = len(groups[0])
    weights = np.random.default_rng(20261205).multinomial(n,np.ones(n)/n,size=3000)
    against_off = simultaneous_ci(combined,weights)
    against_g = simultaneous_ci(combined[1:]-combined[[0]],weights)
    summary = {}
    for i,name in enumerate(NAMES):
        increments = [r["delta_r2_pp"][name] for r in results]
        folds = [r["positive_folds"][name] for r in results]
        vs_g = [r["delta_r2_pp"][name]-r["delta_r2_pp"]["gut_full"] for r in results]
        summary[name] = dict(mean_delta_vs_off=float(combined[i].sum()),
          simultaneous_ci_vs_off=against_off[i].tolist(), delta_by_split=increments, positive_folds=folds,
          stable_points=bool(min(increments)>=.10 and min(folds)>=3),
          evidence_vs_off=bool(against_off[i,0]>0),
          delta_vs_gut_full=vs_g,
          simultaneous_ci_vs_gut_full=([0.,0.] if i==0 else against_g[i-1].tolist()))
        print("SUMMARY",name,json.dumps(summary[name],separators=(",",":")),flush=True)
    output.write_text(
        json.dumps({"splits":SPLITS,"results":results,"summary":summary},indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("FIBER_STABILITY_DONE",flush=True)


if __name__=="__main__":
    main()
