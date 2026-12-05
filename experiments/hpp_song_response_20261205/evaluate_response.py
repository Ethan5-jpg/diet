"""Compare host-only and host-plus-gut prediction on matched, held-out HPP households."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from response_inputs import assemble

HOST = ["hba1c", "bmi", "age", "sex"]
RIDGE = [1, 10, 100, 1000]
LOGISTIC = [.003, .03, .3, 3.]
SEED = 20261205


def inputs(frame, profile):
    base = frame[HOST].to_numpy(float)
    abundance = profile[frame.input_row.to_numpy(int)]
    relative = abundance / abundance.sum(axis=1)[:, None]
    clr = np.log(relative + 1e-6)
    clr -= clr.mean(axis=1, keepdims=True)
    diversity = -xlogy(relative, relative).sum(axis=1)
    return base, clr, diversity


def designs(parts, train, test):
    host, clr, diversity = parts
    s = StandardScaler().fit(host[train])
    base = s.transform(host[train]), s.transform(host[test])
    p = PCA(n_components=min(10, len(train)-1, clr.shape[1]),
            svd_solver="randomized", random_state=SEED).fit(clr[train])
    g0 = np.column_stack([p.transform(clr[train]), diversity[train]])
    g1 = np.column_stack([p.transform(clr[test]), diversity[test]])
    g = StandardScaler().fit(g0)
    expanded = np.column_stack([base[0], g.transform(g0)]), np.column_stack([base[1], g.transform(g1)])
    return base, expanded


def train_predict(design, y, down, alpha, c):
    train, test = design
    direction = LogisticRegression(C=c, max_iter=2000).fit(train, down)
    return Ridge(alpha=alpha).fit(train, y).predict(test), direction.predict_proba(test)[:, 1]


def cross_validate(frame, profile):
    parts = inputs(frame, profile)
    y = frame.response.to_numpy(float)
    down = (y < -1e-10).astype(int)
    groups = frame.split_unit_id.to_numpy()
    output = np.full((2, 3, len(y)), np.nan)
    chosen = []
    for train, test in GroupKFold(n_splits=5).split(y, groups=groups):
        if np.intersect1d(groups[train], groups[test]).size:
            raise ValueError("Outer family leakage")
        reg_error = np.zeros((2,len(RIDGE)))
        class_error = np.zeros((2,len(LOGISTIC)))
        for inner0, inner1 in GroupKFold(n_splits=4).split(y[train], groups=groups[train]):
            a, b = train[inner0], train[inner1]
            if np.intersect1d(groups[a], groups[b]).size:
                raise ValueError("Inner family leakage")
            for m,(x0,x1) in enumerate(designs(parts,a,b)):
                for j,alpha in enumerate(RIDGE):
                    e = Ridge(alpha=alpha).fit(x0,y[a]).predict(x1)-y[b]
                    reg_error[m,j] += e @ e
                for j,c in enumerate(LOGISTIC):
                    q = LogisticRegression(C=c,max_iter=2000).fit(x0,down[a]).predict_proba(x1)[:,1]
                    e = q - down[b]
                    class_error[m,j] += e @ e
        settings = []
        for m, design in enumerate(designs(parts,train,test)):
            alpha = RIDGE[int(reg_error[m].argmin())]
            c = LOGISTIC[int(class_error[m].argmin())]
            output[m,0,test], output[m,1,test] = train_predict(design, y[train], down[train], alpha, c)
            nonlinear = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=7,
                    min_samples_leaf=15, learning_rate=.05, l2_regularization=2,
                    early_stopping=False, random_state=SEED).fit(design[0], down[train])
            output[m,2,test] = nonlinear.predict_proba(design[1])[:,1]
            settings.append({"ridge_alpha":alpha,"logistic_c":c})
        chosen.append(settings)
    if not np.isfinite(output).all():
        raise ValueError("Missing out-of-fold predictions")
    return y,down,groups,output,chosen


def metrics(y, down, f):
    sse = np.square(y-f[:,0,:]).sum(axis=1)
    sst = ((y-y.mean())**2).sum()
    if sst == 0:
        raise ValueError("No response variance")
    r2 = 1-sse/sst
    auc = [roc_auc_score(down, row) for row in f[:,1,:]]
    brier = np.square(down-f[:,1,:]).mean(axis=1)
    tree_auc = [roc_auc_score(down, row) for row in f[:,2,:]]
    return {"r2_host":float(r2[0]),"r2_with_gut":float(r2[1]),"delta_r2_pp":float(100*(sse[0]-sse[1])/sst),
            "rmse_host":float(np.sqrt(sse[0]/len(y))),"rmse_with_gut":float(np.sqrt(sse[1]/len(y))),
            "auc_host":float(auc[0]),"auc_with_gut":float(auc[1]),"delta_auc":float(auc[1]-auc[0]),
            "brier_host":float(brier[0]),"brier_with_gut":float(brier[1]),
            "tree_auc_host":float(tree_auc[0]),"tree_auc_with_gut":float(tree_auc[1]),
            "tree_delta_auc":float(tree_auc[1]-tree_auc[0])}


def uncertainty(y, down, groups, out):
    _, code = np.unique(groups, return_inverse=True)
    families = [np.flatnonzero(code==i) for i in range(code.max()+1)]
    random = np.random.default_rng(SEED)
    delta = []
    for _ in range(1200):
        ix = np.concatenate([families[i] for i in random.integers(len(families),size=len(families))])
        if np.unique(down[ix]).size != 2 or np.var(y[ix])==0:
            continue
        m = metrics(y[ix],down[ix],out[:,:,ix])
        delta.append([m["delta_r2_pp"],m["delta_auc"],m["tree_delta_auc"]])
    q = np.percentile(delta,[2.5,97.5],axis=0)
    return {"delta_r2_pp_ci95":q[:,0].tolist(),"delta_auc_ci95":q[:,1].tolist(),"tree_delta_auc_ci95":q[:,2].tolist()}


def repeatability(frame):
    pair = frame[["early_response","late_response"]].dropna()
    if len(pair) < 15:
        return {"n_both_half_labels":len(pair)}
    return {"n_both_half_labels":len(pair),"pearson_r":float(pearsonr(pair.early_response,pair.late_response).statistic),
            "sign_agreement":float(np.mean((pair.early_response<0)==(pair.late_response<0)))}


def run_one(frame, profiles):
    n, fam = len(frame), int(frame.split_unit_id.nunique())
    low = int((frame.response < -1e-10).sum())
    out = {"n":n,"families":fam,"lower_glucose_n":low}
    if n:
        out["response_median"] = float(frame.response.median())
        out["response_quartiles"] = frame.response.quantile([.25,.75]).tolist()
    if "pairs" in frame:
        out.update(repeatability(frame))
        if n:
            out["median_matched_pairs"] = float(frame.pairs.median())
            out["median_fiber_dose_gap"] = float(frame.dose_gap.median())
    if fam < 40 or min(low,n-low) < 10:
        out["prediction_status"] = "insufficient support for nested household evaluation"
        return out
    y, down, groups, estimates, settings = cross_validate(frame,profiles)
    out["metrics"] = metrics(y,down,estimates)
    out["paired_family_resampling"] = uncertainty(y,down,groups,estimates)
    out["outer_training_choices"] = settings
    return out


def evaluate(project_root, data_root, dest):
    profiles, cohorts, coverage = assemble(project_root, data_root)
    result = {"coverage":coverage,"experiments":{}}
    for name, frame in cohorts.items():
        print("EVALUATING",name,len(frame),flush=True)
        result["experiments"][name] = run_one(frame,profiles)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("COVERAGE",json.dumps(coverage),flush=True)
    for name,row in result["experiments"].items():
        print(name,json.dumps({k:v for k,v in row.items() if k!="outer_training_choices"}),flush=True)
    print("HPP_SONG_PIPELINE_COMPLETE",dest.name,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path, help="HPP multisystem project directory inside TRE")
    parser.add_argument("--data-root", type=Path, default=Path.home() / "studies/hpp_datasets")
    parser.add_argument("--output", required=True, type=Path, help="Aggregate results JSON inside TRE")
    args = parser.parse_args()
    evaluate(args.project_root, args.data_root, args.output)


if __name__ == "__main__":
    main()
