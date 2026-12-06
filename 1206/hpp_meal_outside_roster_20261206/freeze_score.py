"""Freeze discovery-only HPP meal predictions before scoring outside-roster outcomes."""
import argparse
import json
import os
from pathlib import Path
import sys

for env_var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env_var] = "1"
sys.dont_write_bytecode = True
THIS = Path(__file__).resolve()
PREVIOUS = THIS.parents[1]/"hpp_meal_partition_20261206"
sys.path.insert(0,str(PREVIOUS))
import compare_meals as previous
from prepare_validation import IDENTITY, OUTCOMES, digest, save_json
import numpy as np
import pandas as pd

DISCOVERY_SHA256 = "823ba536c80de297ee6914ba35310ca79a820154f57eb27c5d076c3a6b47ab97"
METHOD_HASH = "3858e6d0cdd4d914106d5478bfe773d7136ecb2c0b74d6975447728f30e25f48"
MEAL_BUILD_HASH = "1d3850d38ef2aabd01b36c876fc7e7d2bf5cd79eec3cdf1a370ef6a4cb0ddd97"
MODEL_COLUMNS = list(dict.fromkeys(["participant_id","split_unit_id"]+previous.HOST+previous.MEAL+previous.TAXA))
PRIMARY = {"outcome":"postmeal","scale":"meal_level","contrast":"stool_main_minus_base"}


def source_hashes():
    files = [THIS,THIS.with_name("prepare_validation.py"),PREVIOUS/"compare_meals.py",PREVIOUS/"prepare_meals.py"]
    actual = {path.name:digest(path) for path in files}
    if actual["compare_meals.py"]!=METHOD_HASH or actual["prepare_meals.py"]!=MEAL_BUILD_HASH:
        raise ValueError("Previous discovery model or meal source changed")
    return actual


def case_predictions(train, path, ids, name):
    columns = MODEL_COLUMNS.copy()
    target = previous.OUTCOMES[name]
    if name=="postmeal":
        columns += ["baseline_glucose","pre_slope_per_min"]
    test = pd.read_parquet(path,columns=["meal_row"]+columns)
    pd.testing.assert_frame_equal(test[IDENTITY],ids)
    fit_frame = train[columns+[target]]
    test[target] = np.nan
    model_frame = pd.concat([fit_frame,test[columns+[target]]],axis=0,ignore_index=True)
    fitted = np.arange(len(model_frame))<len(train)
    # Test outcomes are absent from the fit frame for both endpoints.
    if not model_frame.loc[~fitted,target].isna().all():
        raise ValueError("Test target appeared during freezing")
    result = previous.predict(model_frame,name,fitted,~fitted)
    if len(result)!=len(ids) or not np.isfinite(result).all():
        raise ValueError("Frozen predictions are incomplete")
    return pd.DataFrame(result,columns=[f"{name}_{key}" for key in previous.METHODS])


def freeze(args):
    features = args.scratch/"features.parquet"
    prediction = args.scratch/"frozen_predictions.parquet"
    if prediction.exists() or args.receipt.exists():
        raise FileExistsError("Prediction lock already exists")
    audit = json.loads(args.audit.read_text())
    files = source_hashes()
    if digest(args.discovery)!=DISCOVERY_SHA256:
        raise ValueError("Discovery training cache changed")
    if digest(features)!=audit["private_sha256"]["features"]:
        raise ValueError("Test feature cache changed")
    train_cols = MODEL_COLUMNS + OUTCOMES + ["pre_slope_per_min","final_role"]
    train = pd.read_parquet(args.discovery,columns=train_cols)
    ids = pd.read_parquet(features,columns=IDENTITY)
    if not train.final_role.eq("discovery").all() or train.participant_id.nunique()!=3779 or len(train)!=75399:
        raise ValueError("Archived discovery population changed")
    if set(train.participant_id) & set(ids.participant_id):
        raise ValueError("A scoring participant appeared during model development")
    if ids.meal_row.duplicated().any() or ids.groupby("participant_id").split_unit_id.nunique().ne(1).any():
        raise ValueError("Scoring identities are inconsistent")
    if ids.participant_id.nunique()!=audit["people"] or len(ids)!=audit["meals"]:
        raise ValueError("Scoring population differs from the locked audit")
    by_outcome = [case_predictions(train,features,ids,name) for name in previous.OUTCOMES]
    pd.concat([ids,*by_outcome],axis=1).to_parquet(prediction,index=False)
    receipt = dict(
        primary=PRIMARY, model_training="all archived discovery meals",
        source_sha256=files, discovery_sha256=DISCOVERY_SHA256, cohort_audit_sha256=digest(args.audit),
        features_sha256=audit["private_sha256"]["features"], labels_sha256=audit["private_sha256"]["labels"],
        frozen_predictions_sha256=digest(prediction), frozen_before_scoring=True,
        train_people=int(train.participant_id.nunique()),train_meals=len(train),
        test_people=int(ids.participant_id.nunique()),test_meals=len(ids),test_families=int(ids.split_unit_id.nunique()),
    )
    save_json(args.receipt,receipt)
    print("OUTSIDE_PREDICTIONS_FROZEN",receipt["test_people"],receipt["test_meals"],
          receipt["frozen_predictions_sha256"],flush=True)


def test_metrics(d, pp):
    pop = dict(people=int(d.participant_id.nunique()),meals=len(d),families=int(d.split_unit_id.nunique()))
    out = {}
    for name,k in previous.OUTCOMES.items():
        columns = [f"{name}_{key}" for key in previous.METHODS]
        y = d[k].to_numpy(float)
        pred = pp[columns].to_numpy(float)
        if not np.isfinite(y).all() or not np.isfinite(pred).all():
            raise ValueError("Evaluation has missing outcomes or predictions")
        mean = pd.DataFrame(np.column_stack([y,pred])).assign(
            participant_id=d.participant_id.to_numpy(),split_unit_id=d.split_unit_id.to_numpy()).groupby(
                ["participant_id","split_unit_id"],as_index=False).mean()
        centered_y = previous.centered(y[:,None],d.participant_id)[:,0]
        centered_p = previous.centered(pred,d.participant_id)
        out[name] = dict(
            meal_level=previous.measure(d,pred,y),
            within_person=previous.measure(d,centered_p,centered_y),
            participant_mean=previous.measure(mean,mean[[1,2,3]].to_numpy(),mean[0].to_numpy()),
        )
        delta = out[name]["within_person"]["delta_r2_pp"]["stool_main_minus_base"]["point"]
        if abs(delta)>1e-8:
            raise ValueError("Static stool main effect changed within-person predictions")
    return dict(**pop,outcomes=out)


def score(args):
    lock = json.loads(args.receipt.read_text())
    prediction = args.scratch/"frozen_predictions.parquet"
    features = args.scratch/"features.parquet"
    labels = args.scratch/"labels.parquet"
    if not lock["frozen_before_scoring"] or lock["primary"]!=PRIMARY or lock["source_sha256"]!=source_hashes():
        raise ValueError("Prediction lock is invalid")
    for name,path in [("cohort_audit",args.audit),("frozen_predictions",prediction),
                      ("features",features),("labels",labels)]:
        if digest(path)!=lock[name+"_sha256"]:
            raise ValueError("Scoring artifact changed: "+name)
    d = pd.read_parquet(labels,columns=IDENTITY+OUTCOMES)
    pp = pd.read_parquet(prediction)
    status = pd.read_parquet(features,columns=IDENTITY+["hba1c","known_prior_stool"])
    pd.testing.assert_frame_equal(d[IDENTITY],pp[IDENTITY])
    pd.testing.assert_frame_equal(d[IDENTITY],status[IDENTITY])
    print("OUTSIDE_SCORE_START",lock["test_people"],flush=True)
    cohorts = {"all":test_metrics(d,pp)}
    sensitivities = {}
    for name,include in [("hba1c_available",status.hba1c.notna()),
                         ("stool_before_cgm",status.known_prior_stool.eq(True))]:
        n = int(d.loc[include,"participant_id"].nunique())
        sensitivities[name] = {"eligible_people":n}
        if n>=previous.MIN_BEFORE:
            cohorts[name] = test_metrics(d.loc[include].reset_index(drop=True),pp.loc[include].reset_index(drop=True))
    result = dict(primary=PRIMARY,receipt_sha256=digest(args.receipt),
                  history="Outside this model's roster and known family links; complete older outcome usage unverified",
                  cohorts=cohorts,sensitivities=sensitivities)
    save_json(args.output,result)
    print("OUTSIDE_SCORE_COMPLETE",cohorts["all"]["people"],cohorts["all"]["meals"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["freeze","score"],required=True)
    for name in ("scratch","discovery","audit","receipt","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    if args.stage=="freeze":
        freeze(args)
    else:
        if args.output.exists():
            raise FileExistsError("An output already exists for these frozen predictions")
        score(args)


if __name__=="__main__":
    main()
