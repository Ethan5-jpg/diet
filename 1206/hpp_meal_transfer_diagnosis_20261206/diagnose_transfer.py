"""Replay the original calendar fit and diagnose loss of postmeal prediction gain."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for env_name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env_name] = "1"
sys.dont_write_bytecode = True
HOME_1206 = Path(__file__).resolve().parents[1]
PREVIOUS = HOME_1206/"hpp_meal_partition_20261206"
OUTSIDE = HOME_1206/"hpp_meal_outside_roster_20261206"
sys.path.insert(0,str(PREVIOUS))
import compare_meals as original
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

Y = "net_mean"
ID = ["meal_row","participant_id","split_unit_id"]
METHOD_COLUMNS = ["postmeal_"+name for name in original.METHODS]
INPUTS = ["participant_id","split_unit_id"]+original.HOST+original.MEAL+original.TAXA+["baseline_glucose","pre_slope_per_min"]
GUT_GAIN = "stool_main_minus_base"
CODE_SHA = "3858e6d0cdd4d914106d5478bfe773d7136ecb2c0b74d6975447728f30e25f48"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same_metrics(new, old):
    for metric in ("r2","mae_mgdl"):
        np.testing.assert_allclose(list(new[metric].values()),list(old[metric].values()),rtol=0,atol=1e-9)
    for key,item in new["delta_r2_pp"].items():
        np.testing.assert_allclose([item["point"],*item["ci"]],
                                   [old["delta_r2_pp"][key]["point"],*old["delta_r2_pp"][key]["ci"]],
                                   rtol=0,atol=1e-8)


def error_components(d, predictions):
    w = 1/d.groupby("participant_id").participant_id.transform("size").to_numpy(float)
    y = d[Y].to_numpy(float)
    residual = y-predictions[:,0]
    correction = predictions[:,1]-predictions[:,0]
    tss = float(w@((y-np.average(y,weights=w))**2))
    alignment = 2*np.sum(w*residual*correction)
    penalty = np.sum(w*correction**2)
    mean_component = 2*w.sum()*np.average(residual,weights=w)*np.average(correction,weights=w)
    return dict(residual_alignment_pp=float(100*alignment/tss),correction_penalty_pp=float(100*penalty/tss),
                overall_mean_component_pp=float(100*mean_component/tss),
                centered_alignment_pp=float(100*(alignment-mean_component)/tss),
                mean_baseline_error_mgdl=float(np.average(residual,weights=w)),
                mean_stool_correction_mgdl=float(np.average(correction,weights=w)))


def score(d, predictions):
    result = original.measure(d,predictions,d[Y].to_numpy(float))
    pieces = error_components(d,predictions)
    np.testing.assert_allclose(
        pieces["residual_alignment_pp"]-pieces["correction_penalty_pp"],
        result["delta_r2_pp"][GUT_GAIN]["point"],rtol=0,atol=1e-10)
    return dict(people=int(d.participant_id.nunique()),families=int(d.split_unit_id.nunique()),
                meals=len(d),scores=result,components=pieces)


def earlier_predictions(train, test):
    # The early model's training rows are identical for both test cohorts.
    stack = pd.concat([train[INPUTS+[Y]],test[INPUTS].assign(net_mean=np.nan)],ignore_index=True)
    mask = np.arange(len(stack))<len(train)
    if not stack.loc[~mask,Y].isna().all():
        raise ValueError("Test target was present during earlier model fitting")
    return original.predict(stack,"postmeal",mask,~mask)


def matched_later_mask(test, project_root, cutoff):
    path = project_root/"data_qc/cgm_point_connection_QC.parquet"
    columns = ["participant_id","research_stage","cohort","first_observed"]
    source = pq.ParquetFile(path,pre_buffer=False).read(columns=columns,use_threads=False).to_pandas(ignore_metadata=True)
    source = source.loc[source.cohort.eq("10k") & source.research_stage.eq("00_00_visit")].copy()
    source["participant_id"] = pd.to_numeric(source.participant_id,errors="raise").astype("int64")
    dt = pd.to_datetime(source.first_observed,utc=True).dt.tz_convert("Asia/Jerusalem").dt.tz_localize(None).dt.normalize()
    per_person = source.assign(start_day=dt).groupby("participant_id").start_day.min()
    earliest = test.participant_id.map(per_person)
    if earliest.isna().any():
        raise ValueError("Missing new-cohort CGM timestamps")
    first_held = earliest.groupby(test.split_unit_id).transform("min")
    return first_held.ge(cutoff).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("discovery","outside-scratch","project-root","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    receipt_path = OUTSIDE/"frozen_prediction_receipt.json"
    lock = json.loads(receipt_path.read_text())
    old = json.loads((PREVIOUS/"meal_comparison_aggregate.json").read_text())["comparisons"]["later_calendar"]
    new = json.loads((OUTSIDE/"outside_roster_aggregate.json").read_text())
    if digest(PREVIOUS/"compare_meals.py")!=CODE_SHA or digest(args.discovery)!=lock["discovery_sha256"]:
        raise ValueError("Frozen discovery source changed")
    scratch = args.outside_scratch
    for file,key in [("features.parquet","features"),("labels.parquet","labels"),("frozen_predictions.parquet","frozen_predictions")]:
        if digest(scratch/file)!=lock[key+"_sha256"]:
            raise ValueError("Outside score source changed: "+file)
    if digest(receipt_path)!=new["receipt_sha256"]:
        raise ValueError("Outside aggregate refers to a different lock")
    d = pd.read_parquet(args.discovery,columns=INPUTS+[Y,"day","cv_fold","final_role"])
    feat = pd.read_parquet(scratch/"features.parquet",columns=["meal_row"]+INPUTS)
    labels = pd.read_parquet(scratch/"labels.parquet",columns=ID+[Y])
    frozen = pd.read_parquet(scratch/"frozen_predictions.parquet",columns=ID+METHOD_COLUMNS)
    pd.testing.assert_frame_equal(feat[ID],labels[ID])
    pd.testing.assert_frame_equal(feat[ID],frozen[ID])
    (train_mask,late_mask), = original.partitions(d,"later_calendar")
    early, late = d.loc[train_mask].reset_index(drop=True),d.loc[late_mask].reset_index(drop=True)
    if set(d.participant_id)&set(feat.participant_id) or set(early.split_unit_id)&set(late.split_unit_id):
        raise ValueError("Validation participants or households crossed training")
    before_first_test = pd.Timestamp(old["folds"][0]["first_test_day"])
    if late.day.min()!=before_first_test or early.participant_id.nunique()!=old["folds"][0]["train_people"]:
        raise ValueError("Original cutoff or training membership changed")
    a,b = np.split(earlier_predictions(early,pd.concat([late[INPUTS],feat[INPUTS]],ignore_index=True)),[len(late)])
    outside = feat.assign(net_mean=labels[Y].to_numpy())
    full = frozen[METHOD_COLUMNS].to_numpy(float)
    apples = {"earlier_train_later_discovery":score(late,a),
              "earlier_train_outside":score(outside,b),
              "full_discovery_train_outside":score(outside,full)}
    same_metrics(apples["earlier_train_later_discovery"]["scores"],old["outcomes"]["postmeal"]["meal_level"])
    same_metrics(apples["full_discovery_train_outside"]["scores"],new["cohorts"]["all"]["outcomes"]["postmeal"]["meal_level"])
    temporal = matched_later_mask(outside,args.project_root,before_first_test)
    later_outside = int(outside.loc[temporal,"participant_id"].nunique())
    if later_outside>=100:
        cohort = outside.loc[temporal].reset_index(drop=True)
        apples["earlier_train_outside_same_period"] = score(cohort,b[temporal])
        apples["full_discovery_train_outside_same_period"] = score(cohort,full[temporal])
    result = dict(
        early_train=dict(people=int(early.participant_id.nunique()),families=int(early.split_unit_id.nunique()),meals=len(early)),
        full_train=dict(people=int(d.participant_id.nunique()),families=int(d.split_unit_id.nunique()),meals=len(d)),
        archive_scores_reproduced=True, later_date=str(before_first_test), date_matched_test_people=later_outside,
        runs=apples)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print("TRANSFER_REPLAY_EXACT",result["early_train"],result["full_train"],later_outside,flush=True)
    for name,row in apples.items():
        gain = row["scores"]["delta_r2_pp"][GUT_GAIN]
        print(name,row["people"],row["families"],round(row["scores"]["r2"]["clinical_diet"],6),
              [round(gain["point"],4),*[round(v,4) for v in gain["ci"]]],
              [round(v,4) for v in row["components"].values()],flush=True)
    print("HPP_TRANSFER_DIAGNOSIS_COMPLETE",flush=True)


if __name__=="__main__":
    main()
