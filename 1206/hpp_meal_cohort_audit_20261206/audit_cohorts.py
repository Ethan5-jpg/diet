"""Audit sample selection, measurement quality and transport of the HPP meal model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HOME_1206 = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME_1206/"hpp_meal_transfer_diagnosis_20261206"))
import diagnose_transfer as replay
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEY = ["participant_id","cohort","research_stage"]
HOST = ["age_calendar_years","sex_code","bmi","hba1c"]
RAW_ORAL = "metaphlan_abundance_species_parquet"
Y = replay.Y
GUT_GAIN = replay.GUT_GAIN
QUALITY_RULE = {"single_connection":True,"minimum_qualified_cgm_days":7,
                "minimum_valid_point_fraction":.95,"no_conflict":True,"cadence_verified":True}


def table(path, columns, visits=True):
    df = pq.ParquetFile(path,pre_buffer=False).read(columns=columns,use_threads=False).to_pandas(ignore_metadata=True)
    if visits:
        df = df.loc[df.cohort.eq("10k") & df.research_stage.eq("00_00_visit")]
    df = df.loc[df.participant_id.notna()].copy()
    df["participant_id"] = pd.to_numeric(df.participant_id,errors="raise").astype("int64")
    return df


def frequency(s):
    return {str(k):int(v) for k,v in s.astype("string").fillna("missing").value_counts().items()}


def audit_selection(project, dataset, ids):
    path = project/"analysis/eligibility_registry_TRE_ONLY.parquet"
    cols = ["analysis_id","scope_eligible","diet_source_available","O_source_available","G_source_available",
            "outcome_available","base_eligible","first_exclusion_reason","age_sex_available_candidate"]
    e = table(path,KEY+cols)
    e = e.loc[e.participant_id.isin(ids)]
    selected = e.loc[e.analysis_id.eq("D_Glu")].set_index("participant_id",verify_integrity=True)
    if set(selected.index)!=set(ids):
        raise ValueError("Some outside participants have no W14 baseline entry")
    old_base = e.loc[e.base_eligible.eq(True),"participant_id"].nunique()
    raw = table(dataset/"oral_microbiome/oral_microbiome.parquet",KEY+["collection_date",RAW_ORAL])
    raw = raw.loc[raw.participant_id.isin(ids)]
    flags = ["site","identity_status","identity_ready_for_W13","available_QC_reason","available_technical_QC_pass",
             "eligible_for_primary_selection","selected_primary_sample"]
    qc = table(project/"analysis/shared/microbiome_sample_flags_TRE_ONLY.parquet",KEY+flags)
    oral = qc.loc[qc.site.eq("oral") & qc.participant_id.isin(ids)]
    stats = dict(first_exclusion_reason=frequency(selected.first_exclusion_reason),
                 original_frozen_base_modules_people_any=int(old_base),
                 w14_yes={k:int(selected[k].eq(True).sum()) for k in cols[1:] if k!="first_exclusion_reason"},
                 oral_indexed_people=int(raw.participant_id.nunique()),
                 oral_index_with_metaphlan_pointer_people=int(raw.loc[raw[RAW_ORAL].notna(),"participant_id"].nunique()),
                 oral_w13_candidates_people=int(oral.participant_id.nunique()),
                 oral_identity_pass_people=int(oral.loc[oral.identity_ready_for_W13.eq(True),"participant_id"].nunique()),
                 oral_technical_qc_pass_people=int(oral.loc[oral.available_technical_QC_pass.eq(True),"participant_id"].nunique()),
                 oral_eligible_people=int(oral.loc[oral.eligible_for_primary_selection.eq(True),"participant_id"].nunique()),
                 oral_selected_people=int(oral.loc[oral.selected_primary_sample.eq(True),"participant_id"].nunique()),
                 w13_oral_identity_rows=frequency(oral.identity_status),
                 w13_oral_technical_rows=frequency(oral.available_QC_reason))
    return stats


def quality_tables(project):
    qfields = ["connection_id","input_points","valid_unique_points","conflict_timestamps",
               "cadence_verified","device","qualified_days","qualified_food_common_days",
               "first_observed","source_prior_QC_loss_pct","selected_connection"]
    q = table(project/"data_qc/cgm_point_connection_QC.parquet",KEY+qfields)
    count = q.groupby("participant_id").connection_id.nunique()
    picked = q.loc[q.selected_connection.eq(True)].set_index("participant_id",verify_integrity=True).copy()
    picked["connections"] = count
    picked["valid_fraction"] = picked.valid_unique_points/picked.input_points
    picked["cgm_start"] = pd.to_datetime(picked.first_observed,utc=True).dt.tz_convert("Asia/Jerusalem").dt.tz_localize(None)
    picked["data_quality_pass"] = (picked.connections.eq(1) & picked.cadence_verified.eq(True) &
                                    picked.qualified_days.ge(QUALITY_RULE["minimum_qualified_cgm_days"]) &
                                    picked.valid_fraction.ge(QUALITY_RULE["minimum_valid_point_fraction"]) &
                                    picked.conflict_timestamps.eq(0))
    shared = project/"analysis/shared"
    diet = table(shared/"food_daily_TRE_ONLY.parquet",KEY+["date","energy_eligible","fiber_eligible"])
    cgm = table(shared/"cgm_daily_TRE_ONLY.parquet",KEY+["date","cgm_day_eligible"])
    keys = KEY+["date"]
    joint = diet.loc[diet.energy_eligible.eq(True)&diet.fiber_eligible.eq(True),keys].merge(
        cgm.loc[cgm.cgm_day_eligible.eq(True),keys],on=keys,validate="one_to_one")
    picked["fiber_cgm_days"] = joint.groupby("participant_id").size().reindex(picked.index).fillna(0)
    return picked


def numeric(x, how="median"):
    data = pd.to_numeric(x,errors="coerce").dropna()
    return None if data.empty else float(data.median() if how=="median" else data.mean())


def profile(d, quality):
    person = d.groupby("participant_id",sort=True)
    variety = person[HOST+["carb","fiber_density","baseline_glucose",Y]].mean()
    trace = quality.reindex(variety.index)
    single = trace.loc[trace.connections.eq(1)]
    result = dict(
        people=len(variety),families=int(d.split_unit_id.nunique()),meals=len(d),
        meals_per_person_median=numeric(person.size()),
        single_cgm_connections=len(single),quality_pass=int(trace.data_quality_pass.eq(True).sum()),
        qualified_days_median=numeric(single.qualified_days),
        valid_points_pct_median=numeric(100*single.valid_fraction),
        source_prior_cgm_loss_pct_median=numeric(single.source_prior_QC_loss_pct),
        source_prior_cgm_loss_people=int(single.source_prior_QC_loss_pct.notna().sum()),
        single_connections_with_conflicts=int(single.conflict_timestamps.gt(0).sum()),
        fiber_CGM_common_days_median=numeric(trace.fiber_cgm_days),
        devices=frequency(single.device),
        missing_hba1c=int(variety.hba1c.isna().sum()),missing_bmi=int(variety.bmi.isna().sum()),
        marginal_means={k:numeric(variety[k],"mean") for k in ("age_calendar_years","sex_code","bmi","carb",
                                                            "fiber_density","baseline_glucose",Y)})
    return result


def coupled_quality(d, p, meta):
    flags = d.participant_id.map(meta.data_quality_pass).fillna(False).to_numpy(bool)
    n = int(d.loc[flags,"participant_id"].nunique())
    if n<30:
        return dict(people=n,insufficient_support=True)
    return replay.score(d.loc[flags].reset_index(drop=True),p[flags])


def same_device_quarter(late, late_p, outside, outside_p, qual):
    # Stratify using only device and calendar metadata, with no outcome-based matching.
    def strata(frame):
        q = qual.reindex(frame.participant_id.drop_duplicates().to_numpy())
        q = q.loc[q.data_quality_pass.eq(True) & q.device.notna() & q.cgm_start.notna()].copy()
        q["stratum"] = q.cgm_start.dt.to_period("Q").astype(str)+"|"+q.device.astype(str)
        return q.stratum
    a,b = strata(late),strata(outside)
    counts = pd.concat([a.value_counts(),b.value_counts()],axis=1).fillna(0)
    keep = counts.ge(10).all(axis=1)
    if not keep.any():
        return {"common_strata":0}
    use = counts.loc[keep]
    shared = use.min(axis=1)

    def reweighted(frame,pred,membership,denom):
        per_person = frame.participant_id.map(membership)
        take = per_person.isin(use.index).to_numpy()
        d = frame.loc[take]
        weights = per_person.loc[take].map(shared/denom).to_numpy(float)
        weights /= d.groupby("participant_id").participant_id.transform("size").to_numpy(float)
        y = d[Y].to_numpy(float)
        p = pred[take]
        errors = (y[:,None]-p)**2
        total = weights@((y-np.average(y,weights=weights))**2)
        return dict(people=int(d.participant_id.nunique()),families=int(d.split_unit_id.nunique()),
                    gain_pp=float(100*(weights@(errors[:,0]-errors[:,1]))/total),
                    baseline_mean_error_mgdl=float(np.average(y-p[:,0],weights=weights)),
                    observed_mean_mgdl=float(np.average(y,weights=weights)),
                    baseline_mean_mgdl=float(np.average(p[:,0],weights=weights)))
    return dict(common_strata=len(use),date_device_bins={k:[int(x) for x in row] for k,row in use.iterrows()},
                old_late=reweighted(late,late_p,a,use.iloc[:,0]),
                outside_same_period=reweighted(outside,outside_p,b,use.iloc[:,1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("discovery","outside-scratch","project","dataset","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    lock_path = replay.OUTSIDE/"frozen_prediction_receipt.json"
    lock = json.loads(lock_path.read_text())
    if replay.digest(args.discovery)!=lock["discovery_sha256"] or replay.digest(replay.PREVIOUS/"compare_meals.py")!=replay.CODE_SHA:
        raise ValueError("Discovery or model version changed")
    old_report = json.loads((HOME_1206/"hpp_meal_transfer_diagnosis_20261206/transfer_diagnosis_aggregate.json").read_text())
    for filename,key in (("labels.parquet","labels"),("features.parquet","features"),("frozen_predictions.parquet","frozen_predictions")):
        if replay.digest(args.outside_scratch/filename)!=lock[key+"_sha256"]:
            raise ValueError("Outside cohort source changed: "+filename)
    d = pd.read_parquet(args.discovery,columns=replay.INPUTS+[Y,"day","cv_fold"])
    private = args.outside_scratch
    ext = pd.read_parquet(private/"features.parquet",columns=["meal_row"]+replay.INPUTS)
    labels = pd.read_parquet(private/"labels.parquet",columns=replay.ID+[Y])
    fp = pd.read_parquet(private/"frozen_predictions.parquet",columns=replay.ID+replay.METHOD_COLUMNS)
    pd.testing.assert_frame_equal(ext[replay.ID],labels[replay.ID])
    pd.testing.assert_frame_equal(ext[replay.ID],fp[replay.ID])
    ext[Y] = labels[Y]
    assert not set(ext.participant_id)&set(d.participant_id)
    (tr,te), = replay.original.partitions(d,"later_calendar")
    train, late = d.loc[tr].reset_index(drop=True),d.loc[te].reset_index(drop=True)
    boundary = late.day.min()
    split = dict(earlier_train=int(train.participant_id.nunique()),held_out_later=int(late.participant_id.nunique()),
                 crossing_boundary=int(d.loc[~(tr|te),"participant_id"].nunique()),cutoff=str(boundary),
                 early_last_day=str(train.day.max()))
    eligible = audit_selection(args.project,args.dataset,ext.participant_id.unique())
    qt = quality_tables(args.project)
    overlap_time = replay.matched_later_mask(ext,args.project,boundary)
    groups = dict(early_train=train,original_late=late,outside=ext,outside_same_period=ext.loc[overlap_time])
    profiles = {k:profile(v,qt) for k,v in groups.items()}
    pold,pnew = np.split(replay.earlier_predictions(train,pd.concat([late[replay.INPUTS],ext[replay.INPUTS]],ignore_index=True)),[len(late)])
    pfull = fp[replay.METHOD_COLUMNS].to_numpy(float)
    replay.same_metrics(replay.score(late,pold)["scores"],old_report["runs"]["earlier_train_later_discovery"]["scores"])
    replay.same_metrics(replay.score(ext,pfull)["scores"],old_report["runs"]["full_discovery_train_outside"]["scores"])
    replay.same_metrics(replay.score(ext,pnew)["scores"],old_report["runs"]["earlier_train_outside"]["scores"])
    quality = dict(original_late_early_model=coupled_quality(late,pold,qt),
                   outside_early_model=coupled_quality(ext,pnew,qt),
                   outside_full_model=coupled_quality(ext,pfull,qt),
                   outside_same_period_early_model=coupled_quality(ext.loc[overlap_time],pnew[overlap_time],qt))
    standard = same_device_quarter(late,pold,ext.loc[overlap_time],pnew[overlap_time],qt)
    old_q = json.loads((replay.PREVIOUS/"meal_data_audit.json").read_text())
    new_q = json.loads((replay.OUTSIDE/"cohort_audit.json").read_text())
    meal_retention = {name:dict(qualified_isolated=doc["meal_quality"]["isolated_complete_meals"], retained=doc["meals"],
                                retained_pct=100*doc["meals"]/doc["meal_quality"]["isolated_complete_meals"])
                      for name,doc in [("discovery_all",old_q),("outside",new_q)]}
    result = dict(split=split,selection=eligible,profiles=profiles,meal_retention=meal_retention,
                  quality_rule=QUALITY_RULE,quality_restricted_scores=quality,
                  calendar_device_standardization=standard,prior_scores_reproduced=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("CALENDAR_SPLIT",split,flush=True)
    print("OUTSIDE_SELECTION",eligible,flush=True)
    for k,v in profiles.items():
        print("QA_PROFILE",k,v,flush=True)
    print("MEAL_RETENTION",meal_retention,flush=True)
    for k,v in quality.items():
        if "scores" in v:
            row = v["scores"]["delta_r2_pp"][GUT_GAIN]
            print("QA_SCORE",k,v["people"],round(row["point"],4),[round(x,4) for x in row["ci"]],flush=True)
        else:
            print("QA_SCORE",k,v,flush=True)
    print("DATE_DEVICE_STANDARDIZED",standard,flush=True)
    print("HPP_COHORT_AUDIT_COMPLETE",flush=True)


if __name__=="__main__":
    main()
