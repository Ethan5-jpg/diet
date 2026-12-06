"""Verify mounted oral function tables and the device overlap of frozen meal cohorts."""

import argparse
import json
from pathlib import Path
import sys
from urllib.parse import unquote,urlsplit

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
LAG = HERE.parent/"hpp_meal_lagged_food_20261206"
sys.path.insert(0,str(LAG))
import prepare_sources as history
from audit_shift import device_for_trace
from prepare_reserved import LOCK, project

PID,FAMILY,DAY,Y = history.PID,history.FAMILY,history.DAY,history.Y
prior,main_effect = history.prior,history.main_effect
KEY = prior.KEY
META = KEY+["array_index","collection_date"]
POINTERS = {
    "abundance":"humann_aggregated_pathway_abundance_pathway_level_arrow",
    "coverage":"humann_aggregated_pathway_coverage_pathway_level_arrow",
}
BAD = {"","undefined","none","null","nan","na","n/a","unknown","<na>"}
HISTORY_SHA = "bda5c79867999833ab5099ba1d73152df27fddc4bcef32ade28dbcb4b49412b5"


def source_check():
    main_effect.assert_sources()
    if prior.digest(LAG/"prepare_sources.py")!=HISTORY_SHA:
        raise ValueError("Frozen meal cohort constructor changed")


def local_path(root, pointer):
    u = urlsplit(pointer)
    if u.scheme not in ("","file") or u.netloc not in ("","localhost") or u.query or u.fragment:
        raise ValueError("Function table is not referenced by a local pointer")
    path = Path(unquote(u.path))
    if ".." in path.parts:
        raise ValueError("Unexpected relative path in the mounted data pointer")
    oral = root/"oral_microbiome"
    candidates = [path] if path.is_absolute() else [oral/path,root/path]
    for marker,anchor in (("oral_microbiome",root),("aggregated",oral)):
        if marker in path.parts:
            candidates.append(anchor.joinpath(*path.parts[path.parts.index(marker):]))
    found = {q.resolve():None for q in candidates if q.is_file() and oral.resolve() in q.resolve().parents}
    if len(found)!=1:
        raise ValueError("A unique mounted oral function table was not found")
    return next(iter(found))


def source_rows(dataset,project,people):
    registry = project/"analysis/shared/sample_registry_TRE_ONLY.parquet"
    lock = json.loads((project/"config/w13_sample_selection_lock.json").read_bytes())
    if prior.digest(registry)!=lock["sample_registry_sha256"]:
        raise ValueError("W13 sample registry fingerprint changed")
    path = dataset/"oral_microbiome/oral_microbiome.parquet"
    groups = pd.read_parquet(registry,filters=[("site","=","oral")],columns=KEY+["sample_lock_status",
                          "primary_index_source_path","primary_index_source_sha256","linked_index_row_ordinal"])
    joined = people[KEY].merge(groups,on=KEY,how="left",validate="one_to_one")
    if not (joined.sample_lock_status.eq(LOCK).all()
            and joined.primary_index_source_sha256.eq(prior.digest(path)).all()
            and joined.primary_index_source_path.map(lambda p:Path(p).resolve()==path.resolve()).all()):
        raise ValueError("A W13 oral selection does not match the source index")
    cols = META+list(POINTERS.values())+["raw_read_count","metaphlan4_aligned_read_count"]
    raw = pq.read_table(path,columns=cols).to_pandas(ignore_metadata=True)
    ordinal = joined.linked_index_row_ordinal.to_numpy(float)
    if not np.isfinite(ordinal).all() or not np.array_equal(ordinal,np.floor(ordinal)) or (
        (ordinal<1)|(ordinal>len(raw))).any():
        raise ValueError("The selected oral source ordinals are invalid")
    selected = raw.iloc[ordinal.astype(int)-1].reset_index(drop=True)
    for field in KEY:
        np.testing.assert_array_equal(selected[field].astype(str),people[field].astype(str))
    return selected,raw


def function_matrix(path,expected):
    fields = set(META)
    special = {"UNMAPPED","UNINTEGRATED"}
    with pa.memory_map(str(path),"r") as stream:
        reader = ipc.open_file(stream)
        arr = reader.read_all()
    names = sorted(f.name for f in arr.schema if f.name not in fields and (pa.types.is_floating(f.type)
                   or pa.types.is_integer(f.type)) and f.name.split(":",1)[0].strip().upper() not in special)
    check = arr.select(META).to_pandas(ignore_metadata=True)
    check = check.assign(position=np.arange(len(check)))
    labels = [PID,"cohort","array_index"]
    check["col_day"] = pd.to_datetime(check.collection_date,errors="raise",utc=True).dt.date
    e = expected[META].copy().assign(col_day=pd.to_datetime(expected.collection_date,errors="raise",utc=True).dt.date)
    key = labels+["col_day"]
    if e[key].isna().any().any() or e.duplicated(key).any():
        raise ValueError("A locked oral function record lacks unambiguous metadata")
    slots = e.drop(columns="collection_date").merge(check.drop(columns="collection_date"),
                   on=key,how="left",validate="one_to_one",suffixes=("_index","_arrow"))
    stage = slots.research_stage_arrow.fillna("").astype(str).str.strip().str.lower()
    found = stage.isin(BAD)|stage.eq(slots.research_stage_index.astype(str))
    if not found.all() or slots.position.isna().any():
        raise ValueError("Oral function metadata do not match the locked oral sample")
    values = arr.select(names).take(pa.array(slots.position.astype(int))).to_pandas(ignore_metadata=True).to_numpy(float)
    if np.isinf(values).any() or (values[np.isfinite(values)]<0).any():
        raise ValueError("Non-null function abundance or coverage is invalid")
    return values,names


def load_function(root,project,people):
    selected,raw = source_rows(root,project,people)
    blocks,labels,hashes = {},{},{}
    for name,column in POINTERS.items():
        values = raw[column].dropna().astype(str).str.strip().unique()
        if len(values)!=1:
            raise ValueError("There is no unique official pathway aggregate pointer")
        path = local_path(root,values[0])
        blocks[name],labels[name] = function_matrix(path,selected)
        hashes[name] = prior.digest(path)
    if labels["abundance"]!=labels["coverage"] or not np.array_equal(
            np.isnan(blocks["abundance"]),np.isnan(blocks["coverage"])):
        raise ValueError("Oral abundance and coverage features or report masks differ")
    if (blocks["coverage"][np.isfinite(blocks["coverage"])]>1+1e-8).any():
        raise ValueError("Oral pathway coverage has unexpected values")
    positive = np.any(blocks["abundance"]>0,axis=1)
    tech = selected[["raw_read_count","metaphlan4_aligned_read_count"]].to_numpy(float)
    if np.isinf(tech).any() or (tech[np.isfinite(tech)]<0).any():
        raise ValueError("Invalid historical sequencing depth")
    return blocks,positive,tech,labels["abundance"],hashes


def sensors(args,d):
    traces = [PID,"trace_start_day","trace_end_day"]
    historic = d.role.ne("w20").to_numpy(bool)
    original = pd.read_parquet(args.cache,columns=traces)
    identity = original.iloc[d.loc[historic,"meal_row"].astype(int).to_numpy()].copy()
    np.testing.assert_array_equal(identity[PID],d.loc[historic,PID])
    device,_ = device_for_trace(args.project,identity)
    result = d.device.astype("string").copy()
    result.loc[historic] = device.to_numpy()
    if result.isna().any() or result.eq("unmatched").any():
        raise ValueError("A frozen meal CGM device could not be reproduced")
    first = d.groupby(PID)[DAY].transform("min")
    frame = d[[PID,FAMILY,DAY,"role"]].assign(device=result,quarter=first.dt.to_period("Q").astype(str))
    return frame


def novel_family_count(root,d):
    key = root/"collaborator_handoff_20261102_v1/inputs/discovery_v2/roles_v2_full_TRE_ONLY.parquet"
    expected = json.loads((root/"config/w20_simplified_20261101_v2/active_execution.json").read_bytes())
    if prior.digest(key)!=expected["roles_sha256"]:
        raise ValueError("Registered family roles changed")
    reserved = pd.read_parquet(key,columns=[PID,FAMILY,"final_role"])
    reserved = reserved.loc[reserved.final_role.eq("confirmation_reserved")]
    old_meal = set(d.loc[d.role.eq("w20"),FAMILY])
    src = root/"analysis/shared/food_cgm_common_daily_TRE_ONLY.parquet"
    paired = project(src,KEY+["energy_eligible","fiber_eligible","cgm_day_eligible","point_qc_verified"],reserved[PID])
    m = paired.energy_eligible & paired.fiber_eligible & paired.cgm_day_eligible & paired.point_qc_verified
    day_count = paired.loc[m].groupby(PID).size()
    day_fam = set(reserved.loc[reserved[PID].map(day_count).ge(3),FAMILY])
    unused = reserved.loc[~reserved[FAMILY].isin(old_meal|day_fam)]
    return dict(reserved_families=int(reserved[FAMILY].nunique()),original_meal_families=len(old_meal),
                whole_day_screen_families=len(day_fam),outside_both_people=int(unused[PID].nunique()),
                outside_both_families=int(unused[FAMILY].nunique()))


def prepare(args):
    d,_,_,receipt = history.combined_inputs(args)
    people = main_effect.get_people(d)
    blocks,available,technical,names,fingerprints = load_function(args.dataset,args.project,people)
    lookup = pd.Index(people[PID]).get_indexer(d[PID])
    sample = sensors(args,d)
    f = sample.assign(function_available=available[lookup])
    desc = f.groupby(["role","device"]).agg(people=(PID,"nunique"),families=(FAMILY,"nunique"),meals=(DAY,"size"))
    counts = f.loc[f.function_available].groupby(["role","device"]).agg(
        function_people=(PID,"nunique"),function_families=(FAMILY,"nunique"),function_meals=(DAY,"size"))
    gut = args.dataset/"gut_microbiome/gut_microbiome.parquet"
    fields = pq.ParquetFile(gut).schema_arrow.names
    candidate = [name for name in fields if any(k in name.lower() for k in ("humann","pathway","metacyc","gene_famil"))]
    matrix = args.work/"oral_pathways_TRE_ONLY.npz"
    np.savez_compressed(matrix,pid=people[PID].to_numpy(np.int64),available=available,
                        abundance=blocks["abundance"],coverage=blocks["coverage"],technical=technical,
                        fields=np.asarray(names,dtype=str))
    indices = args.work/"meal_devices_TRE_ONLY.parquet"
    f.to_parquet(indices,index=False)
    report = dict(oral_pathway_columns=len(names),oral_usable_people=int(available.sum()),
                  fields_in_gut_index=candidate,available_people_total=len(people),
                  data_source_sha256=fingerprints,device_by_role=desc.join(counts).fillna(0).astype(int).reset_index().to_dict("records"),
                  candidate_fresh_inventory=novel_family_count(args.project,d),
                  technical_fields=["raw_read_count","metaphlan4_aligned_read_count"])
    prior.write_json(args.output,report)
    prior.write_json(args.work/"function_lock.json",dict(
        matrix_sha256=prior.digest(matrix),identity_sha256=prior.digest(indices),
        meal_cache_sha256=prior.digest(args.cache),w20_features_sha256=receipt["feature_sha256"],
        source_code_sha256=prior.digest(Path(__file__)),source_report_sha256=prior.digest(args.output),
        validation_outcomes_read=False,**report))
    print("FUNCTION_INPUTS_VERIFIED",len(people),int(available.sum()),len(names),flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","project","cache","features","validated","discovery-context","work","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args = p.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]) or args.output.exists():
        p.error("Use a private run directory and a new aggregate output")
    args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
    source_check()
    prepare(args)


if __name__=="__main__":
    run()
