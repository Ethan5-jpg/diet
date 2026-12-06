"""Reconstruct audited premeal and 0–120 min CGM outcomes in the archived discovery roster."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEY = ["participant_id","cohort","research_stage"]
STAGE = {"cohort":"10k","research_stage":"00_00_visit"}
NUTRIENTS = ["calories_kcal","carbohydrate_g","lipid_g","protein_g","dietary_fiber_g"]
TAXA = {
    "T023": "GGB6012_SGB8640",
    "T046": "Clostridium_phoceensis",
    "T068": "Eubacterium_rectale",
    "T096": "Ruthenibacterium_lactatiformans",
}
ZONE = "Asia/Jerusalem"
LOOKUP = "metaphlan_abundance_species_parquet"


def rows(path, cols, scoped=True):
    scope = [(k,"=",v) for k,v in STAGE.items()] if scoped else None
    return pq.read_table(path,columns=cols,filters=scope).to_pandas(ignore_metadata=True)


def checked_ref(root, reference):
    p = (root/reference).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("Dataset index pointed outside its source directory")
    return p


def find_stool(root, people, audit):
    folder = root/"gut_microbiome"
    tag = KEY+["array_index"]
    raw = rows(folder/"gut_microbiome.parquet",tag+["sample_name","collection_date","collection_timestamp",LOOKUP])
    raw = raw.loc[raw.participant_id.isin(people) & raw[LOOKUP].notna() & raw.sample_name.notna()].copy()
    audit["stool_reference_people"] = int(raw.participant_id.nunique())
    unique = raw.loc[~raw.duplicated("participant_id",keep=False)].copy()
    audit["multiple_stool_records_excluded"] = audit["stool_reference_people"]-len(unique)
    from_date = pd.to_datetime(unique.collection_date).dt.normalize()
    from_time = pd.to_datetime(unique.collection_timestamp,utc=True).dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()
    consistent = from_date.eq(from_time) | from_date.isna() | from_time.isna()
    unique["sample_day"] = from_date.fillna(from_time).where(consistent)
    audit["stool_date_conflicts"] = int((~consistent).sum())
    featured = []
    for ref,meta in unique.groupby(LOOKUP,observed=True):
        path = checked_ref(folder,ref)
        names = pq.ParquetFile(path).schema_arrow.names
        species = [k for k in names if k.rsplit("|",1)[-1].startswith("s__")]
        ids = [x for x in TAXA.values()]
        matched = [[i for i,k in enumerate(species) if k.rsplit("|",1)[-1].removeprefix("s__")==s] for s in ids]
        if any(len(m)!=1 for m in matched):
            raise ValueError("Historical species panel did not map uniquely")
        table = rows(path,tag+species)
        table = table.loc[table.participant_id.isin(meta.participant_id)].copy()
        check = table[tag].merge(meta[tag+["sample_day"]],on=tag,validate="one_to_one",how="left",indicator=True)
        aq = table[species].to_numpy(float)
        total = np.nansum(aq,axis=1)
        accept = check["_merge"].eq("both").to_numpy() & (total>0) & (np.nanmin(aq,axis=1)>=0)
        relative = np.nan_to_num(aq[accept],nan=0.)/total[accept,None]
        log_abundance = np.log(relative+1e-6)
        clr = log_abundance[:,[m[0] for m in matched]]-log_abundance.mean(axis=1,keepdims=True)
        out = check.loc[accept,["participant_id","sample_day"]].copy()
        out[list(TAXA)] = clr
        featured.append(out)
    matrix = pd.concat(featured,ignore_index=True).set_index("participant_id",verify_integrity=True)
    audit["exact_stool_people"] = len(matrix)
    return matrix


def time_seconds(stamps):
    return pd.to_datetime(stamps,utc=True).astype("int64").to_numpy() / 1e9


def episodes(food, config):
    food = food.loc[food.collection_timestamp.notna()].sort_values("collection_timestamp",kind="stable")
    if not len(food):
        return []
    sec = time_seconds(food.collection_timestamp.astype("datetime64[ns, UTC]"))
    starts = [0]
    max_span = config["max_span_minutes"]*60
    for i,stamp in enumerate(sec):
        if stamp-sec[starts[-1]]>max_span:
            starts.append(i)
    first = np.asarray(starts)
    last = np.r_[first[1:]-1,len(sec)-1]
    values = food[NUTRIENTS].to_numpy(float)
    values[(values<0)|~np.isfinite(values)] = np.nan
    summed = np.add.reduceat(values,first,axis=0)
    prev = np.r_[0.,sec[first[1:]]-sec[last[:-1]]]/60
    next_ = np.r_[np.diff(sec[first]),0.]/60
    keep = (prev>=config["previous_event_gap_minutes"]) & (next_>config["next_event_gap_minutes"])
    keep &= np.isfinite(summed).all(axis=1) & (summed[:,0]>=config["minimum_kcal"])
    keep &= summed[:,1]>=config["minimum_carbohydrate_g"]
    return zip(sec[first][keep],prev[keep],summed[keep])


def link_person(task, root, cfg, cgm):
    pid, refs, food = task
    connections = {}
    metrics = Counter()
    for row in refs.itertuples(index=False):
        origin = checked_ref(root/"cgm",row.cgm_time_series)
        if not origin.is_file():
            metrics["missing_cgm_reference"] += 1
            continue
        trace = rows(origin,KEY+["connection_id","collection_timestamp","glucose"],scoped=False)
        valid_identity = trace.participant_id.eq(pid) & trace.connection_id.eq(row.connection_id)
        valid_identity &= trace.cohort.eq(row.cohort) & trace.research_stage.eq(row.research_stage)
        trace = trace.loc[valid_identity & trace.collection_timestamp.notna()].copy()
        if trace.empty:
            metrics["missing_cgm_identity"] += 1
            continue
        trace["t"] = time_seconds(trace.collection_timestamp.astype("datetime64[ns, UTC]"))
        glucose = pd.to_numeric(trace.glucose,errors="coerce")
        trace["valid"] = glucose.between(cfg["cgm"]["plausible_min"],cfg["cgm"]["plausible_max"]).astype(int)
        connected,_ = cgm.prepare_connections(trace)
        if set(connected).intersection(connections):
            raise ValueError("CGM index contains repeated connection keys")
        connections.update(connected)
    measured = []
    used = set()
    for start,gap,nutrients in episodes(food,cfg["meal"]):
        metrics["isolated_complete_meals"] += 1
        sample,_ = cgm.match_meal(connections,start,cfg["cgm"])
        if not sample["cgm_valid"]:
            metrics[sample["cgm_reason"]] += 1
            continue
        used.add(sample["connection_id"])
        day = pd.Timestamp(start,unit="s",tz="UTC").tz_convert(ZONE).tz_localize(None)
        angle = 2*math.pi*(day.hour + day.minute/60)/24
        energy,carb,fat,protein,fiber = nutrients
        measured.append(dict(participant_id=pid,day=day.normalize(),hour_sin=math.sin(angle),hour_cos=math.cos(angle),
            log_gap=math.log1p(gap),log_energy=math.log(energy),carb=carb,fat=fat,protein=protein,fiber_density=1000*fiber/energy,
            baseline_glucose=sample["baseline_glucose"],pre_slope_per_min=sample["pre_slope_per_min"],
            net_mean=sample["iauc_net_0_120"]/120))
    if len(used)!=1 or len(measured)<5 or len(set(row["day"] for row in measured))<3:
        metrics["insufficient_or_multiple_connections_people"] += 1
        return [],metrics
    times = connections[next(iter(used))][0]
    trace_start,trace_end = [pd.Timestamp(t,unit="s",tz="UTC").tz_convert(ZONE).tz_localize(None).normalize()
                             for t in (times[0],times[-1])]
    for row in measured:
        row.update(trace_start_day=trace_start,trace_end_day=trace_end)
    return measured,metrics


def load_clinical(root):
    records = {}
    for area,name,source in [("anthropometrics","bmi","bmi"),
                             ("blood_tests","hba1c","bthba1cfloatvalue")]:
        path = root/area/(area+".parquet")
        candidates = [c for c in pq.ParquetFile(path).schema_arrow.names if c.lower().replace("_","")==source]
        if len(candidates)!=1:
            raise ValueError(f"Clinical field {name} was not mapped uniquely")
        field = candidates[0]
        # Blood tests are indexed by date and cohort, with no research-stage label.
        data = rows(path,KEY+["collection_date",field],scoped=(name=="bmi"))
        records[name] = data.loc[data.cohort.eq(STAGE["cohort"])].rename(columns={field:name})
    return records


def read_clinical(records, cutoffs, audit):
    out = pd.DataFrame(index=cutoffs.index)
    for name,table in records.items():
        field = name
        cutoffs_table = cutoffs.rename("first_meal").rename_axis("participant_id").reset_index()
        rec = table.reset_index(drop=True).merge(cutoffs_table,on="participant_id",how="inner",validate="many_to_one")
        rec["tested"] = pd.to_datetime(rec.collection_date).dt.normalize()
        rec[field] = pd.to_numeric(rec[field],errors="coerce")
        rec = rec.loc[rec.tested.le(rec.first_meal) & rec[field].gt(0) & np.isfinite(rec[field])]
        collapsed = rec.groupby(["participant_id","tested"],as_index=False)[field].median().sort_values("tested")
        out[name] = collapsed.drop_duplicates("participant_id",keep="last").set_index("participant_id")[field]
        audit[name+"_people"] = int(out[name].notna().sum())
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","roster","meal-package","cache","audit"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--workers",default=12,type=int)
    args=parser.parse_args()
    source=args.meal_package.resolve()
    sys.path.insert(0,str(source))
    from hppmeal import cgm
    cfg=json.loads((source/"config/default.json").read_text())
    if cfg["cohort"]!=STAGE["cohort"] or cfg["research_stage"]!=STAGE["research_stage"]:
        raise ValueError("Unexpected upstream meal configuration")
    people=pd.read_parquet(args.roster,columns=KEY+["final_role","split_unit_id","cv_fold","age_calendar_years","sex_code"])
    for k,v in STAGE.items():
        if not people[k].eq(v).all():
            raise ValueError("Unexpected archive visit or cohort")
    if not people.final_role.eq("discovery").all() or people.split_unit_id.isna().any():
        raise ValueError("Non-discovery rows or unknown household in the original roster")
    people["participant_id"] = people.participant_id.astype(int)
    people=people.set_index("participant_id",verify_integrity=True)
    audit={"discovery_roster":len(people),"confirmation_outcomes_used":False,"2026_09_meal_window_parameters":cfg["cgm"]}
    root=args.dataset.resolve()
    records=load_clinical(root)
    print("MEAL_CLINICAL_FIELDS",sorted(records),flush=True)
    stool=find_stool(root,people.index,audit)
    print("MEAL_STOOL_AUDIT",audit,flush=True)
    index=rows(root/"cgm/cgm.parquet",KEY+["connection_id","cgm_time_series"])
    index=index.loc[index.participant_id.isin(stool.index)].dropna(subset=["connection_id","cgm_time_series"]).drop_duplicates()
    groups=dict(tuple(index.groupby("participant_id")))
    food=rows(root/"diet_logging/diet_logging_events.parquet",KEY+["collection_timestamp","food_id","weight_g"]+NUTRIENTS)
    food=food.loc[food.participant_id.isin(groups)].drop_duplicates(KEY+["collection_timestamp","food_id","weight_g"]+NUTRIENTS)
    audit["food_and_cgm_people"] = int(food.participant_id.nunique())
    inputs=((pid,groups[pid],items) for pid,items in food.groupby("participant_id",sort=True))
    worker=partial(link_person,root=root,cfg=cfg,cgm=cgm)
    final=[]
    counts=Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,(meals,status) in enumerate(pool.map(worker,inputs),1):
            final.extend(meals)
            counts.update(status)
            if i%500==0:
                print("MEAL_LINK_PROGRESS",i,len(final),flush=True)
    d=pd.DataFrame(final).join(stool,on="participant_id",how="inner").join(people,on="participant_id",how="inner")
    d["known_prior_stool"] = d.sample_day.lt(d.trace_start_day)
    participant=d.drop_duplicates("participant_id")
    known=participant.sample_day.notna()
    after=participant.sample_day.gt(participant.trace_end_day)
    before=participant.known_prior_stool
    audit.update(meals=len(d),people=len(participant),households=int(d.split_unit_id.nunique()),known_stool_dates=int(known.sum()),
        stool_before=int(before.sum()),stool_after=int(after.sum()),stool_within_or_same_day=int((known & ~after & ~before).sum()),
        stool_minus_end_median_days=float((participant.sample_day-participant.trace_end_day).dt.days.median()),meal_quality=dict(counts))
    if args.cache.exists() or args.audit.exists():
        raise FileExistsError("Choose new final outputs")
    # Keep the slow meal/CGM join recoverable if the clinical merge cannot finish.
    linked = args.cache.with_suffix(".linked.parquet")
    linked_audit = args.cache.with_suffix(".linked.json")
    if linked.exists() or linked_audit.exists():
        raise FileExistsError("A private recovery checkpoint already exists")
    d.to_parquet(linked,index=False)
    with linked_audit.open("x",encoding="utf-8") as stream:
        json.dump(audit,stream,allow_nan=False)
    clinical=read_clinical(records,d.groupby("participant_id").day.min(),audit)
    d=d.join(clinical,on="participant_id",how="left")
    d.to_parquet(args.cache,index=False)
    with args.audit.open("x",encoding="utf-8") as stream:
        json.dump(audit,stream,indent=2,allow_nan=False)
        stream.write("\n")
    linked.unlink()
    linked_audit.unlink()
    print("MEAL_BUILD_COMPLETE",audit,flush=True)


if __name__=="__main__":
    main()
