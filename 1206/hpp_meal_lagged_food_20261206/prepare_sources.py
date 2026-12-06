"""Audit HPP food categories and attach preceding qualified calendar-day windows."""

import argparse
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"hpp_meal_microbial_main_20261206"))
import compare_main as main_effect
import test_modification as prior
from prepare_meals import KEY, ZONE

PID,FAMILY,Y = prior.PID,prior.FAMILY,prior.Y
DAY = "day"
IDS = [PID,DAY]
WINDOWS = (3,5)
SOURCE = ("wholegrain","cereal_other","legumes","nuts_seeds","fruit","vegetables")
GRAMS = {"total":"dietary_fiber_g","carbohydrate":"carbohydrate_g","fat":"lipid_g"}
ENERGY = "calories_kcal"
LAG_FIELDS = tuple(GRAMS)+SOURCE+("other_fiber","log_energy")
FLAGS = [("cohort","=","10k"),("research_stage","=","00_00_visit")]


def food_categories(label):
    norm = (label.astype("string").str.lower().str.replace(r"[^a-z0-9]+"," ",regex=True)
            .str.strip().fillna(""))
    conditions = (
        norm.str.contains(r"\bwhole\s*(?:wheat|grain)\b",regex=True),
        norm.str.contains(r"^(?:bread|pasta|rice|cereals|grains)\b",regex=True),
        norm.str.contains(r"^(?:pulses|legumes)\b",regex=True),
        norm.str.contains(r"^(?:nuts|seeds)\b",regex=True),
        norm.str.fullmatch(r"fruits?|fruits? and products|dried fruits?"),
        norm.str.fullmatch(r"vegetables?|vegetables? and products"),
    )
    return np.select([x.to_numpy(dtype=bool) for x in conditions],SOURCE,default="other_fiber")


def combined_inputs(args):
    d,tr,held,p,receipt = prior.inputs(args)
    older,_,late = prior.ref.load_inputs(args.cache)
    diary_path = args.discovery_context/"context_TRE_ONLY.parquet"
    context = pd.read_parquet(diary_path)
    pd.testing.assert_frame_equal(older[["meal_row",PID]],context[["meal_row",PID]])
    date_hold = pd.concat([older,context.drop(columns=["meal_row",PID])],axis=1).loc[late].copy()
    if not date_hold[Y].isna().all() or (len(date_hold),date_hold[PID].nunique()) != (16899,924):
        raise ValueError("Historical calendar role is not a blind validation input")
    if set(date_hold[FAMILY]) & set(d[FAMILY]):
        raise ValueError("Calendar, W20 and training roles are not family disjoint")
    d["role"] = np.where(tr,"early","w20")
    date_hold["role"] = "calendar"
    all_meals = pd.concat([d,date_hold],ignore_index=True,sort=False)
    if not all_meals.loc[~all_meals.role.eq("early"),Y].isna().all():
        raise ValueError("A validation outcome was exposed while preparing features")
    return all_meals,held,p,receipt


def read_food(dataset, ids=None):
    supply = dataset/"diet_logging/diet_logging_events.parquet"
    names = pq.ParquetFile(supply).schema_arrow.names
    fields = KEY+["collection_timestamp","food_id","weight_g","food_category",ENERGY]+list(GRAMS.values())
    filters = FLAGS if ids is None else FLAGS+[(PID,"in",list(map(int,ids)))]
    food = pq.read_table(supply,columns=fields,filters=filters).to_pandas(ignore_metadata=True)
    return food,names


def food_inventory(food, fields):
    gram = food.dietary_fiber_g.where(food.dietary_fiber_g.ge(0),0.)
    label = food.food_category.astype("string").str.strip().replace("",pd.NA).fillna("MISSING")
    group = food.assign(category=label,source=food_categories(label),grams=gram)
    details = (group.groupby(["category","source"]).agg(events=("grams","size"),fiber_g=("grams","sum"),
                food_ids=("food_id","nunique")).sort_values("fiber_g",ascending=False).reset_index())
    by_source = group.groupby("source").agg(events=("grams","size"),fiber_g=("grams","sum"))
    by_source["share_of_known_fiber_pct"] = 100*by_source.fiber_g/by_source.fiber_g.sum()
    return dict(events=len(food),source_fields=fields,raw_categories=len(details),
                missing_or_negative_fiber_events=int((~food.dietary_fiber_g.ge(0)).sum()),
                category_table=details.to_dict("records"),
                source_table=by_source.reset_index().to_dict("records"))


def quality_days(root, ids):
    pointer = root/"data_qc/w14_eligibility_20261029/preflight_TRE_ONLY.json"
    metadata = json.loads(pointer.read_bytes())["inputs"]["food_daily"]
    path = Path(metadata["path"])
    if prior.digest(path) != metadata["sha256"]:
        raise ValueError("The archived HPP daily qualification file changed")
    columns = [PID,"date","primary_day","energy_eligible","fiber_eligible"]
    d = pq.read_table(path,columns=columns,filters=FLAGS+[(PID,"in",list(map(int,ids)))]).to_pandas(ignore_metadata=True)
    d[DAY] = pd.to_datetime(d.date,errors="raise").dt.normalize()
    q = d.loc[d.primary_day.eq(True)&d.energy_eligible.eq(True)&d.fiber_eligible.eq(True),IDS]
    if q.duplicated().any():
        raise ValueError("More than one qualified diary day was supplied")
    return q,dict(daily_qc_name=path.name,daily_qc_sha256=metadata["sha256"])


def daily_nutrients(events, good_days):
    data = events.dropna(subset=["collection_timestamp"]).drop_duplicates().copy()
    time = pd.to_datetime(data.collection_timestamp,utc=True).dt.tz_convert(ZONE).dt.tz_localize(None)
    data[DAY] = time.dt.normalize()
    fields = [ENERGY]+list(GRAMS.values())
    for col in fields:
        data[col] = data[col].where(np.isfinite(data[col]) & data[col].ge(0))
    data = data.merge(good_days,on=IDS,how="inner",validate="many_to_one")
    # Keep quantified portions. A small missing contribution stays unknown.
    group = food_categories(data.food_category)
    fiber = data.dietary_fiber_g
    for source in SOURCE+("other_fiber",):
        data[source] = fiber.where(group==source,0.)
    g = data.groupby(IDS,sort=False)
    sums = g[fields+list(SOURCE)+["other_fiber"]].sum(min_count=1)
    n = g.size()
    complete = g[fields].count().eq(n,axis=0).all(axis=1)
    daily = sums.loc[complete & sums[ENERGY].gt(0)].copy()
    np.testing.assert_allclose(daily[list(SOURCE)+["other_fiber"]].sum(axis=1),daily.dietary_fiber_g,atol=1e-7,rtol=0)
    return daily


def lagged_intake(daily, meals):
    index = pd.MultiIndex.from_frame(meals[IDS])
    blocks = [daily.reindex(pd.MultiIndex.from_arrays(
        [index.get_level_values(PID),index.get_level_values(DAY)-pd.Timedelta(days=shift)],
        names=IDS)).to_numpy(float) for shift in range(1,max(WINDOWS)+1)]
    info = pd.DataFrame(index=meals.index)
    for days in WINDOWS:
        z = pd.DataFrame(np.sum(blocks[:days],axis=0),columns=daily.columns,index=info.index)
        observed = np.isfinite(z[ENERGY]) & z[ENERGY].gt(0)
        total = z[ENERGY].where(observed)
        for feature in ("total",)+SOURCE+("other_fiber",):
            name = GRAMS["total"] if feature=="total" else feature
            info[f"{feature}_{days}"] = 1000*z[name]/total
        info[f"carbohydrate_{days}"] = 4*z[GRAMS["carbohydrate"]]/total
        info[f"fat_{days}"] = 9*z[GRAMS["fat"]]/total
        info[f"log_energy_{days}"] = np.log(total/days)
        info[f"complete_{days}"] = observed
    return pd.concat([meals,info],axis=1)


def prepare(args):
    d,_,_,receipt = combined_inputs(args)
    ids = d[PID].unique()
    events,fields = read_food(args.dataset,ids)
    audit = food_inventory(events,fields)
    q,source = quality_days(args.project,ids)
    daily = daily_nutrients(events,q)
    profile = d[[PID,FAMILY,DAY,"role"]].drop_duplicates().reset_index(drop=True)
    if profile.duplicated(IDS).any():
        raise ValueError("Multiple roles or households for one participant-day")
    out = lagged_intake(daily,profile)
    table = args.work/"lagged_features_TRE_ONLY.parquet"
    out.to_parquet(table,index=False)
    counts = {}
    for role,group in out.groupby("role"):
        by_window = {}
        for days in WINDOWS:
            good = group.loc[group[f"complete_{days}"]]
            repeated = good.loc[good.groupby(PID)[PID].transform("size").ge(2)]
            by_window[str(days)] = dict(days=int(len(repeated)), eligible_days=int(len(good)),
                people=int(repeated[PID].nunique()),families=int(repeated[FAMILY].nunique()),
                observed_person_days_by_source={key:int(repeated[f"{key}_{days}"].gt(0).sum()) for key in SOURCE})
        counts[role] = by_window
    prior.write_json(args.work/"lag_receipt.json",dict(feature_sha256=prior.digest(table),source=source,
        meal_cache_sha256=prior.digest(args.cache),w20_features_sha256=receipt["feature_sha256"],
        context_sha256=prior.digest(args.discovery_context/"context_TRE_ONLY.parquet"),
        food_event_sha256=prior.digest(args.dataset/"diet_logging/diet_logging_events.parquet"),
        code_sha256=prior.digest(Path(__file__)),complete_diary_days=len(daily),
        role_coverage=counts,validation_outcomes_read=False))
    prior.write_json(args.output,dict(**audit,complete_diary_days=len(daily),role_coverage=counts))
    print("LAG_SOURCE_FEATURES_FROZEN",len(out),flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("inventory","prepare"))
    for key in ("dataset","project","cache","features","validated","discovery-context","work","output"):
        p.add_argument("--"+key,type=Path)
    args = p.parse_args()
    if not args.dataset or not args.output or args.output.exists():
        p.error("A dataset and a new aggregate output path are required")
    if args.action=="inventory":
        events,fields = read_food(args.dataset)
        prior.write_json(args.output,food_inventory(events,fields))
    else:
        required = ("project","cache","features","validated","discovery_context","work")
        if any(getattr(args,key) is None for key in required):
            p.error("The feature stage is missing a required path")
        if args.work.resolve().is_relative_to(HERE.parents[1]):
            p.error("Keep participant-level features in the private TRE")
        args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
        main_effect.assert_sources()
        prepare(args)


if __name__=="__main__":
    run()
