"""Freeze the HPP diary rule and test transfer to later calendar waves."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hpp_diary_refinement_20261206"))
import diary_refinement as model
import numpy as np
import pandas as pd

FROZEN = "date_and_pool_if_covered"
EXPOSURE_SPLIT = 12.5
RANDOM_SEED = 2026120610
METHODS = ("method_a","diary_v1",FROZEN,"gate5","gate7","dose_support")


def plans(person, days, n_bins):
    info = days[["input_row","date","E1"]].dropna().copy()
    info["date"] = pd.to_datetime(info["date"],errors="raise").dt.normalize()
    family_map = person[["input_row","split_unit_id"]]
    family_data = info.merge(family_map,on="input_row",validate="many_to_one")
    spans = family_data.groupby("split_unit_id").date.agg(["min","max"]).sort_index()
    earliest = spans["min"].to_numpy(dtype="datetime64[D]")
    latest = spans["max"].to_numpy(dtype="datetime64[D]")
    ranking = np.argsort(earliest,kind="stable")
    calendar_bin = np.empty(len(spans),dtype=int)
    for i, indexes in enumerate(np.array_split(ranking,n_bins)):
        calendar_bin[indexes] = i
    positions = spans.index.get_indexer(person.split_unit_id)
    valid = positions>=0
    p = np.maximum(positions,0)

    def partition(donor, chronological):
        groups = calendar_bin[donor]
        start, end = earliest[donor],latest[donor]
        folds = np.where(valid,groups[p],-1)
        tasks, audit = [],[]
        for held in range(n_bins-3,n_bins):
            blocks = tuple(range(held))
            cutoff = start[groups==held].min()
            allow_family = end<cutoff
            train = (groups<held)&allow_family
            test = groups==held
            if chronological and not latest[train].max()<earliest[test].min():
                raise ValueError("Training and test diaries overlap in time")
            tasks.append((held,blocks,valid & allow_family[p]))
            row = dict(block=held,offered_train_families=int(train.sum()),
                       offered_test_families=int(test.sum()),
                       removed_overlapping_families=int(((groups<held)&~allow_family).sum()))
            if chronological:
                row.update(last_train_day=str(latest[train].max()), first_test_day=str(earliest[test].min()),
                           last_test_day=str(latest[test].max()))
            audit.append(row)
        return (folds,tasks),audit

    dated, calendar_audit = partition(np.arange(len(spans)),True)
    shuffled, random_audit = partition(np.random.default_rng(RANDOM_SEED+n_bins-5).permutation(len(spans)),False)
    for a,b in zip(calendar_audit,random_audit):
        for field in ("offered_train_families","offered_test_families"):
            if a[field]!=b[field]:
                raise ValueError("Random control is not matched on advertised family counts")

    both = info.assign(high=info.E1>=EXPOSURE_SPLIT).groupby("input_row").high.agg(["sum","size"])
    both = both.reindex(person.input_row.to_numpy())
    high = both["sum"].fillna(0).to_numpy()
    total = both["size"].fillna(0).to_numpy()
    dose_support = (high>=2) & (total-high>=2)
    return (dated,calendar_audit),(shuffled,random_audit),dose_support


def score(data, windows, gaps, name, template, extra, transport):
    methods = METHODS + ("gate_recent_half","gate_period_agreement") if transport else METHODS
    plan,audit = template
    result,families,delta = model.fit_partition(data,windows,gaps,name,True,plan=plan,extra_gates=extra,borrow_by_period=transport)
    order = list(result["delta_pp"])
    selected = [order.index(n) for n in methods]
    family_delta = delta[selected]
    bootstrap = np.random.default_rng(RANDOM_SEED+1).multinomial(
        len(families),np.ones(len(families))/len(families),size=4000)
    ci = model.locked.previous.simultaneous_ci(family_delta,bootstrap)
    vs_v1 = model.locked.previous.simultaneous_ci(family_delta-family_delta[[1]],bootstrap)
    vs_gate = model.locked.previous.simultaneous_ci(family_delta-family_delta[[2]],bootstrap)
    summary = {}
    for j, key in enumerate(methods):
        split = [w["delta_pp"][key] for w in result["waves"]]
        summary[key] = dict(delta_pp=result["delta_pp"][key],by_wave=split,ci=ci[j].tolist(),
                            vs_diary_v1_ci=vs_v1[j].tolist(),vs_frozen_gate_ci=vs_gate[j].tolist())
        print("TIME_RESULT",name,key,json.dumps(summary[key],separators=(",",":")),flush=True)
    result["calendar_plan"] = audit
    return dict(evaluation=result,comparison=summary)


def diagnose(data, windows, gaps, person, daily):
    report = {}
    for bins in (5,6):
        dated,control,_ = plans(person,daily,bins)
        for label,(plan,_) in (("calendar",dated),("matched_random",control)):
            name = f"{bins}_{label}"
            result,_,_ = model.fit_partition(data,windows,gaps,name,plan=plan,main_only=True)
            report[name] = result
            print("BASELINE_DIAGNOSTICS",name,json.dumps(result,separators=(",",":")),flush=True)
    return dict(comparisons=report,confirmation_outcomes_used=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",required=True,type=Path)
    parser.add_argument("--reference",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--calendar-adaptation",action="store_true")
    modes.add_argument("--baseline-diagnostics",action="store_true")
    args=parser.parse_args()
    n_bins = 6 if args.calendar_adaptation else 5
    project, out = args.project_root.resolve(),args.output.resolve()
    if out.is_relative_to(project):
        parser.error("Output must be outside the source project")
    run=project/"collaborator_handoff_20261102_v1/experiments/methodA_final_diet_20261204/v2"
    ref=json.loads(args.reference.read_bytes())["results"][0]
    data=model.locked.archived_inputs(project,run)
    from model_inputs import inputs
    person, daily=inputs(project,run)
    rows=person.input_row.to_numpy()
    np.testing.assert_array_equal(rows,data[0].input_row.to_numpy())
    windows=model.archived.early_late(daily,rows)
    gaps=model.diary_gap(daily,rows)
    if args.baseline_diagnostics:
        report = diagnose(data,windows,gaps,person,daily)
        out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print("HPP_BASELINE_DIAGNOSTICS_COMPLETE",flush=True)
        return
    dated, control, dose_support=plans(person,daily,n_bins)
    diary_count=data[-1]
    extras={"gate5":diary_count>=5,"gate7":diary_count>=7,
            "dose_support":(diary_count>=6)&dose_support}
    replicate,_,_=model.fit_partition(data,windows,gaps,"archive",True,extra_gates=extras)
    if (replicate["people"],replicate["families"])!=(ref["people"],ref["families"]):
        raise ValueError("Published cohort did not reproduce")
    np.testing.assert_allclose(replicate["main_r2"],ref["main_r2"],rtol=0,atol=1e-7)
    for key in METHODS[:3]:
        np.testing.assert_allclose(replicate["delta_pp"][key],ref["delta_pp"][key],rtol=0,atol=1e-6)
    print("ARCHIVE_REPRODUCED",json.dumps({k:replicate[k] for k in ("people","families","marginal_pearson")},
                                           separators=(",",":")),flush=True)
    comparison = {"calendar":score(data,windows,gaps,"calendar",dated,extras,args.calendar_adaptation),
                  "matched_random":score(data,windows,gaps,"matched_random",control,extras,args.calendar_adaptation)}
    report=dict(archive=replicate,comparisons=comparison,confirmation_outcomes_used=False,
                frozen_model=FROZEN,exposure_threshold=EXPOSURE_SPLIT,calendar_bins=n_bins,random_seed=RANDOM_SEED+n_bins-5)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("HPP_CALENDAR_VALIDATION_COMPLETE",flush=True)


if __name__=="__main__":
    main()
