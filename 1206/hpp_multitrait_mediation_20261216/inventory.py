"""Metadata and timing only. No held-out phenotype estimates or subject output."""
import hashlib
import json
import os
from pathlib import Path
import platform
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy

HOME = Path.home()
PROJECT = Path(os.environ.get("P", HOME / "studies/diet_gut_cgm_v2/multisystem_project_20261021"))
STUDY = Path(__file__).resolve().parent
RAW = Path(os.environ.get("R", HOME / "studies/hpp_datasets"))
WORK = Path(os.environ.get("W", HOME / "hpp_work/diet/experiments" / STUDY.name))
H = PROJECT / "collaborator_handoff_20261102_v1"
D = H / "inputs/discovery_v2"
SH = PROJECT / "analysis/shared"
PID = "participant_id"
KEY = [PID, "cohort", "research_stage"]
FAM = "split_unit_id"
ROLE = "final_role"
DISC, HELD = "discovery", "confirmation_reserved"
LOCK = "locked_W13_independent_full_source_verification_passed"
DAY = KEY + ["date"]
W20 = "w20_simplified_20261101_v2"
TIMED = dict(
    blood="blood_tests/blood_tests",
    anthropometrics="anthropometrics/anthropometrics",
    body="body_composition/body_composition",
    liver="liver_ultrasound/liver_ultrasound_aggregated",
    pressure="blood_pressure/blood_pressure",
    lipid="serum_lipidomics/serum_lipidomics",
    nmr="nightingale_metabolomics/nightingale_metabolomics",
    sleep="sleep/sleep",
    carotid="carotid_ultrasound/carotid_ultrasound",
    grip="hand_grip/hand_grip",
    cgm="cgm/iglu",
)
SHARED = ["covariate_registry", "food_daily", "food_events_clean", "sample_registry",
          "medication_window_status", "cgm_visit_qualified_daily", "outcome_registry",
          "cgm_visit_phenotypes", "cgm_person_connection_selection"]


def shared(name):
    return SH / (name + "_TRE_ONLY.parquet")


def raw(name):
    return RAW / (TIMED[name] + ".parquet")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(cond, code):
    if not cond:
        raise ValueError(code)


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def date(v):
    return pd.to_datetime(v.astype("string").str[:10], errors="coerce")


def read(path, cols=None, people=None):
    import pyarrow.dataset as ds
    flt = None if people is None else ds.field(PID).isin(people[PID].astype("int64").tolist())
    a = pq.read_table(path, columns=cols, filters=flt, use_threads=False, pre_buffer=False)
    t = a.to_pandas(ignore_metadata=True, use_threads=False)
    if people is not None:
        check(t[PID].isin(people[PID]).all(), "filter")
    return t


def roster():
    file = D / "roles_v2_full_TRE_ONLY.parquet"
    lock = json.loads((PROJECT / "config" / W20 / "active_execution.json").read_bytes())
    check(sha(file) == lock["roles_sha256"], "roster fingerprint")
    x = read(file, KEY + [FAM, ROLE])
    check(not x.isna().any().any() and x[PID].is_unique and x.cohort.eq("10k").all()
          and x.research_stage.eq("00_00_visit").all() and x.groupby(FAM)[ROLE].nunique().max() == 1,
          "role integrity")
    counts = [(len(z), z[FAM].nunique()) for role in [DISC, HELD] for z in [x[x[ROLE].eq(role)]]]
    check(counts == [(4427, 3989), (1878, 1710)] and len(x) == 6305, "roster counts")
    return x


def samples(people):
    p = shared("sample_registry")
    lock = json.loads((PROJECT / "config/w13_sample_selection_lock.json").read_bytes())
    check(sha(p) == lock["sample_registry_sha256"], "sample registry fingerprint")
    x = read(p, KEY + ["site", "sample_id", "sample_lock_status", "abundance_calendar_date",
                       "linked_index_calendar_date", "date_conflict_between_linked_sources"], people)
    x = x.merge(people[KEY], validate="many_to_one")
    check(not x.duplicated(KEY + ["site"]).any() and x.sample_id.is_unique
          and x.sample_lock_status.eq(LOCK).all(), "sample links")
    x["mdate"] = date(x.abundance_calendar_date.fillna(x.linked_index_calendar_date))
    conflict = x.date_conflict_between_linked_sources.astype("string").str.lower().fillna("false")
    check(conflict.isin(["true", "false", "0", "1", "0.0", "1.0"]).all(), "date conflict levels")
    x.loc[conflict.isin(["true", "1", "1.0"]), "mdate"] = pd.NaT
    return x


def inspect_dates(people):
    s = samples(people)
    food = read(shared("food_daily"), DAY + ["energy_eligible", "fiber_eligible"], people)
    food = food.merge(people[KEY], validate="many_to_one")
    food["date"] = date(food.date)
    check(not food.duplicated(DAY).any(), "unique diet dates")
    window = food[food.energy_eligible & food.fiber_eligible].groupby(PID).date.agg(["min", "max", "size"])
    base = s.pivot(index=PID, columns="site", values="mdate").join(window).dropna(subset=["min"])
    base = base[base["size"] >= 3]
    for site in ["gut", "oral"]:
        lag = (base[site] - base["max"]).dt.days
        print("exposure", site, len(base), "all_before", int((lag > 0).sum()),
              "last_to_sample_q", lag.quantile([.1, .5, .9]).round(1).tolist(), flush=True)

    def measure(tag):
        p = raw(tag)
        f = pq.ParquetFile(p)
        fields = f.schema_arrow.names
        res = dict(rows=f.metadata.num_rows, fields=fields)
        if "collection_date" not in fields:
            return tag, res
        d = read(p, [PID, "cohort", "collection_date"], people)
        d = d[d.cohort.eq("10k")].copy()
        d["col"] = date(d.collection_date)
        z = d.join(base, on=PID, how="inner").dropna(subset=["col"])
        for site in ["gut", "oral"]:
            t = z[z[site] > z["max"]]
            after = t[(t["col"] - t[site]).dt.days.between(1, 1095)]
            before = t[(t["min"] - t["col"]).dt.days.between(1, 730)]
            res[site] = [int(z[PID].nunique()), int(after[PID].nunique()),
                         int(after.loc[after[PID].isin(before[PID]), PID].nunique()),
                         int(z.loc[z["col"] < z["min"], PID].nunique())]
        return tag, res

    with ThreadPoolExecutor(4) as executor:
        timing = dict(executor.map(measure, TIMED))
    for n, r in timing.items():
        print(n, len(r["fields"]), r.get("gut"), r.get("oral"), flush=True)
    return timing


def inventory():
    WORK.mkdir(exist_ok=True, parents=True)
    x = roster()
    a = x[x[ROLE].eq(DISC)].copy()
    print("verified W20 n/families", len(x), x[FAM].nunique(), "timing discovery only", flush=True)
    timing = inspect_dates(a)
    fields = {k: pq.ParquetFile(shared(k)).schema_arrow.names for k in SHARED}
    for name in ["food_events_clean", "cgm_person_connection_selection"]:
        print(name, *[k for k in fields[name] if "clean" in k or "device" in k or "model" in k])
    print("labs", *[c[4:-12] for c in timing["blood"]["fields"] if c.endswith("_float_value")])
    print("body", *[c for c in timing["body"]["fields"] if "vat" in c.lower() or "visceral" in c.lower()])
    print("liver", *[c for c in timing["liver"]["fields"] if c.startswith(("attenuation", "speed"))])
    print("nmr", *[c for c in timing["nmr"]["fields"] if any(k in c for k in ("glyc", "leu", "ala", "bca", "dha"))])
    print("blood pressure", *[c for c in timing["pressure"]["fields"] if "sitting" in c])
    print("system", platform.python_version(), np.__version__, pd.__version__, pa.__version__, scipy.__version__)
    write(WORK / "inventory.json", dict(dated=timing, shared=fields, roster=sha(D / "roles_v2_full_TRE_ONLY.parquet")))
    print("INVENTORY COMPLETE")


if __name__ == "__main__":
    inventory()
