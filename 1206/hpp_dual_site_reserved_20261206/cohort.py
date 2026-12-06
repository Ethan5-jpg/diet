"""Rebuild Method A inputs for the registered HPP family holdout."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq


KEY = ["participant_id", "cohort", "research_stage"]
DAY = KEY + ["date"]
FAMILY = "split_unit_id"
SITES = ("oral", "gut")
LOCKED = "locked_W13_independent_full_source_verification_passed"
W20 = "w20_simplified_20261101_v2"
PREDICTORS = ["age_calendar_years", "sex_code", "smoking_status", "energy", "protein",
              "record_days", "events_per_day", "E1", "bmi"]


def digest(path):
    fingerprint = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            fingerprint.update(chunk)
    return fingerprint.hexdigest()


def load_json(path):
    return json.loads(path.read_bytes())


def roster(project, handoff, discovery):
    path = handoff / "inputs/discovery_v2/roles_v2_full_TRE_ONLY.parquet"
    fingerprint = digest(path)
    if load_json(project / f"config/{W20}/active_execution.json")["roles_sha256"] != fingerprint:
        raise ValueError("W20 role roster fingerprint changed")
    fields = KEY + [FAMILY, "final_role"]
    roles = pd.read_parquet(path, columns=fields)
    archived = discovery[fields]
    combined = roles[roles.final_role.eq("discovery")].merge(
        archived, on=fields, how="outer", indicator=True, validate="one_to_one",
    )
    if (roles[fields].isna().any().any() or not roles.participant_id.is_unique
            or not roles.cohort.eq("10k").all() or not roles.research_stage.eq("00_00_visit").all()
            or set(roles.final_role) != {"discovery", "confirmation_reserved"}
            or roles.groupby(FAMILY).final_role.nunique().max() != 1
            or not combined["_merge"].eq("both").all()):
        raise ValueError("Frozen W20 roster differs from the Method A discovery role")
    return roles[roles.final_role.eq("confirmation_reserved")].copy(), fingerprint


def predictors(project, roles, project_population, with_keys):
    shared = project / "analysis/shared"
    cols = DAY + ["energy_eligible", "fiber_eligible", "fiber_g", "energy_kcal", "n_events",
                  "cgm_day_eligible", "point_qc_verified"]
    days = project_population(shared / "food_cgm_common_daily_TRE_ONLY.parquet", roles, cols)
    days = days.loc[days.energy_eligible & days.cgm_day_eligible & days.point_qc_verified].copy()
    if days.duplicated(DAY).any():
        raise ValueError("Duplicate paired food and CGM days")
    paired = pd.MultiIndex.from_frame(days[DAY])
    events_file = shared / "food_events_clean_TRE_ONLY.parquet"
    event_cols = DAY + ["calories_kcal_clean", "protein_g_clean"]
    parts = []
    for batch in pq.ParquetFile(events_file, pre_buffer=False).iter_batches(
        batch_size=32768, columns=event_cols, use_threads=False,
    ):
        events = with_keys(batch.to_pandas(ignore_metadata=True))
        events = events.loc[pd.MultiIndex.from_frame(events[DAY]).isin(paired)]
        if not events.empty:
            parts.append(events.groupby(DAY, sort=False).agg(
                events=("calories_kcal_clean", "size"), event_kcal=("calories_kcal_clean", "sum"),
                protein_g=("protein_g_clean", "sum"), valid_protein=("protein_g_clean", "count"),
            ))
    totals = pd.concat(parts).groupby(level=list(range(len(DAY)))).sum().reset_index()
    days = days.merge(totals, on=DAY, validate="one_to_one")
    if len(days) != len(paired):
        raise ValueError("Missing paired food events")
    np.testing.assert_array_equal(days.events, days.n_events)
    np.testing.assert_allclose(days.event_kcal, days.energy_kcal, rtol=1e-9, atol=1e-7)
    days["E1"] = 1000 * days.fiber_g.where(days.fiber_eligible) / days.energy_kcal
    days["protein_pct"] = 400 * days.protein_g.where(days.valid_protein.eq(days.events)) / days.energy_kcal
    diary = days.groupby(KEY).agg(
        energy=("energy_kcal", "mean"), protein=("protein_pct", "mean"), record_days=("date", "size"),
        events_per_day=("events", "mean"), E1=("E1", "mean"), E1_days=("E1", "count"),
        spread=("E1", "std"),
    )
    diary["E1"] = diary.E1.where(diary.E1_days.ge(3))
    host_cols = KEY + ["age_calendar_years", "sex_code", "smoking_current_status_label"]
    host = project_population(shared / "covariate_registry_TRE_ONLY.parquet", roles, host_cols)
    host["smoking_status"] = host.smoking_current_status_label.astype("string").fillna("__UNKNOWN__").replace("", "__UNKNOWN__")
    bmi = project_population(
        shared / "outcome_registry_TRE_ONLY.parquet", roles, KEY + ["outcome_id", "phenotype_eligible", "value"],
        ds.field("outcome_id").isin(["BMI", "bmi", "body_mass_index"]),
    )
    bmi = bmi.loc[bmi.phenotype_eligible, KEY + ["value"]].rename(columns={"value": "bmi"})
    person = (roles.merge(host.drop(columns="smoking_current_status_label"), on=KEY, how="left", validate="one_to_one")
              .merge(bmi, on=KEY, how="left", validate="one_to_one")
              .merge(diary.reset_index(), on=KEY, how="left", validate="one_to_one"))
    return person, days


def profiles(project, roles, taxa, discovery, archived_raw, project_population):
    shared = project / "analysis/shared"
    matrices = {s: shared / f"{s}_selected_abundance_TRE_ONLY.parquet" for s in SITES}
    registry_path = shared / "sample_registry_TRE_ONLY.parquet"
    registry = project_population(registry_path, roles, KEY + ["site", "sample_id", "sample_lock_status"])
    if (registry.duplicated(KEY + ["site"]).any() or not registry.sample_id.is_unique
            or registry.sample_id.isna().any() or not registry.site.isin(SITES).all()
            or not registry.sample_lock_status.eq(LOCKED).all()):
        raise ValueError("Unexpected W13 locked sample keys")
    raw, support = {}, {}
    for site, matrix in matrices.items():
        receipt_name = {"oral": "004.json", "gut": "005.json"}[site]
        receipt = load_json(project / f"data_qc/{W20}/access_receipts/{receipt_name}")
        if receipt["source_sha256"] != digest(matrix):
            raise ValueError(f"W20 {site} source fingerprint changed")
        table = project_population(matrix, roles, KEY + ["site", "sample_id"] + taxa[site])
        check = table[KEY + ["sample_id"]].merge(
            registry.loc[registry.site.eq(site), KEY + ["sample_id"]],
            how="outer", on=KEY + ["sample_id"], indicator=True, validate="one_to_one",
        )
        if not table.site.eq(site).all() or not check["_merge"].eq("both").all():
            raise ValueError(f"Source {site} profile differs from the W13 same-visit lock")
        values = roles[KEY].merge(table[KEY + taxa[site]], on=KEY, how="left", validate="one_to_one")
        raw[site] = values[taxa[site]].to_numpy(float)
        matrix_train = roles[KEY].assign(matrix_row=np.arange(len(roles))).merge(
            discovery[KEY], on=KEY, validate="one_to_one",
        )
        if len(matrix_train):
            # The original W20 NPZ may encode rows absent from the selected matrix as all-NaN.
            np.testing.assert_allclose(raw[site][matrix_train.matrix_row], archived_raw[site], atol=1e-12, rtol=1e-10)
        present = np.isfinite(raw[site]).all(axis=1)
        if not ((raw[site][present] >= 0).all()
                and np.isclose(raw[site][present].sum(axis=1), 1, atol=.001, rtol=0).all()):
            raise ValueError(f"Invalid relative abundance for locked {site} profile")
        support[site] = present
    return raw, support


def outcome(project, people, project_population):
    path = project / "analysis/shared/cgm_visit_phenotypes_TRE_ONLY.parquet"
    manifest = load_json(project / "data_qc/w14_eligibility_20261029/final_artifact_manifest.json")
    records = [row for row in manifest if row["path"] == str(path)]
    if len(records) != 1 or records[0]["sha256"] != digest(path):
        raise ValueError("Registered W14 outcome fingerprint changed")
    cols = ["n_qualified_CGM_days", "outcome_id", "unit", "aggregation",
            "phenotype_eligible", "point_qc_verified", "value"]
    phen = project_population(path, people, KEY + cols)
    if (phen.duplicated(KEY).any() or not phen.outcome_id.eq("glucose_visit_equal_day_mean").all()
            or not phen.unit.eq("mg/dL").all() or not phen.aggregation.eq(
                "equal_qualified_day_mean_same_visit_no_food_overlap_requirement"
            ).all() or not phen.phenotype_eligible.eq(True).all() or not phen.point_qc_verified.eq(True).all()):
        raise ValueError("Unexpected registered CGM outcome metadata")
    member_cols = KEY + [FAMILY, "analysis_id"]
    membership = project_population(
        project / "freeze/module_membership_TRE_ONLY.parquet", people, member_cols,
        ds.field("analysis_id") == "D_Glu",
    )
    matched = people[KEY + [FAMILY]].merge(membership[KEY + [FAMILY]], on=KEY + [FAMILY], validate="one_to_one")
    keep = phen.loc[phen.n_qualified_CGM_days.ge(3), KEY + ["value"]].merge(matched[KEY], on=KEY, validate="one_to_one")
    return people[KEY].merge(keep, on=KEY, how="left", validate="one_to_one").value.to_numpy(float)
