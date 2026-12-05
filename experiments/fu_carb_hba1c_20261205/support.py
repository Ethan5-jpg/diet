"""Covariate derivations and clustered inference used in the verified TRE run."""

import numpy as np
import pandas as pd
from scipy import stats


PAIRS = ["activity_walking_10min_days_weekly", "activity_walking_minutes_daily",
         "activity_moderate_days_weekly", "activity_moderate_minutes_daily",
         "activity_vigorous_days_weekly", "activity_vigorous_minutes_daily"]


def _numeric(series, minimum=None, maximum=None):
    values = pd.to_numeric(series, errors="coerce")
    if minimum is not None:
        values = values.mask(values.lt(minimum))
    if maximum is not None:
        values = values.mask(values.gt(maximum))
    return values.astype(float)


def derive_smoking_status(current, past):
    """Derive current/former/never using the HPP questionnaire codes."""
    current_number = pd.to_numeric(current, errors="coerce")
    past_number = pd.to_numeric(past, errors="coerce")
    output = pd.Series(np.nan, index=current.index, dtype=object)
    output.loc[current_number.isin([1, 2])] = "current"
    not_current = current_number.eq(0)
    output.loc[not_current & past_number.isin([1, 2])] = "former"
    output.loc[not_current & past_number.isin([3, 4])] = "never"
    return output


def derive_physical_activity(lifestyle):
    """Return legacy UK Biobank-style summed activity in MET-hours/week.

    The HPP lifestyle fields mirror the UK Biobank walking/moderate/vigorous
    activity questions.  The legacy UK Biobank derivation handles an incomplete
    activity domain by setting BOTH fields of that domain to zero when the
    other two domains are complete.  If two or more domains are incomplete,
    the total remains missing.

    Daily duration is truncated at 180 min/day before MET weighting.

    Note
    ----
    The reference Diet-Gut-Liver paper labels physical activity as MET-h/day,
    but the replicated distribution matches the legacy UK Biobank quantity
    after converting summed MET-min/week to MET-h/week (divide by 60 only).
    We therefore preserve the mathematically correct unit here.
    """
    columns = {
        "walking": (
            "activity_walking_10min_days_weekly",
            "activity_walking_minutes_daily",
            3.3,
        ),
        "moderate": (
            "activity_moderate_days_weekly",
            "activity_moderate_minutes_daily",
            4.0,
        ),
        "vigorous": (
            "activity_vigorous_days_weekly",
            "activity_vigorous_minutes_daily",
            8.0,
        ),
    }

    work = pd.DataFrame(index=lifestyle.index)

    # Clean raw questionnaire values.
    for _, (days_column, minutes_column, _) in columns.items():
        work[days_column] = _numeric(
            lifestyle[days_column], minimum=0, maximum=7
        )
        work[minutes_column] = _numeric(
            lifestyle[minutes_column], minimum=0, maximum=1440
        )

    pair_complete = {
        name: work[days_column].notna() & work[minutes_column].notna()
        for name, (days_column, minutes_column, _) in columns.items()
    }

    legacy = work.copy()

    # Documented historical UK Biobank rule:
    # if one domain is incomplete while the other two are complete,
    # set both fields of the incomplete domain to zero.
    for name, (days_column, minutes_column, _) in columns.items():
        other_names = [other for other in columns if other != name]
        salvage = (
            ~pair_complete[name]
            & pair_complete[other_names[0]]
            & pair_complete[other_names[1]]
        )
        legacy.loc[salvage, [days_column, minutes_column]] = 0.0

    complete = legacy.notna().all(axis=1)

    met_min_week = pd.Series(0.0, index=lifestyle.index, dtype=float)

    for _, (days_column, minutes_column, met_weight) in columns.items():
        minutes = legacy[minutes_column].clip(upper=180)
        met_min_week = (
            met_min_week
            + met_weight * legacy[days_column] * minutes
        )

    met_h_week = met_min_week / 60.0
    return met_h_week.where(complete)


def slope(data, outcome, terms, effect):
    y = data[outcome].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(data)), data[terms].to_numpy(dtype=float)])
    inverse = np.linalg.pinv(x)
    beta = inverse @ y
    effect_index = terms.index(effect) + 1
    if not np.isclose((inverse @ x)[effect_index, effect_index], 1.0):
        raise ValueError("Effect coefficient is not estimable")
    rank = np.linalg.matrix_rank(x)
    code, levels = pd.factorize(data.split_unit_id, sort=False)
    groups = len(levels)
    if groups < 2 or len(y) <= rank or (code < 0).any():
        raise ValueError("Insufficient family clusters or residual degrees of freedom")
    influence = inverse[effect_index] * (y - x @ beta)
    group_scores = np.bincount(code, weights=influence, minlength=groups)
    correction = (groups / (groups - 1)) * ((len(y) - 1) / (len(y) - rank))
    se = np.sqrt(correction * np.square(group_scores).sum())
    est = beta[effect_index]
    radius = stats.t.ppf(.975, groups - 1) * se
    p = 2 * stats.t.sf(abs(est / se), groups - 1) if se else float(est == 0)
    return {"beta": float(est), "lo": float(est - radius), "hi": float(est + radius), "p": float(p)}
