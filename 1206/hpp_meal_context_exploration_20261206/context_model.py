"""Context branches for the locked HPP postmeal prediction comparison."""

import numpy as np

import refine_reference as ref
from audit_shift import PID, Y_PRE, original

INCUMBENT = "personal_reference"
BASES = (INCUMBENT, "same_day", "prior_diet", "state_dose", "combined")
INTERACTIONS = ("fiber_by_state", "fiber_by_carb", "prior_day_fiber", "current_carb")
WINNER = "clock_adjusted_short_history"
DIET = ["log_kcal_6h", "carb_fraction_6h", "fiber_density_6h", "log_kcal_24h", "fiber_density_24h"]


def same_day_reference(d, training):
    # The previous reading must precede the current meal by at least two hours.
    corrected = d[Y_PRE].to_numpy(float) - ref.premeal_trend(d, training)
    change = np.full(len(d), np.nan)
    for _, group in d.groupby([PID, "day"], sort=False):
        group = group.sort_values("start_utc", kind="stable")
        stamp = group.start_utc.to_numpy(float)
        rows = group.index.to_numpy()
        left = np.searchsorted(stamp, stamp-8*3600, side="left")
        right = np.searchsorted(stamp, stamp-2*3600, side="right")
        for j in np.flatnonzero(right > left):
            change[rows[j]] = corrected[rows[j]] - np.median(corrected[rows[left[j]:right[j]]])
    return change


def features(d, training):
    _, references = ref.history_features(d, training)
    relative, available = references[WINNER]
    same = same_day_reference(d, training)
    frame = d.assign(relative_premeal=relative, history_available=available,
                     same_day_deviation=same, log_kcal_6h=np.log1p(d.kcal_6h), log_kcal_24h=np.log1p(d.kcal_24h))
    cols = original.HOST + original.MEAL + ["pre_slope_per_min", "relative_premeal", "history_available"]
    x, missing = original.design(frame, cols, training)
    idx = {name: i for i, name in enumerate(cols)}
    carb, fiber, state, slope = (x[:, idx[k]] for k in ("carb", "fiber_density", "relative_premeal", "pre_slope_per_min"))
    state = np.where(available == 1, state, 0.)
    base = np.column_stack([np.ones(len(d)), x, x[:, [idx["carb"], idx["fiber_density"]]]**2, missing])
    sd, sd_missing = original.design(frame, ["same_day_deviation"], training)
    dd, dd_missing = original.design(frame, DIET, training)
    days, diet = np.column_stack([sd, sd_missing]), np.column_stack([dd, dd_missing])
    curve = np.column_stack([state**2, state*carb, state*slope, fiber*carb, state*fiber])
    designs = dict(
        personal_reference=base, same_day=np.column_stack([base, days]), prior_diet=np.column_stack([base, diet]),
        state_dose=np.column_stack([base, curve]), combined=np.column_stack([base, days, diet, curve]),
    )
    gut, _ = original.design(frame, original.TAXA, training)
    host, host_missing = original.design(frame, original.HOST, training)
    static = np.column_stack([np.ones(len(d)), host, host_missing])
    lag = np.where(np.isfinite(d.fiber_density_24h), dd[:, DIET.index("fiber_density_24h")], 0.)
    information = np.column_stack([np.isfinite(same), d.events_6h.gt(0), np.isfinite(d.fiber_density_24h), available])
    return designs, static, gut, fiber, carb, state, lag, diet, information


def fit(d, training, test, *, extras=True):
    designs, static, gut, fiber, carb, state, lag, diet, information = features(d, training)
    y = d[ref.Y].to_numpy(float)
    w = ref.weight(d)
    w = np.sqrt(w/w[training].sum())
    gf, gc, gs = gut*fiber[:, None], gut*carb[:, None], gut*state[:, None]
    estimated_base, scores = {}, {}
    for name, design in designs.items():
        beta = np.linalg.lstsq(design[training]*w[training, None], y[training]*w[training], rcond=None)[0]
        main = design@beta
        estimated_base[name] = main[test]
        if not extras:
            continue
        add_stool = original.correction(y-main, gut, static, training, w)
        base_stool = main+add_stool
        protected = np.column_stack([design, gut])
        base_fiber = base_stool + original.correction(y-base_stool, gf, protected, training, w)
        scores[name] = np.column_stack([main[test], base_stool[test], base_fiber[test]])
        if name not in (INCUMBENT, "combined"):
            continue
        # Control lower-order terms in the projection while retaining the fitted baseline predictions.
        base_protect = np.column_stack([protected, gf])
        additions = {
            "fiber_by_state": (gf*state[:, None], np.column_stack([base_protect, gs, state*fiber])),
            "fiber_by_carb": (gf*carb[:, None], np.column_stack([base_protect, gc, carb*fiber])),
            "prior_day_fiber": (gut*lag[:, None], np.column_stack([base_protect, diet])),
            "current_carb": (gc, base_protect),
        }
        for key, (z, protect) in additions.items():
            add = .5*original.correction(y-base_fiber, z, protect, training, w)
            scores[name+"__"+key] = (base_fiber+add)[test]
    return estimated_base, scores, information[test]
