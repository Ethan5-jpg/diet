"""Record analysis families, time support and controls before interaction tests.

Primary scope: the three continuous stool summaries crossed with fiber,
for two later outcomes (Holm 6). Independent questions about conditional
follow-up and observed change are also included in a broader Holm 18.
Each marker is tested separately, on a linear scale, with both main terms.
Use full pre-stool adjustment for diary DXA, scheduled adjustment for the
smaller strict serum sample. Paired analyses use the stool-time prior.
Check time reversals, curvature, high vs low indirect contrasts, and later
diet after the first stool separately. A stool following the first diet
can serve as an associational interaction variable, not a pretreatment one.
"""
import study_io as io
import fiber_partition as part
import fiber_forward as f
import serum_forward as sf
import serum_intervention as iv
import serum_cohort as co
from study_io import FAM, check


def count(mask):
    n = int(mask.sum())
    return n if n >= 10 else "<10"


def clock(t, end, start, last, second):
    check(t.index.equals(end.index) and (t.gut_date < end).all(), "follow-up clock")
    q = co.survey(t, co.AWAY)
    valid = (q.question > t.gut_date) & q.nfood.ge(co.MIN_FOODS) & ~q.repeat_form
    diary = (start > t.gut_date) & last.ge(start)
    paired = valid & q.question.lt(end)
    return dict(n=len(t), families=int(t[FAM].nunique()), days=float((end-t.gut_date).dt.days.median()),
                later_question=count(valid), question_before_Y=count(paired),
                question_at_Y=count(valid & q.question.eq(end)),
                later_diary=count(diary), diary_before_Y=count(diary & last.lt(end)),
                before_stool2=count(second.gt(end)),
                M1_Q2_M2_Y=count(paired & q.question.lt(second) & second.lt(end)))


def main():
    io.preflight()
    print("PARENT", io.BASE_HASH, flush=True)
    d, cal, tr, ev, _, spec = f.input_data()
    z = cal["fatmass"]
    coverage = {}
    for key, ref in (("later", ""), ("paired", "stool"), ("prediary", "diary")):
        u = d.loc[part.support(d, cal, ref)]
        check(u["last"].lt(u.gut_date).all(), "diary order")
        coverage[key] = clock(u, z.later_date.loc[u.index], u.r_first, u.r_last, u.r_gut_date)
        print("DXA", key, coverage[key], flush=True)
    check([w["n"] for w in coverage.values()] == [1473,389,170], "diary DXA cohort replay")
    t, _, meta, parts = sf.locked()
    v = t.loc[iv.strict(t)]
    check(len(v) == 133 and v[FAM].nunique() == 128 and meta["fields"] == 118, "serum cohort replay")
    # Logged follow-up days may be unavailable in the diary-selected roster.
    from features import FOOD
    from inventory import read, date, PID, DAY
    rows = read(FOOD, DAY+["fiber_eligible","energy_eligible"], v)
    rows = rows.loc[rows.research_stage.eq(co.AWAY) & rows.cohort.eq("10k") &
                    rows.fiber_eligible & rows.energy_eligible].copy()
    rows["date"] = date(rows.date)
    spans = rows.groupby(PID).date.agg(["min","max","nunique"]).reindex(v.index)
    ok = spans["nunique"].ge(3) & (spans["max"]-spans["min"]).dt.days.lt(90)
    coverage["serum"] = clock(v, v.y1, spans["min"].where(ok), spans["max"].where(ok), v.gut2_date)
    print("SERUM", coverage["serum"], flush=True)
    io.save(__file__, coverage)


if __name__ == "__main__":
    main()
