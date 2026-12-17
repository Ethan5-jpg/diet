"""Check profile outputs under private W, or resume after the main workflow.

    python -B profiles/verify_runs.py
    python -B profiles/verify_runs.py --compare /absolute/second/W
    python -B profiles/verify_runs.py --run-missing

The default is read-only. Resume launches scripts only for absent directories.
An incomplete or modified output directory is never replaced. Comparisons
cover the profile extensions only, excluding logs and previous archives.
Use replay/check_bundle.py to check the preceding workflow independently.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256,file_digest
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SOURCE=Path(__file__).resolve().parent
BASE=SOURCE.parent
sys.path.insert(0,str(BASE))
import integrity


@dataclass(frozen=True)
class Job:
    script:str
    folder:str
    parent:str=""
    files:tuple=()
    record:str="estimates.json"
    code:str="code"


# Topological order also covers cross-checks which read previous estimates.
JOBS=(
    Job("sweep","profiles",files=("individual","domains"),record="checks.json"),
    Job("lipid_sets","lipid_sets",files=("classes","ablation"),record="checks.json",code="source"),
    Job("attenuation","upf_adjustment","lipid_sets",code="source"),
    Job("nested","upf_nested","attenuation",code="source"),
    Job("paired","paired_profiles","sweep",record="results.json"),
    Job("sharing","constraint_axes"),
    Job("repeated","diet_changes","sharing"),
    Job("crossfit","matched_profiles","sharing"),
    Job("time_panel","time_panel"),
    Job("history","earlier_tg"),
    Job("resampling","resampling"),
    Job("forecast","forecast"),
    Job("cgm_field","cgm_field"),
    Job("glucose","glucose","cgm_field"),
    Job("variability","variability","glucose"),
    Job("transport","transport","sweep"),
    Job("follow_profiles","follow_profiles","sweep"),
    Job("pressure_parts","pressure_parts","sweep"),
    Job("balanced","balanced","sweep"),
    Job("heart","heart","pressure_parts"),
    Job("patterns","patterns","heart"),
    Job("split_diet","split_diet","patterns"),
    Job("retrain_changes","retrain_changes","split_diet"),
    Job("complexity","complexity","split_diet"),
    Job("contrast_boot","contrast_boot","complexity"),
    Job("contrast_time","contrast_time","complexity"),
    Job("direction","direction","contrast_time"),
    Job("paired_history","paired_history","contrast_time"),
    Job("components","components","paired_history"),
    Job("diary_error","diary_error","components"),
    Job("fiber_calendar","fiber_calendar","sweep"),
    Job("fiber_forward","fiber_forward","fiber_calendar"),
    Job("fiber_anchor","fiber_anchor","fiber_forward"),
    Job("fiber_lag","fiber_lag","fiber_forward"),
    Job("fiber_partition","fiber_partition","fiber_anchor"),
    Job("fiber_echo","fiber_echo","fiber_lag"),
    Job("fiber_refits","fiber_refits","fiber_echo"),
    Job("fiber_brackets","fiber_brackets","sweep"),
    Job("fiber_tags","fiber_tags","sweep"),
    Job("fiber_markers","fiber_markers","fiber_brackets"),
    Job("fiber_neighbors","fiber_neighbors","fiber_tags"),
    Job("fiber_bridge","fiber_bridge","fiber_anchor"),
    Job("fiber_tracking","fiber_tracking","fiber_forward"),
    Job("fiber_units","fiber_units","fiber_forward"),
    Job("fiber_sites","fiber_sites","fiber_partition"),
    Job("fiber_increment","fiber_increment","fiber_partition"),
    Job("fiber_coverage","fiber_coverage","fiber_partition"),
    Job("fiber_waist","fiber_waist","fiber_forward"),
    Job("fiber_serial","fiber_serial","fiber_partition"),
    Job("fiber_lab_visits","fiber_lab_visits","fiber_forward"),
    Job("fiber_nmr","fiber_nmr","fiber_bridge"),
    Job("fiber_constraints","fiber_constraints","fiber_partition"),
    Job("fiber_deltas","fiber_deltas","fiber_tracking"),
    Job("fiber_resolution","fiber_resolution","fiber_constraints"),
    Job("fiber_taxa","fiber_taxa","fiber_resolution"),
    Job("fiber_balances","fiber_balances","fiber_taxa"),
    Job("fiber_clock_swap","fiber_clock_swap","fiber_lag"),
    Job("fiber_preexposure","fiber_preexposure","fiber_partition"),
    Job("fiber_nonlinear","fiber_nonlinear","fiber_constraints"),
    Job("fiber_calibration","fiber_calibration","fiber_nmr"),
    Job("fiber_middle","fiber_middle","fiber_preexposure"),
    Job("fiber_reversal","fiber_reversal","fiber_clock_swap"),
    Job("fiber_joint_refit","fiber_joint_refit","fiber_preexposure"),
    Job("fiber_assay_dates","fiber_assay_dates","fiber_anchor"),
    Job("fiber_paired_panel","fiber_paired_panel","fiber_increment"),
    Job("fiber_pca","fiber_pca","fiber_preexposure"),
    Job("fiber_detection","fiber_detection","fiber_pca"),
    Job("fiber_multiplicity","fiber_multiplicity","fiber_detection"),
    Job("serum_cohort","serum_cohort","fiber_assay_dates"),
    Job("serum_exposure","serum_exposure","serum_cohort"),
    Job("serum_forward","serum_forward","serum_exposure"),
    Job("serum_intervals","serum_intervals","serum_forward"),
    Job("serum_refit","serum_refit","serum_forward"),
    Job("serum_sensitivity","serum_sensitivity","serum_intervals"),
    Job("serum_species","serum_species","serum_forward"),
    Job("serum_history","serum_history","serum_sensitivity"),
    Job("serum_diaries","serum_diaries","serum_intervals"),
    Job("serum_scales","serum_scales","serum_species"),
    Job("serum_comparators","serum_comparators","serum_forward"),
    Job("serum_intervention","serum_intervention","serum_sensitivity"),
    Job("serum_omnibus","serum_omnibus","serum_forward"),
    Job("serum_sites","serum_sites","serum_forward"),
    Job("serum_prediction","serum_prediction","serum_intervention"),
    Job("serum_foods","serum_foods","serum_sensitivity"),
    Job("serum_extension","serum_extension","serum_exposure"),
    Job("serum_specificity","serum_specificity","serum_foods"),
    Job("serum_order_refit","serum_order_refit","serum_refit"),
    Job("serum_calibration","serum_calibration","serum_diaries"),
    Job("serum_clinical","serum_clinical","serum_extension"),
    Job("serum_acquisition","serum_acquisition","serum_extension"),
    Job("serum_entry","serum_entry","serum_clinical"),
    Job("serum_orthogonal_assay","serum_orthogonal_assay","serum_clinical"),
    Job("serum_legacy","serum_legacy","serum_forward"),
    Job("serum_coupling","serum_coupling","serum_intervals"),
    Job("serum_persistence","serum_persistence","serum_intervention"),
    Job("serum_separate","serum_separate","serum_refit"),
    Job("serum_halves","serum_halves","serum_persistence"),
    Job("serum_transport","serum_transport","serum_orthogonal_assay"),
    Job("serum_selection","serum_selection","serum_intervention"),
    Job("serum_change_score","serum_change_score","serum_intervention"),
    Job("serum_overlap","serum_overlap","serum_selection"),
    Job("serum_shared_score","serum_shared_score","serum_change_score"),
    Job("serum_overlap_refit","serum_overlap_refit","serum_overlap"),
    Job("serum_confounding","serum_confounding","serum_intervention"),
    Job("serum_prior_panel","serum_prior_panel","serum_halves"),
    Job("serum_multiplicity","serum_multiplicity","fiber_multiplicity"),
)


def require(condition,label):
    if not condition:
        raise ValueError(label)


def digest(file):
    require(not file.is_symlink() and file.is_file() and file.stat().st_size>0,"missing file or symlink "+file.name)
    with file.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def reject(token):
    raise ValueError("invalid JSON number")


def finite(token):
    v=float(token)
    require(math.isfinite(v),"non-finite JSON number")
    return v


def distinct(pairs):
    result=dict(pairs)
    require(len(result)==len(pairs),"duplicate JSON key")
    return result


def check_job(root,job,code,done,base):
    folder=root/job.folder
    require(folder.is_dir() and not folder.is_symlink(),"missing or linked directory "+job.folder)
    expected={job.record,*(k+".parquet" for k in job.files)}
    require({x.name for x in folder.iterdir()}==expected,"unexpected file set "+job.folder)
    out={k:digest(folder/k) for k in sorted(expected)}
    item=json.loads((folder/job.record).read_bytes(),parse_constant=reject,parse_float=finite,
                    object_pairs_hook=distinct)
    require(isinstance(item,dict) and item.get(job.code)==code[job.script],"stale source "+job.script)
    if job.parent:
        require(job.parent in done and item.get("parent")==done[job.parent],"stale parent "+job.script)
    if job.script=="sweep":
        require(item.get("base")==base,"core code changed")
    elif job.script=="lipid_sets":
        require(item.get("base")==code["sweep"],"lipid input code")
    elif not job.parent or job.script=="variability":
        require(item.get("sweep")==code["sweep"],"sweep source "+job.script)
    if job.script in ("balanced","retrain_changes","contrast_boot","direction","diary_error"):
        require(item.get("resampling")==code["resampling"],"resampling source")
    if job.script=="diary_error":
        require(item.get("bootstrap_source")==code["contrast_boot"],"diary bootstrap source")
    if job.script=="serum_extension":
        require(item.get("forward")==code["serum_forward"],"serum scoring algorithm")
    if job.script=="serum_coupling":
        require(item.get("timing")==code["serum_acquisition"],"collection hour method")
    if job.script=="serum_multiplicity":
        require(item.get("inputs")=={k:v for k,v in done.items() if k.startswith("serum_")},
                "serum testing sources")
    if job.script=="serum_prior_panel":
        require(item.get("species")==done["serum_species"],"prior class contributions")
    if job.script=="serum_overlap_refit":
        require(item.get("refit")==done["serum_refit"],"score refit method")
    if job.script=="serum_shared_score":
        require(item.get("refit")==done["serum_refit"],"shared score resampling")
    if job.script=="serum_change_score":
        require(item.get("tracking")==done["fiber_tracking"] and
                item.get("resampling")==code["resampling"],"change training sources")
    if job.script=="serum_selection":
        require(item.get("population")==code["serum_extension"] and
                item.get("baseline")==code["serum_diaries"],"selection sources")
    if job.script=="serum_transport":
        require(item.get("clinical")==done["serum_clinical"] and
                item.get("intervals")==code["serum_intervals"],"assay reference scores")
    if job.script=="serum_halves":
        require(item.get("species")==done["serum_species"],"score partition")
    if job.script=="serum_separate":
        require(item.get("resampling")==code["resampling"] and
                item.get("ordered")==done["serum_order_refit"],"separate training methods")
    if job.script=="serum_persistence":
        require(item.get("refit")==done["serum_order_refit"],"strict order reference")
    if job.script=="serum_legacy":
        require(item.get("legacy")==done["fiber_anchor"] and
                item.get("intervals")==code["serum_intervals"],"earlier projections")
    if job.script=="serum_orthogonal_assay":
        require(item.get("calibration")==code["fiber_calibration"] and
                item.get("diaries")==code["serum_diaries"],"cross-assay calibration sources")
    if job.script=="serum_acquisition":
        require(item.get("echo")==code["fiber_echo"] and
                item.get("timing")==done["serum_forward"],"acquisition inputs")
    if job.script=="serum_clinical":
        require(item.get("order_code")==code["serum_order_refit"] and
                item.get("sensitivity")==code["serum_sensitivity"],"clinical sources")
    if job.script=="serum_calibration":
        require(item.get("order_code")==code["serum_order_refit"] and
                item.get("foods")==done["serum_foods"],"questionnaire calibration")
    if job.script=="serum_order_refit":
        require(item.get("intervention")==done["serum_intervention"] and
                item.get("foods")==done["serum_foods"],"order refit inputs")
    if job.script=="serum_specificity":
        require(item.get("resampling")==code["resampling"] and
                item.get("parallel")==code["fiber_sites"],"specificity sources")
    if job.script=="serum_sites":
        require(item.get("sites")==code["fiber_sites"] and item.get("sensitivity")==code["serum_sensitivity"],
                "comparison definitions")
    if job.script=="serum_omnibus":
        require(item.get("sensitivity")==code["serum_sensitivity"],"adjustment controls")
    if job.script=="serum_comparators":
        require(item.get("controls")==code["serum_sensitivity"] and item.get("intervals")==code["serum_intervals"],
                "paired benchmarking")
    if job.script=="serum_species":
        require(item.get("classes")==code["lipid_sets"] and item.get("axes")==code["fiber_tags"],
                "lipid definitions")
    if job.script=="serum_refit":
        require(item.get("intervals")==code["serum_intervals"] and item.get("joint")==code["fiber_joint_refit"],
                "bootstrap code")
    if job.script=="serum_forward":
        require(item.get("anchor")==done["fiber_anchor"] and item.get("forward")==done["fiber_forward"],
                "source projections")
    if job.script=="fiber_multiplicity":
        require(item.get("inputs")=={k:v for k,v in done.items() if k.startswith("fiber_")},
                "multiple testing sources")
    if job.script=="fiber_paired_panel":
        require(item.get("preexposure")==done["fiber_preexposure"],"diagnostic anchors")
    if job.script=="fiber_joint_refit":
        require(item.get("resampling")==code["resampling"] and
                item.get("markers")==done["fiber_markers"],"family refit sources")
    if job.script=="fiber_reversal":
        require(item.get("preexposure")==done["fiber_preexposure"],"calendar anchors")
    if job.script=="fiber_middle":
        require(item.get("markers")==done["fiber_markers"],"fixed candidate list")
    if job.script=="fiber_preexposure":
        require(item.get("brackets")==code["fiber_brackets"] and
                item.get("coverage")==code["fiber_coverage"],"time contrast sources")
    if job.script=="fiber_clock_swap":
        require(item.get("partition")==done["fiber_partition"] and
                item.get("parallel")==code["fiber_sites"],"clock comparison sources")
    if job.script=="fiber_taxa":
        require(item.get("deltas")==done["fiber_deltas"],"transition definitions")
    if job.script=="fiber_deltas":
        require(item.get("partition")==done["fiber_partition"],"paired DXA definitions")
    if job.script=="fiber_constraints":
        require(item.get("resampling")==code["resampling"] and
                item.get("sharing")==code["sharing"],"projection constraints")
    if job.script=="fiber_increment":
        require(item.get("forecast")==code["forecast"],"prediction utilities")
    if job.script=="fiber_units":
        require(item.get("partition")==done["fiber_partition"],"DXA transforms")
    if job.script=="fiber_tracking":
        require(item.get("resampling")==code["resampling"] and
                item.get("repeats")==code["repeated"],"repeated diet source")
    if job.script=="fiber_markers":
        require(item.get("forward")==done["fiber_forward"],"marker timing")
    if job.script=="fiber_brackets":
        require(item.get("calendar")==code["fiber_calendar"] and
                item.get("complexity")==code["complexity"],"comparison sources")
    if job.script=="fiber_refits":
        require(item.get("resampling")==code["resampling"] and
                item.get("partition")==done["fiber_partition"],"fiber refit sources")
    if job.script=="components":
        require(item.get("full")==done["complexity"],"matched sample estimates")
    if job.script=="paired_history":
        require(item.get("adjustment")==code["attenuation"],"adjustment source")
    if job.script=="contrast_time":
        require(item.get("bootstrap_source")==code["contrast_boot"] and
                item.get("time_source")==code["time_panel"],"time control dependencies")
    for k in job.files:
        require(item.get(k)==out[k+".parquet"],"stale table "+k)
    done[job.script]=out[job.record]
    return {job.folder+"/"+k:v for k,v in out.items()}


def validate_root(root):
    require(root.is_absolute() and root.is_dir() and not root.is_symlink()
            and not root.resolve().is_relative_to(BASE.parent),"separate private work directory required")


def audit(root,base,run_missing=False,jobs=JOBS,source=SOURCE):
    validate_root(root)
    code={j.script:digest(source/(j.script+".py")) for j in jobs}
    require(len(code)==len({j.folder for j in jobs})==len(jobs),"duplicate job")
    done,tree={},{}
    for job in jobs:
        folder=root/job.folder
        if run_missing and not folder.is_symlink() and not folder.exists():
            print("RUN",job.script,flush=True)
            subprocess.run([sys.executable,"-B","-u",str(source/(job.script+".py"))],check=True,
                           cwd=BASE,env=dict(os.environ,W=str(root)))
        tree.update(check_job(root,job,code,done,base))
    return tree


def compare(left,right):
    changes=sorted(k for k in set(left)|set(right) if left.get(k)!=right.get(k))
    require(not changes,"different files "+", ".join(changes))
    return sha256(json.dumps(left,sort_keys=True).encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group()
    g.add_argument("--compare",type=Path)
    g.add_argument("--run-missing",action="store_true")
    args=ap.parse_args()
    os.umask(0o077)
    base=integrity.verify(BASE)
    for key in ("panel_ranks","specificity"):
        integrity.verify(BASE/key)
    left=Path(os.environ["W"])
    roots=[left]
    if args.compare:
        roots.append(args.compare)
    for root in roots:
        validate_root(root)
        integrity.candidate_lock(root/"discovery/selection.json")
        require((root/"exploratory/layers.parquet").is_file(),"complete the main workflow first")
    if args.compare:
        require(not left.samefile(args.compare),"must compare distinct workspaces")
    first=audit(left,base,args.run_missing)
    print("VERIFIED",len(JOBS),"jobs",len(first),"files",flush=True)
    if args.compare:
        other=audit(args.compare,base)
        print("IDENTICAL",len(other),compare(first,other),flush=True)


if __name__=="__main__":
    main()
