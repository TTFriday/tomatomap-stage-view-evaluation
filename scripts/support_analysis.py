# -*- coding: utf-8 -*-
"""Support-aware analyses, all CPU-only, derived from archived outputs.

Inputs (read-only):
  tables/T10_class_stage_matrix.csv          class x bucket x camera x run AP/support
  tables/T17_stage_view.csv                  fixed-class stage-view estimates
  tables/T18_matched_view_intervals.csv      paired plant-bootstrap intervals
  tables/T16_support_sensitivity.csv         threshold sensitivity
  work/tm_yolo/runs/<proto>/<run>/eval_bbch_bucket__last_perclass2.json
  work/tm_yolo/splits/<proto>.csv            partition membership + stage + plant

Outputs (new files only, written to tables/ unless TOMATOMAP_OUT_TABLES is set):
  P1_decomposition.csv          exact three-term identity for every macro-average contrast
  P2_fallback_contamination.csv closed-form scalar-fill contamination on real subsets
  P3_localisation_index.csv     L = 1 - AP50_95/AP50 per class/domain
  P4_domain_shift_arms.csv      held-out-stage / temporal / stratified arm populations + estimates
  P5_cross_architecture.csv     yolo11n vs yolo11s fixed-class profiles
  P6_retention_gap.csv          permissive vs strict retention gap

Nothing here re-trains, re-validates or modifies any archived eval_*.csv.
"""
import csv
import json
import math
import os
import sys
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

def _find_root(start):
    """Walk up to the package root, identified by the archived master matrix.

    Works from scripts/ in a checkout and from any nested working directory,
    so no absolute path is ever needed.
    """
    d = os.path.abspath(start)
    while True:
        if os.path.isfile(os.path.join(d, "tables", "T10_class_stage_matrix.csv")):
            return d
        up = os.path.dirname(d)
        if up == d:
            raise SystemExit("could not locate the package root (tables/"
                             "T10_class_stage_matrix.csv not found above %s)"
                             % os.path.abspath(start))
        d = up


ROOT = _find_root(os.path.dirname(os.path.abspath(__file__)))
# Set TOMATOMAP_OUT_TABLES to redirect the CSVs; default is the package tables/ directory.
OUT = os.environ.get("TOMATOMAP_OUT_TABLES") or os.path.join(ROOT, "tables")
os.makedirs(OUT, exist_ok=True)

CLASSES = ["leaf", "batch of flowers", "batch of fruits", "whole plant",
           "rispe", "axillary shoot", "shoot"]
REPRODUCTIVE = ["rispe", "batch of flowers", "batch of fruits"]
BUCKETS = ["bbch_10_19", "bbch_20_29", "bbch_50_59",
           "bbch_60_69", "bbch_70_79", "bbch_80_89"]
LABEL = {"bbch_10_19": "13-19", "bbch_20_29": "20-29", "bbch_50_59": "51-59",
         "bbch_60_69": "60-69", "bbch_70_79": "70-79", "bbch_80_89": "80-89"}
CAMS = ["cam1_bottom45", "cam2_horizontal90", "cam3_tilttop135", "cam4_vertical180"]
MAIN_RUNS = {
    "random_img": "random_img__yolo11s__img800__e60__b16__b1",
    "per_set": "per_set__yolo11s__img800__e60__b16__b1",
    "per_plant": "per_plant__yolo11s__img800__e60__b16__b1",
}
EXTRA_RUNS = {
    "stage_holdout": "stage_holdout__yolo11s__img800__e60__b16__b1",
    "stage_holdout_rev": "stage_holdout_rev__yolo11s__img800__e60__b16__rev",
    "temporal_fwd": "temporal_fwd__yolo11s__img800__e60__b16__b1",
    "temporal_rev": "temporal_rev__yolo11s__img800__e60__b16__b1",
    "stage_strat": "stage_strat__yolo11s__img800__e60__b16__b1",
}
NANO_RUNS = {
    "random_img": "random_img__yolo11n__img640__e200__b16__off_n640",
    "per_plant": "per_plant__yolo11n__img640__e200__b16__off_n640",
}
METRICS = ["AP50", "AP50_95"]


def f(x):
    if x is None or x == "" or x == "nan":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def load_matrix():
    p = os.path.join(ROOT, "tables", "T10_class_stage_matrix.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    idx = {}
    for r in rows:
        k = (r["run"], r["cam"], r["cls"], r["bucket"])
        idx[k] = {"support": f(r["support"]), "AP50": f(r["AP50"]),
                  "AP50_95": f(r["AP50_95"]), "protocol": r["protocol"]}
    return idx


def load_scalars(run):
    p = os.path.join(ROOT, "work", "tm_yolo", "runs", run.split("__")[0], run,
                     "eval_bbch_bucket__last_perclass2.json")
    if not os.path.exists(p):
        return {}
    d = json.load(open(p, encoding="utf-8"))
    out = {}
    for k, g in d["groups"].items():
        cam, bucket = k.split("|")
        out[(cam, bucket)] = g
    return out


def present(idx, run, cam, bucket, tau=0):
    """Classes with ground truth (support > 0, or >= tau) and their AP values."""
    ap = {m: {} for m in METRICS}
    sup = {}
    for c in CLASSES:
        e = idx.get((run, cam, c, bucket))
        if e is None:
            continue
        s = e["support"]
        if s is not None and s > 0 and s >= tau:
            sup[c] = s
            for m in METRICS:
                if e[m] is not None:
                    ap[m][c] = e[m]
    return ap, sup


def macro(vals):
    return sum(vals) / len(vals) if vals else None


def write_csv(name, header, rows):
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print("[out] %-32s %d rows" % (name, len(rows)))
    return p


# ---------------------------------------------------------------- Part B
def decomposition(idx):
    """Exact identity:
        M_h - M_g = (Abar_C,h - Abar_C,g)
                    + w_in * (Abar_Eh,h - Abar_C,h)
                    - w_out * (Abar_Eg,g - Abar_C,g)
    with C = P_g & P_h, Eh = P_h \\ P_g, Eg = P_g \\ P_h,
    w_in = |Eh|/|P_h|, w_out = |Eg|/|P_g|.
    """
    rows = []
    maxres = 0.0
    pairs = [(BUCKETS[i], BUCKETS[i + 1]) for i in range(len(BUCKETS) - 1)]
    pairs += [("bbch_50_59", "bbch_80_89"), ("bbch_10_19", "bbch_80_89"),
              ("bbch_60_69", "bbch_80_89")]
    for tau in (0, 20):
      for proto, run in MAIN_RUNS.items():
        for cam in CAMS:
            for g, h in pairs:
                apg, sg = present(idx, run, cam, g, tau)
                aph, sh = present(idx, run, cam, h, tau)
                if not sg or not sh:
                    continue
                Pg, Ph = set(sg), set(sh)
                C, Eg, Eh = Pg & Ph, Pg - Ph, Ph - Pg
                for m in METRICS:
                    if len(apg[m]) != len(Pg) or len(aph[m]) != len(Ph):
                        continue
                    Mg = macro(list(apg[m].values()))
                    Mh = macro(list(aph[m].values()))
                    # Sorted iteration: set order depends on the string hash seed,
                    # and summation order is the only thing that can move these
                    # averages in the last bits. The identity is algebraic, so the
                    # terms are unaffected; only the residual becomes reproducible.
                    aCg = macro([apg[m][c] for c in sorted(C)]) if C else None
                    aCh = macro([aph[m][c] for c in sorted(C)]) if C else None
                    aEg = macro([apg[m][c] for c in sorted(Eg)]) if Eg else None
                    aEh = macro([aph[m][c] for c in sorted(Eh)]) if Eh else None
                    w_out = len(Eg) / len(Pg)
                    w_in = len(Eh) / len(Ph)
                    shared = (aCh - aCg) if C else 0.0
                    entry = w_in * (aEh - aCh) if Eh else 0.0
                    exit_ = -w_out * (aEg - aCg) if Eg else 0.0
                    recon = shared + entry + exit_
                    delta = Mh - Mg
                    res = abs(recon - delta)
                    maxres = max(maxres, res)
                    rows.append([proto, cam, tau, LABEL[g], LABEL[h], m,
                                 len(Pg), len(Ph), len(C), len(Eg), len(Eh),
                                 "%.10f" % Mg, "%.10f" % Mh, "%.10f" % delta,
                                 "%.10f" % shared, "%.10f" % entry, "%.10f" % exit_,
                                 "%.10f" % w_in, "%.10f" % w_out,
                                 "%.2e" % res,
                                 ";".join(sorted(C)), ";".join(sorted(Eg)), ";".join(sorted(Eh))])
    print("[check] decomposition max residual = %.3e" % maxres)
    assert maxres < 1e-9, "identity failed"
    write_csv("P1_decomposition.csv",
              ["protocol", "camera", "support_threshold", "start_bucket", "end_bucket", "metric",
               "n_present_start", "n_present_end", "n_shared", "n_exit", "n_entry",
               "M_start", "M_end", "delta_M", "shared_performance_term",
               "entry_composition_term", "exit_composition_term",
               "w_entry", "w_exit", "residual", "shared_classes",
               "exit_classes", "entry_classes"], rows)
    return rows


# ---------------------------------------------------------------- Part C
def contamination(idx):
    """Ultralytics maps[] fills absent classes with the group scalar mAP50-95.
    Naive subset mean N(T) = (sum_{T&P} A + |T\\P| * m) / |T|.
    Support-aware mean S(T) = mean over T&P, undefined when T&P empty.
    """
    rows = []
    subsets = {"reproductive_organs": REPRODUCTIVE,
               "all_seven_classes": CLASSES,
               "shoot_organs": ["axillary shoot", "shoot"],
               "leaf_and_whole_plant": ["leaf", "whole plant"]}
    for proto, run in MAIN_RUNS.items():
        sc = load_scalars(run)
        for cam in CAMS:
            for b in BUCKETS:
                g = sc.get((cam, b))
                if g is None:
                    continue
                m = g["mAP50_95"]
                ap, sup = present(idx, run, cam, b)
                A = ap["AP50_95"]
                for name, T in subsets.items():
                    Tp = [c for c in T if c in A]
                    Tna = [c for c in T if c not in A]
                    naive = (sum(A[c] for c in Tp) + len(Tna) * m) / len(T)
                    aware = macro([A[c] for c in Tp]) if Tp else None
                    err = (naive - aware) if aware is not None else None
                    rows.append([proto, cam, LABEL[b], name, len(T), len(Tp), len(Tna),
                                 "%.6f" % m, "%.6f" % naive,
                                 ("%.6f" % aware) if aware is not None else "undefined",
                                 ("%.6f" % err) if err is not None else "fabricated",
                                 ";".join(Tna), int(g["n_class_with_gt"])])
    write_csv("P2_fallback_contamination.csv",
              ["protocol", "camera", "bucket", "reported_subset", "subset_size",
               "n_with_gt", "n_without_gt", "group_scalar_mAP50_95",
               "naive_maps_mean", "support_aware_mean", "error",
               "absent_classes_filled", "n_class_with_gt_in_group"], rows)
    return rows


# ---------------------------------------------------------------- Part D
def localisation(idx):
    rows = []
    allruns = dict(MAIN_RUNS)
    allruns.update(EXTRA_RUNS)
    for proto, run in allruns.items():
        for cam in CAMS:
            for b in BUCKETS:
                ap, sup = present(idx, run, cam, b)
                for c in CLASSES:
                    a50 = ap["AP50"].get(c)
                    a95 = ap["AP50_95"].get(c)
                    if a50 is None or a95 is None or a50 <= 0:
                        continue
                    L = 1.0 - a95 / a50
                    rows.append([proto, cam, LABEL[b], c, int(sup[c]),
                                 "%.6f" % a50, "%.6f" % a95, "%.6f" % L])
    write_csv("P3_localisation_index.csv",
              ["protocol", "camera", "bucket", "class", "support",
               "AP50", "AP50_95", "localisation_index_L"], rows)
    return rows


def retention_gap():
    p = os.path.join(ROOT, "tables", "T18_matched_view_intervals.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    by = defaultdict(dict)
    for r in rows:
        if r["comparison"].endswith("_retention_vs_cam2"):
            cam = r["comparison"].replace("_retention_vs_cam2", "")
            by[cam][r["metric"]] = r
    out = []
    for cam, d in by.items():
        if "AP50" in d and "AP50_95" in d:
            a, b = float(d["AP50"]["point"]), float(d["AP50_95"]["point"])
            out.append([cam, "%.6f" % a, "%.6f" % b, "%.6f" % (a - b),
                        d["AP50"]["ci_lo"], d["AP50"]["ci_hi"],
                        d["AP50_95"]["ci_lo"], d["AP50_95"]["ci_hi"]])
    write_csv("P6_retention_gap.csv",
              ["camera", "retention_AP50", "retention_AP50_95", "gap",
               "AP50_ci_lo", "AP50_ci_hi", "AP50_95_ci_lo", "AP50_95_ci_hi"], out)
    return out


# ---------------------------------------------------------------- Part E
def arm_populations():
    rows = []
    protos = list(MAIN_RUNS) + list(EXTRA_RUNS)
    for proto in protos:
        p = os.path.join(ROOT, "work", "tm_yolo", "splits", proto + ".csv")
        if not os.path.exists(p):
            continue
        rr = list(csv.DictReader(open(p, encoding="utf-8-sig")))
        for split in ["train", "test"]:
            sub = [r for r in rr if r["split"] == split]
            cam2 = [r for r in sub if r["cam"] == "cam2_horizontal90"]
            stages = sorted({int(r["bbch_stage"]) for r in cam2 if r["bbch_stage"]})
            plants = {r["plant_id"] for r in cam2}
            sets = {r["image_set_id"] for r in cam2}
            rows.append([proto, split, len(sub), len(cam2), len(plants), len(sets),
                         len(stages), (min(stages) if stages else ""),
                         (max(stages) if stages else ""),
                         ";".join(str(s) for s in stages)])
    write_csv("P4_arm_populations.csv",
              ["protocol", "split", "n_images_all_cams", "n_images_cam2",
               "n_plants_cam2", "n_image_sets_cam2", "n_stages_cam2",
               "min_stage", "max_stage", "observed_stages"], rows)
    return rows


def domain_shift(idx):
    """Fixed leaf/whole-plant estimates per arm, plus the stage-overlap contrast
    against per_set on the same bucket label (different populations: descriptive)."""
    rows = []
    fixed = ["leaf", "whole plant"]
    ps = MAIN_RUNS["per_set"]
    for proto, run in list(EXTRA_RUNS.items()) + list(MAIN_RUNS.items()):
        for b in BUCKETS:
            ap, sup = present(idx, run, "cam2_horizontal90", b)
            if not all(c in ap["AP50"] for c in fixed):
                continue
            a50 = macro([ap["AP50"][c] for c in fixed])
            a95 = macro([ap["AP50_95"][c] for c in fixed])
            ap2, sup2 = present(idx, ps, "cam2_horizontal90", b)
            ref50 = macro([ap2["AP50"][c] for c in fixed]) if all(c in ap2["AP50"] for c in fixed) else None
            ref95 = macro([ap2["AP50_95"][c] for c in fixed]) if all(c in ap2["AP50_95"] for c in fixed) else None
            rows.append([proto, LABEL[b], int(sup["leaf"]), int(sup["whole plant"]),
                         "%.6f" % a50, "%.6f" % a95,
                         "%.6f" % (1 - a95 / a50),
                         ("%.6f" % ref50) if ref50 is not None else "",
                         ("%.6f" % ref95) if ref95 is not None else "",
                         ("%.6f" % (a50 - ref50)) if ref50 is not None else "",
                         ("%.6f" % (a95 - ref95)) if ref95 is not None else "",
                         "%.6f" % ap["AP50"]["whole plant"],
                         "%.6f" % ap["AP50"]["leaf"]])
    write_csv("P4_domain_shift_arms.csv",
              ["protocol", "bucket", "leaf_support", "whole_plant_support",
               "fixed_AP50", "fixed_AP50_95", "fixed_L",
               "per_set_AP50", "per_set_AP50_95",
               "delta_AP50_vs_per_set", "delta_AP50_95_vs_per_set",
               "whole_plant_AP50", "leaf_AP50"], rows)
    return rows


# ---------------------------------------------------------------- Part F
def cross_arch(idx):
    rows = []
    fixed = ["leaf", "whole plant"]
    for proto, nrun in NANO_RUNS.items():
        srun = MAIN_RUNS[proto]
        for b in BUCKETS:
            rec = [proto, LABEL[b]]
            ok = True
            for run in (srun, nrun):
                ap, sup = present(idx, run, "cam2_horizontal90", b)
                if not all(c in ap["AP50"] for c in fixed):
                    ok = False
                    break
                rec += ["%.6f" % macro([ap["AP50"][c] for c in fixed]),
                        "%.6f" % macro([ap["AP50_95"][c] for c in fixed]),
                        "%.6f" % ap["AP50"]["leaf"],
                        "%.6f" % ap["AP50"]["whole plant"]]
            if ok:
                rows.append(rec)
    write_csv("P5_cross_architecture.csv",
              ["protocol", "bucket",
               "yolo11s_AP50", "yolo11s_AP50_95", "yolo11s_leaf_AP50", "yolo11s_whole_AP50",
               "yolo11n_AP50", "yolo11n_AP50_95", "yolo11n_leaf_AP50", "yolo11n_whole_AP50"], rows)
    return rows


def main():
    idx = load_matrix()
    print("[in] T10 entries:", len(idx))
    decomposition(idx)
    contamination(idx)
    localisation(idx)
    retention_gap()
    arm_populations()
    domain_shift(idx)
    cross_arch(idx)
    print("DONE")


if __name__ == "__main__":
    main()
