# -*- coding: utf-8 -*-
"""Held-out developmental-stage domain-shift analysis.

Reuses the project's verified offline AP engine (tm_dump_pred.ap_table via
tm_boot.ap7); no second implementation of AP is written here.

Inputs (read-only):
  work/tm_yolo/boot/<arm>__e60__last__<arm>__<cam>__test.npz   (new dumps)
  work/tm_yolo/boot/per_set__e60__last__per_set__<cam>__test.npz (archived)
  work/tm_yolo/splits/<proto>.csv
  work/tm_yolo/index.csv

Outputs:
  P7_stage_matched_contrast.csv   per_set vs held-out arm on the SAME observed codes
  P8_holdout_retention.csv        matched-camera retention under held-out stages + paired CI
  P8_holdout_retention_meta.json

Design notes
------------
* stage_holdout trains on codes 13..77 and tests on 81..89 (all unseen).
* stage_holdout_rev trains on 64..89 and tests on 13..14 (all unseen).
* Comparing an arm's bucket label against per_set's same bucket label is NOT
  stage-matched (per_set 13-19 contains 13,14,15,16,17,19). The stage-matched
  contrast therefore restricts BOTH designs to the arm's observed code window.
* The two designs still use different training sets and different image samples,
  so the contrast is a cross-design descriptive comparison, not a paired test.
"""
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_root(start):
    """Walk up to the package root, identified by the archived master matrix."""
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


ROOT = _find_root(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tm_dump_pred as D  # noqa: E402
import tm_boot as B  # noqa: E402

# Set TOMATOMAP_OUT_TABLES to redirect the CSVs; default is the package tables/ directory.
OUT = os.environ.get("TOMATOMAP_OUT_TABLES") or os.path.join(ROOT, "tables")
os.makedirs(OUT, exist_ok=True)
BOOT = D.BOOT
CLASSES = D.CLASSES
FIX = ["leaf", "whole plant"]
FIXI = [CLASSES.index(c) for c in FIX]
CAMS = ["cam1_bottom45", "cam2_horizontal90", "cam3_tilttop135", "cam4_vertical180"]
ARMS = ["stage_holdout", "stage_holdout_rev"]
NBOOT = 500
SEED = 20261202


def stem(arm, cam):
    return "%s__e60__last__%s__%s__test" % (arm, arm, cam)


def load_store(arm, cam):
    st, meta = B.load(stem(arm, cam))
    assert meta["gate_abs"] < D.GATE
    return st, meta


def split_map(proto):
    p = os.path.join(ROOT, "work", "tm_yolo", "splits", proto + ".csv")
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        out[r["name"]] = r
    return out


def img_key(nm):
    """npz im_name may be a bare basename or a path; normalise to basename."""
    return os.path.basename(str(nm)).replace("\\", "/")


def annotate(st, sm):
    names = [img_key(x) for x in st["im_name"]]
    miss = [n for n in names if n not in sm]
    assert not miss, "splits missing %d names, e.g. %s" % (len(miss), miss[:3])
    stage = np.array([int(sm[n]["bbch_stage"]) for n in names])
    plant = np.array([sm[n]["plant_id"] for n in names], dtype="<U16")
    iset = np.array([sm[n]["image_set_id"] for n in names], dtype="<U24")
    cam = np.array([sm[n]["cam"] for n in names])
    return names, stage, plant, iset, cam


def fixed_ap(st, idx):
    v50, v95, _, _ = B.ap7(st, list(idx))
    a = float(np.nanmean(v50[FIXI]))
    b = float(np.nanmean(v95[FIXI]))
    ok = not (np.isnan(v50[FIXI]).any() or np.isnan(v95[FIXI]).any())
    return a, b, ok, v50, v95


def main():
    t0 = time.time()
    ps_sm = split_map("per_set")
    ps = {}
    for cam in CAMS:
        st, meta = B.load("per_set__e60__last__per_set__%s__test" % cam)
        ps[cam] = (st, annotate(st, ps_sm))
    print("[in] per_set dumps loaded", flush=True)

    arms = {}
    for arm in ARMS:
        sm = split_map(arm)
        d = {}
        for cam in CAMS:
            st, meta = load_store(arm, cam)
            d[cam] = (st, annotate(st, sm), meta)
        arms[arm] = d
        codes = sorted(set(d[CAMS[1]][1][1].tolist()))
        print("[in] %s codes %s n=%d" % (arm, codes, len(codes)), flush=True)

    # ---------------- P7: stage-matched cross-design contrast (cam2)
    rows = []
    cam = "cam2_horizontal90"
    for arm in ARMS:
        st, (names, stage, plant, iset, cm), meta = arms[arm][cam]
        codes = sorted(set(stage.tolist()))
        lo, hi = min(codes), max(codes)
        idx_arm = np.flatnonzero((stage >= lo) & (stage <= hi))
        pst, (pn, pstage, pplant, piset, pcm) = ps[cam]
        idx_ps = np.flatnonzero((pstage >= lo) & (pstage <= hi))
        a50, a95, ok, v50, v95 = fixed_ap(st, idx_arm)
        b50, b95, ok2, w50, w95 = fixed_ap(pst, idx_ps)
        assert ok and ok2
        # whole-plant and leaf separately
        rows.append([arm, "%d-%d" % (lo, hi), len(idx_arm), len(idx_ps),
                     len(set(plant[idx_arm].tolist())), len(set(pplant[idx_ps].tolist())),
                     "%.6f" % b50, "%.6f" % a50, "%.6f" % (a50 - b50),
                     "%.6f" % b95, "%.6f" % a95, "%.6f" % (a95 - b95),
                     "%.6f" % w50[FIXI[1]], "%.6f" % v50[FIXI[1]],
                     "%.6f" % w50[FIXI[0]], "%.6f" % v50[FIXI[0]],
                     "%.6f" % (1 - b95 / b50), "%.6f" % (1 - a95 / a50),
                     meta["gate_abs"]])
    with open(os.path.join(OUT, "P7_stage_matched_contrast.csv"), "w",
              encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "matched_code_window", "n_images_arm", "n_images_per_set",
                    "n_plants_arm", "n_plants_per_set",
                    "per_set_AP50", "arm_AP50", "delta_AP50",
                    "per_set_AP50_95", "arm_AP50_95", "delta_AP50_95",
                    "per_set_whole_plant_AP50", "arm_whole_plant_AP50",
                    "per_set_leaf_AP50", "arm_leaf_AP50",
                    "per_set_L", "arm_L", "dump_gate_abs"])
        w.writerows(rows)
    print("[out] P7_stage_matched_contrast.csv", len(rows), flush=True)

    # ---------------- P8: matched-camera retention under held-out stages + paired CI
    out_rows = []
    meta_out = {"seed": SEED, "n_resamples": NBOOT, "unit": "plant_matched_by_image_set",
                "method": "paired_plant_percentile_bootstrap", "arms": {}}
    for arm in ARMS:
        d = arms[arm]
        # verify matched image-set identifiers across cameras
        sets = [set(d[c][1][3].tolist()) for c in CAMS]
        assert all(s == sets[0] for s in sets), "%s: image sets not matched" % arm
        plants = sorted(set(d[CAMS[1]][1][2].tolist()))
        npl = len(plants)
        cl = {c: {p: np.flatnonzero(d[c][1][2] == p) for p in plants} for c in CAMS}
        rng = np.random.default_rng(SEED)
        draws = [rng.integers(0, npl, npl) for _ in range(NBOOT)]
        point = {}
        for c in CAMS:
            st = d[c][0]
            allidx = np.arange(len(st["im_name"]))
            a50, a95, ok, _, _ = fixed_ap(st, allidx)
            assert ok
            point[c] = (a50, a95)
        ref = point["cam2_horizontal90"]
        boot = {c: [] for c in CAMS}
        t1 = time.time()
        for r, dr in enumerate(draws):
            for c in CAMS:
                idx = np.concatenate([cl[c][plants[k]] for k in dr])
                a50, a95, ok, _, _ = fixed_ap(d[c][0], idx)
                boot[c].append((a50, a95) if ok else (np.nan, np.nan))
            if (r + 1) % 100 == 0:
                print("  [%s] %d/%d draws %.1fs" % (arm, r + 1, NBOOT, time.time() - t1), flush=True)
        nvalid = {}
        for c in CAMS:
            arr = np.array(boot[c], float)
            for j, m in enumerate(["AP50", "AP50_95"]):
                v = arr[:, j] / ref[j]
                good = np.isfinite(v)
                nvalid[(c, m)] = int(good.sum())
                lo, hi = np.percentile(v[good], [2.5, 97.5])
                out_rows.append([arm, c, m, "%.6f" % point[c][j],
                                 "%.6f" % (point[c][j] / ref[j]),
                                 "%.6f" % lo, "%.6f" % hi,
                                 "%.6f" % (point[c][j] - ref[j]),
                                 int(good.sum()), NBOOT, npl])
        meta_out["arms"][arm] = {"n_plants": npl, "n_image_sets": len(sets[0]),
                                 "n_images_per_cam": len(d[CAMS[1]][0]["im_name"]),
                                 "codes": sorted(set(d[CAMS[1]][1][1].tolist())),
                                 "valid_draws": {"%s|%s" % k: v for k, v in nvalid.items()},
                                 "point_AP50": {c: point[c][0] for c in CAMS},
                                 "point_AP50_95": {c: point[c][1] for c in CAMS}}
    with open(os.path.join(OUT, "P8_holdout_retention.csv"), "w",
              encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "camera", "metric", "point_AP", "retention_vs_cam2",
                    "ci_lo", "ci_hi", "difference_vs_cam2", "n_valid",
                    "n_resamples", "n_plant_clusters"])
        w.writerows(out_rows)
    json.dump(meta_out, open(os.path.join(OUT, "P8_holdout_retention_meta.json"), "w",
                             encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[out] P8_holdout_retention.csv", len(out_rows), flush=True)
    print("DONE %.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
