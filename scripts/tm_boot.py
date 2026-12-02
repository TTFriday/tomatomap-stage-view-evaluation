# -*- coding: utf-8 -*-
"""离线 AP 引擎 + 按株整群推断：给主表与配对差补上区间（RESULTS.md 待办"置信区间"第③步）。

原料来自 tm_dump_pred.py（一次 val 存下逐图 tp/conf/pred_cls/target_cls），
AP 一律用**库自己的** `ap_per_class` 重算（tm_dump_pred.ap_table），所以这不是"另写一套指标"，
而是把同一套指标在重抽样后的图像子集上再算一遍。采集端已当场过验收门
（未扰动全集重算值 vs val() 报出值 < 0.002，实测 Δ=0.000000）；本脚本再断言一次，
防的是"拿旧 npz 出成新 CI"这种时间错位。

**为什么必须按株整群（cluster=plant）**：本文的论题之一就是同一株的图彼此相关
（同株跨日、跨 set 共享背景、株型与遮挡模式）。逐图独立重抽样等于假设它们独立，
会系统性低估方差、把区间做得过窄 —— 那正好把要检验的东西写进了抽样假设里。
所以默认按 `plant_id` 整群抽（有放回抽株，株内图全取）；`--cluster image` 只用于
**对照**，用来量化"错误地逐图独立"会让区间窄多少，不用于正式区间。
株 id 查 `work/tm_yolo/index.csv`（tm_export 落的权威映射）；**不要**从文件名猜：
`pi2_00121_11_1_…` 的第 2 段是 image_set_id、第 3 段才是 plant_id，位置看着像反的。

**口径**（§22 的教训必须带进重抽样）：一次重抽样里某个稀有类可能一张 GT 都没有，
此时"对该批图里有 GT 的类取宏平均"会因**类集合变了**而变，与模型好坏混在一起。
所以两套都算、分开写：
  · `*_present` = 库口径（宏平均只对重抽样后仍有 GT 的类）—— 与主表可比，但含类构成噪声；
  · `*_fix7`    = 固定 7 类，缺席类用**全集逐类点值**顶上 —— 被估计的量不随类集合漂移，**头条用它**。
逐类另出 `p_absent`（该类在多少比例的重抽样里没有 GT）与 `n_img_with_gt`，
这是"稀有类的区间有多硬"的直白交代。

**三套不确定性**，因为群数真的很少（配对子集 592/1014 张只落在 **31 株**上）：
  ① 株级 bootstrap 百分位区间（`ci_lo/ci_hi`，B 次重抽样）；
  ② 留一群 jackknife + t(df=n_cluster−1) 区间（`jk_*`，见 `pseudo_ci`）——
     小样本整群推断的主力，它不假装 31 个群能支撑一条漂亮的 2.5/97.5 分位数；
     留一是**删掉一株后全量重算 AP**（AP 不可加，不能用"逐图 AP 的平均"代替，
     那样会差一个"每图平均 GT 框数"的倍率），代价只有 n_cluster 次重算，比 bootstrap 便宜得多；
  ③ 两臂时再做株级符号翻转随机化检验（`--perm`）：零假设是"两臂逐图记录在株内可交换"，
     比 bootstrap 尾概率更贴近"配对差 = 0"这句话。
配对差由**同一次重抽样同时喂两臂**得到（同一批株、同一批图），是真正的配对区间，
不是两条独立区间相减。

用法：
  python -u scripts/tm_boot.py --list paired_subset__cam2__592.txt --epochs 60
  python -u scripts/tm_boot.py --list paired_subset__cam2__1014.txt --epochs 200 --iters 2000
  python -u scripts/tm_boot.py --list random_img__cam2_horizontal90__test.txt --epochs 60 \\
      --proto random_img --out-prefix T9_boot_random_img      # 单臂：只出自己的区间
  python -u scripts/tm_boot.py --list paired_subset__cam2__592.txt --epochs 60 --cluster image  # 对照
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import tm_dump_pred as D  # noqa: E402  只用它的 ap_table / cat_slices / IOUV —— 算 AP 的代码不许有第二份
import tm_paired as TP  # noqa: E402

WORK, BOOT, CLASSES, GATE = D.WORK, D.BOOT, D.CLASSES, D.GATE
OUT = os.path.join(ROOT, "tables")
NC = len(CLASSES)
# (metric 名, 采样分布/点值键)；列序就是 jackknife 的 LOO 矩阵列序，改动会被下面的 assert 抓到
METRICS = (("mAP50_present", "p50"), ("mAP50_95_present", "p95"),
           ("mAP50_fix7", "f50"), ("mAP50_95_fix7", "f95"))
KEYS = [k for _, k in METRICS]
SMALL_CLUSTER = 50   # 群数少于此值时，正式区间以 jackknife+t 为准（bootstrap 尾分位数只作对照）


def stem_of(proto, epochs, weights, list_name, tag=""):
    """与 tm_dump_pred 的命名规则严格一致 —— 拼法只写在这里一份，两边对不上会当场报错。"""
    tag0 = os.path.splitext(os.path.basename(weights))[0]
    lst = os.path.splitext(os.path.basename(list_name))[0]
    return "%s__e%d__%s__%s%s" % (proto, int(epochs), tag0, lst, ("__" + tag) if tag else "")


def load(stem):
    npz, mf = os.path.join(BOOT, stem + ".npz"), os.path.join(BOOT, stem + ".json")
    if not os.path.exists(npz):
        raise SystemExit("缺原料 %s —— 先用同样参数跑 tm_dump_pred.py" % npz)
    st = dict(np.load(npz))
    meta = json.load(open(mf, encoding="utf-8"))
    assert meta["gate_abs"] < GATE, "%s 采集端验收门没过（Δ=%.4f），拒绝出 CI" % (stem, meta["gate_abs"])
    n = len(st["im_name"])
    assert st["off"].size == n + 1 and st["goff"].size == n + 1
    assert st["tp"].shape == (st["conf"].size, D.IOUV.size)
    return st, meta


def plant_of(names, index_csv):
    """图名 → plant_id：查 tm_export 落的 index.csv，不在这里重新解析文件名。"""
    col = {}
    with open(index_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k, v = r["name"], r["plant_id"]
            assert col.get(k, v) == v, "index.csv 里 %s 对应多个 plant_id，聚类基准不唯一" % k
            col[k] = v
    miss = [x for x in names if x not in col]
    assert not miss, "index.csv 里没有这些图（%s…），株级聚类无从谈起" % miss[:3]
    return np.array([col[x] for x in names], dtype="<U16")


def ap7(store_or_parts, idx=None):
    """(AP50 逐类 (7,), AP50-95 逐类 (7,), present 口径 mAP50, present 口径 mAP50-95)。

    入参给单个 store（配 idx）或 `[(store, idx), ...]`（随机化检验要的混合记录）。
    逐类向量里**这批图没有 GT 的类留 nan**；present 口径 = 库的 `bb.map50`/`bb.map`，
    即只对非 nan 的类取宏平均。
    """
    parts = store_or_parts if isinstance(store_or_parts, list) else [(store_or_parts, idx)]
    tp, conf, pcl, tcl = D.cat_slices(parts)
    all_ap, ci, _ = D.ap_table(tp, conf, pcl, tcl)
    v50 = np.full(NC, np.nan)
    v95 = np.full(NC, np.nan)
    if all_ap.size:
        ci = np.asarray(ci, dtype=int).ravel()
        v50[ci] = all_ap[:, 0]
        v95[ci] = all_ap.mean(1)
    return v50, v95, float(np.nanmean(v50)), float(np.nanmean(v95))


def fix7(v, anchor):
    """缺席类用全集逐类点值顶上 —— 让被估计的量固定为"7 类宏平均"，不随类集合漂移。"""
    return float(np.where(np.isnan(v), anchor, v).mean())


def gt_matrix(store):
    """(n_img, 7) 的 GT 框数矩阵 —— 逐类图数/支持数要用，别去解析标签文件。"""
    n = len(store["im_name"])
    g = np.zeros((n, NC))
    for i in range(n):
        t = store["tcls"][store["goff"][i]:store["goff"][i + 1]].astype(int)
        if t.size:
            np.add.at(g[i], t, 1)
    assert np.allclose(g.sum(0), np.bincount(store["tcls"].astype(int), minlength=NC)), "GT 分解没对齐"
    return g


def pseudo_ci(theta_full, loo, tcrit):
    """留一群 jackknife：点 = n·θ̂ − (n−1)·θ̄₍₋ⱼ₎，SE = √((n−1)/n · Σⱼ(θ₍₋ⱼ₎−θ̄)²)，区间用 t(df=n−1)。

    SE 必须用**留一值**算，不能用伪值再乘一遍：伪值 ps_j = nθ̂ − (n−1)θ₍₋ⱼ₎ 的离散度已经是
    (n−1) 倍放大，`sd(ps)/√n` 才等于上式 —— 早先在这里直接对 ps 用了同一个求和式，
    区间被放大 n−1 倍（mAP 的 95% 区间宽到 6，一眼假），这就是那次的修复。
    """
    loo = np.asarray(loo, float)                      # (n_cluster, k)
    n = loo.shape[0]
    ps = n * np.asarray(theta_full, float) - (n - 1.0) * loo
    se = np.sqrt((n - 1.0) / n * ((loo - loo.mean(0)) ** 2).sum(0))
    return ps.mean(0), se, ps.mean(0) - tcrit * se, ps.mean(0) + tcrit * se


def pct(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        return float("nan"), float("nan"), float("nan"), int(x.size)
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi)),
            float(x.std(ddof=1)), int(x.size))


def boot_indices(clusters, rng):
    """有放回抽**株**，株内图全取；返回升序图索引（与点值同一拼接顺序）。"""
    pick = rng.integers(0, len(clusters), len(clusters))
    return np.sort(np.concatenate([clusters[k] for k in pick]), kind="stable")


def clusters_of(names, cluster, index_csv, n_img):
    if cluster == "plant":
        pl = plant_of(names, index_csv)
        cl = [np.flatnonzero(pl == k) for k in sorted(set(pl.tolist()))]
    else:  # 对照口径：一张图一个群 = 逐图独立重抽样
        cl = [np.array([i]) for i in range(n_img)]
    assert sum(len(c) for c in cl) == n_img
    assert len(cl) >= 20, "只有 %d 个群，区间全靠不了：换清单或换 --cluster" % len(cl)
    return cl


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("  写好 %s（%d 行）" % (os.path.relpath(path, ROOT).replace("\\", "/"), len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proto", action="append", help="一起算的臂；默认 tm_paired.DEFAULT_PROTOS")
    ap.add_argument("--list", required=True, help="与 tm_dump_pred 用的同一份清单名（决定原料文件名）")
    ap.add_argument("--epochs", type=int, default=60, help="正式 run 的 epoch 上限（原料名里带着它）")
    ap.add_argument("--weights", default="last.pt")
    ap.add_argument("--tag", default="", help="采集时加了 --tag，这里也要加，否则找不到原料")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--perm", type=int, default=1,
                    help="1=另做群级符号翻转随机化检验（两臂以上时逐对做，每对一个 p）")
    ap.add_argument("--perm-iters", type=int, default=0, help="随机化检验次数；0=与 --iters 同")
    ap.add_argument("--cluster", choices=["plant", "image"], default="plant",
                    help="image 只用于对照：逐图独立重抽样会低估方差，别拿它出正式区间")
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--index", default=os.path.join(WORK, "index.csv"))
    ap.add_argument("--out-prefix", default="T8_boot")
    a = ap.parse_args()

    protos = a.proto or TP.DEFAULT_PROTOS
    stems = [stem_of(p, a.epochs, a.weights, a.list, a.tag) for p in protos]
    arms = []
    print("[原料] 清单=%s weights=%s epochs=%d" % (os.path.basename(a.list), a.weights, a.epochs))
    for p, s in zip(protos, stems):
        st, meta = load(s)
        arms.append((p, st, meta))
        print("  %-13s n_img=%-5d pred=%-7d gt=%-6d 采集验收 Δ=%.6f  val() mAP50=%.4f"
              % (p, meta["n_img"], meta["n_pred"], meta["n_gt"], meta["gate_abs"], meta["lib_mAP50"]))
    names = [x[1]["im_name"] for x in arms]
    for p, q in zip(protos[1:], names[1:]):
        assert np.array_equal(names[0], q), "%s 的图序与 %s 不一致，配对 CI 不成立" % (p, protos[0])
    assert len({m["list_name"] for _, _, m in arms}) == 1, "各臂清单名不同"
    assert len({m["weights"] for _, _, m in arms}) == 1, "各臂权重不同：%s" % [m["weights"] for _, _, m in arms]

    n_img = len(names[0])
    clusters = clusters_of(names[0], a.cluster, a.index, n_img)
    n_c = len(clusters)
    n_arm = len(protos)
    n_pair = n_arm * (n_arm - 1) // 2
    extra = 2 * n_pair if a.perm else 0
    print("[重抽样] cluster=%s → %d 个群（%d 张图，最大群 %d 张）｜臂=%d｜iters=%d seed=%d ｜AP 重算约 %d 次"
          % (a.cluster, n_c, n_img, max(len(c) for c in clusters), n_arm, a.iters, a.seed,
             a.iters * (n_arm + extra)))
    if a.cluster == "plant" and n_c < SMALL_CLUSTER:
        print("      群数 N=%d < %d：正式区间以 jackknife+t(df=%d) 为准，bootstrap 尾分位数只作对照。"
              % (n_c, SMALL_CLUSTER, n_c - 1))

    # ---------- 全集点值（bootstrap 与 jackknife 都从这套锚点出发）----------
    pts, full = {}, np.arange(n_img)
    for p, st, meta in arms:
        v50, v95, p50, p95 = ap7(st, full)
        assert not np.isnan(v50).any(), \
            "%s 的全集里有类一张 GT 都没有（%s），fix7 的锚点不完整，先确认清单" % (p, np.where(np.isnan(v50))[0])
        pts[p] = dict(v50=v50, v95=v95, p50=p50, p95=p95, f50=fix7(v50, v50), f95=fix7(v95, v95))
        d = abs(p50 - meta["lib_mAP50"])
        print("  点值 %-13s present=%.6f fix7=%.6f ｜ 与 val() 差 %.6f" % (p, p50, pts[p]["f50"], d))
        assert d < GATE, "%s 离线重算与 val() 差 %.4f ≥ %.3f，原料或口径有问题，停" % (p, d, GATE)

    # ---------- bootstrap：同一次重抽样喂所有臂（配对）----------
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    S = {p: {k: [] for k in KEYS} for p in protos}
    VC = {p: {"v50": np.full((a.iters, NC), np.nan), "v95": np.full((a.iters, NC), np.nan)} for p in protos}
    for b in range(a.iters):
        idx = boot_indices(clusters, rng)
        for p, st, _ in arms:
            v50, v95, p50, p95 = ap7(st, idx)
            S[p]["p50"].append(p50); S[p]["p95"].append(p95)
            S[p]["f50"].append(fix7(v50, pts[p]["v50"]))
            S[p]["f95"].append(fix7(v95, pts[p]["v95"]))
            VC[p]["v50"][b] = v50; VC[p]["v95"][b] = v95
        if (b + 1) % 200 == 0:
            print("    bootstrap %d/%d  %.0f s" % (b + 1, a.iters, time.time() - t0), flush=True)

    # ---------- 逐图 GT 矩阵（支持数用）+ 留一群 jackknife ----------
    t1 = time.time()
    GTm = {p: gt_matrix(st) for p, st, _ in arms}
    print("  GT 分解 %d 臂 × %d 张，%.0f s" % (n_arm, n_img, time.time() - t1), flush=True)
    from scipy import stats as sps
    tcrit = float(sps.t.ppf(0.975, n_c - 1))
    # 留一群 = 删掉一株后**全量重算 AP**（不是逐图 AP 的平均 —— AP 不可加，那样会差一个
    # "每图平均 GT 框数"的倍率，算出来的区间毫无意义）。n_c 次全量重算：31 群 × 592 张约 3 s，
    # 100 群 × 2,316 张约 30 s，比 bootstrap 便宜两个数量级，没有理由用近似。
    JK, LOO, NPRE = {}, {}, {}
    all_idx = np.arange(n_img)
    for p, st, _ in arms:
        loo = np.zeros((n_c, len(KEYS)))
        npre = np.zeros(n_c)
        for j, cix in enumerate(clusters):
            keep = np.setdiff1d(all_idx, cix, assume_unique=True)
            v50, v95, s50, s95 = ap7(st, keep)
            npre[j] = float(np.isfinite(v50).sum())
            loo[j] = [s50, s95, fix7(v50, pts[p]["v50"]), fix7(v95, pts[p]["v95"])]
        assert [k for _, k in METRICS] == KEYS == ["p50", "p95", "f50", "f95"], "LOO 列序与 METRICS 对不上"
        LOO[p], NPRE[p] = loo, npre
        JK[p] = pseudo_ci(np.array([pts[p][k] for k in KEYS]), loo, tcrit)
    print("  留一群 jackknife：%d 群 × %d 臂全量重算完成，%.0f s" % (n_c, n_arm, time.time() - t1), flush=True)

    base = dict(cluster=a.cluster, list=os.path.basename(arms[0][2]["list_name"]), n_img=n_img,
                n_cluster=n_c, t_df=n_c - 1, weights=arms[0][2]["weights"], seed=a.seed)
    rows = []
    warn = []
    for p, st, meta in arms:
        jm, jse, jlo, jhi = JK[p]
        for m, (met, key) in enumerate(METRICS):
            lo, hi, se, nn = pct(S[p][key])
            ratio = round(float(jse[m] / se), 3) if se and np.isfinite(se) and se > 0 else None
            # 两套区间估的是同一个 SE，比值应在 1 附近；差出 5 倍必有一边算错
            #（jackknife 早先被放大过 n−1 倍，就是靠这条抓出来的）。
            if ratio is not None and not (0.2 <= ratio <= 5.0):
                warn.append("%s/%s se_ratio=%.2f" % (p, met, ratio))
            rows.append(dict(base, protocol=p, imgsz=meta["imgsz"], epochs=meta["epochs_run"],
                             model=meta["model"], metric=met, point=round(pts[p][key], 4),
                             ci_lo=round(lo, 4), ci_hi=round(hi, 4), boot_se=round(se, 4),
                             jk_point=round(float(jm[m]), 4), jk_se=round(float(jse[m]), 4),
                             jk_ci_lo=round(float(jlo[m]), 4), jk_ci_hi=round(float(jhi[m]), 4),
                             se_ratio=ratio,
                             n_class_present_min=int(NPRE[p].min()), iters=nn,
                             npz=os.path.relpath(os.path.join(BOOT, stems[protos.index(p)] + ".npz"),
                                                 ROOT).replace("\\", "/")))
    if warn:  # 先拦再写：表落盘了就有人会拿它当结论
        raise SystemExit("bootstrap SE 与 jackknife SE 对不上：%s —— 先查实现，别出表" % "; ".join(warn))
    write_csv(os.path.join(OUT, a.out_prefix + "_arms.csv"), rows)

    pc = []
    for p, st, meta in arms:
        for i, cn in enumerate(CLASSES):
            lo, hi, se, nn = pct(VC[p]["v50"][:, i])
            s50 = VC[p]["v50"][:, i]
            nimg = int((GTm[p][:, i] > 0).sum())
            pc.append(dict(base, protocol=p, cls=cn, support=int((st["tcls"] == i).sum()),
                           n_img_with_gt=nimg,
                           ap50=round(float(pts[p]["v50"][i]), 4), ap50_ci_lo=round(lo, 4),
                           ap50_ci_hi=round(hi, 4), boot_se=round(se, 4),
                           p_absent=round(float(np.isnan(s50).mean()), 4),
                           ap50_95=round(float(pts[p]["v95"][i]), 4)))
    write_csv(os.path.join(OUT, a.out_prefix + "_perclass.csv"), pc)

    dr = []
    for p, q in itertools.combinations(protos, 2):
        fq = np.array([pts[p][k] for k in KEYS]) - np.array([pts[q][k] for k in KEYS])
        jm, jse, jlo, jhi = pseudo_ci(fq, LOO[p] - LOO[q], tcrit)  # 伪值线性 ⇒ 差的 jackknife 直接由 LOO 差给出
        for m, (met, key) in enumerate(METRICS):
            d = np.asarray(S[p][key], float) - np.asarray(S[q][key], float)
            lo, hi, se, nn = pct(d)
            ratio = round(float(jse[m] / se), 3) if se and np.isfinite(se) and se > 0 else None
            dr.append(dict(base, pair="%s_minus_%s" % (p, q), metric=met,
                           delta=round(fq[m], 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), boot_se=round(se, 4),
                           jk_delta=round(float(jm[m]), 4), jk_se=round(float(jse[m]), 4),
                           jk_ci_lo=round(float(jlo[m]), 4), jk_ci_hi=round(float(jhi[m]), 4),
                           se_ratio=ratio,
                           boot_prob_le_0=round(float(np.mean(d <= 0)), 4), iters=nn))
    if dr:
        write_csv(os.path.join(OUT, a.out_prefix + "_pairs.csv"), dr)
    else:
        print("  单臂运行：没有配对差可写（%s_pairs.csv 不生成）" % a.out_prefix)
    for r in dr:
        if r["metric"] in ("mAP50_fix7", "mAP50_present"):
            print("    Δ %-28s %-15s = %+.4f  boot95%% [%+.4f, %+.4f]  jk95%% [%+.4f, %+.4f]  P(Δ≤0)=%.3f"
                  % (r["pair"], r["metric"], r["delta"], r["ci_lo"], r["ci_hi"],
                     r["jk_ci_lo"], r["jk_ci_hi"], r["boot_prob_le_0"]))

    # ---------- 群级符号翻转随机化检验（逐对做；图序已对齐 ⇒ 翻转 = 交换该群记录的归属）----------
    # 为什么"逐对"而不是"三臂一起置换"：零假设写的是**这一对**臂的记录在该群内可交换，
    # 一次只检验一对，出来的 p 才对应论文里那个 Δ。三臂同时置换检验的是一个更强的、
    # 正文里并没有断言的假设（整个臂标签在群内可交换），拿它给某个对比背书是错配。
    # 成本：每对每次 2 个 ap7；实测 592 张 0.11 s/次 ⇒ 三对 × 2000 次约 22 min，可以接受。
    store_of = {p: st for p, st, _ in arms}
    perm_info = None

    def perm_pair(pp, qq, seed_i):
        P, Q = store_of[pp], store_of[qq]
        k = a.perm_iters or a.iters
        rng2 = np.random.default_rng(seed_i)
        obs = pts[pp]["f50"] - pts[qq]["f50"]
        n_ge, t2 = 0, time.time()
        for b in range(k):
            flip = rng2.integers(0, 2, n_c).astype(bool)
            ia = np.concatenate([clusters[j] for j in range(n_c) if not flip[j]]) \
                if (~flip).any() else np.zeros(0, int)
            ib = np.concatenate([clusters[j] for j in range(n_c) if flip[j]]) \
                if flip.any() else np.zeros(0, int)
            # A* = 未翻转群用 A 的记录 + 翻转群用 B 的记录；B* 互补。两组都覆盖全部图，
            # 与观测到的 Δ 完全同构（flip 全 False 时正好取到 Δ_obs，这就是分母 +1 的来处）。
            # 两臂 GT 逐图相同（同一批标签）⇒ 混合后不会新增"类缺席"，fix7 的锚点在这一步不会触发。
            av50 = ap7([(P, ia), (Q, ib)])[0]
            bv50 = ap7([(Q, ia), (P, ib)])[0]
            d = fix7(av50, pts[pp]["v50"]) - fix7(bv50, pts[qq]["v50"])
            if abs(d) >= abs(obs) - 1e-12:
                n_ge += 1
            if (b + 1) % 500 == 0:
                print("    perm %s−%s %d/%d  %.0f s" % (pp, qq, b + 1, k, time.time() - t2), flush=True)
        return obs, (n_ge + 1) / (k + 1), k, round(time.time() - t2, 1)

    if a.perm and n_arm >= 2:
        rows_pm = []
        for i, (p, q) in enumerate(itertools.combinations(protos, 2)):
            sd = a.seed + 1 + i        # 每对一条独立随机流：一个流被三对复用会让人怀疑相关性
            obs, pv, k, dt = perm_pair(p, q, sd)
            rows_pm.append(dict(
                generated=time.strftime("%Y-%m-%d %H:%M:%S"), pair="%s_minus_%s" % (p, q),
                metric="mAP50_fix7",
                list=os.path.basename(arms[0][2]["list_name"]), cluster=a.cluster, n_img=n_img,
                n_cluster=n_c, t_df=n_c - 1, iters=k, seed=sd, seconds=dt,
                observed_delta=round(obs, 4), perm_p_two_sided=round(pv, 5),
                note="零假设：两臂逐图记录在群（此处群=%s）内可交换；p=(|Δ*|≥|Δ_obs| 的次数 +1)/(k+1)"
                     % a.cluster))
            print("  符号翻转检验 %s − %s：Δ=%+.4f，双侧 p=%.4f（%d 次，seed=%d，%.0f s）"
                  % (p, q, obs, pv, k, sd, dt), flush=True)
        write_csv(os.path.join(OUT, a.out_prefix + "_perm.csv"), rows_pm)
        perm_info = dict(iters=k, seeds=[a.seed + 1 + i for i in range(len(rows_pm))],
                         pairs=[r["pair"] for r in rows_pm],
                         p={r["pair"]: r["perm_p_two_sided"] for r in rows_pm})
    elif a.perm:
        print("  单臂运行：没有可置换的对比，随机化检验跳过。")

    run_info = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), cluster=a.cluster, iters=a.iters,
                    seed=a.seed, list=os.path.basename(a.list), arms=list(protos), npz_stems=stems,
                    n_img=n_img, n_cluster=n_c, t_df=n_c - 1, t_crit=round(tcrit, 4), gate=GATE,
                    perm=perm_info,
                    seconds=round(time.time() - t0, 1),
                    caliber="present=库口径(宏平均只含有GT的类)；fix7=固定7类、缺席类用全集逐类点值顶上；"
                            "jk=留一群 jackknife + t(df=n_cluster-1)，小群数时以它为准")
    for path in (os.path.join(BOOT, "%s__%s.json" % (a.out_prefix, os.path.splitext(os.path.basename(a.list))[0])),
                 os.path.join(OUT, a.out_prefix + "_meta.json")):
        json.dump(run_info, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("完成，%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
