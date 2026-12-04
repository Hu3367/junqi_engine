"""Batch 76 Phase 2（阶段：P1 / P2 / P4）— NNUE v9 vs 现役 NNUE v8 空载权威验收门控脚本：
1. 核验 `models/nnue_v9_mb.jnnue` Python/C++ 跨全 5 桶 `0.0` 逐位一致性与单叶 AVX2 延迟；
2. 同口径离线评估 `nnue_v9_mb` vs `nnue_v8_mb` 在零漂移 `teacher_v9_val` 与冻结 `p1_v7_74ch/test` 的 Search MAE / AUC；
3. 同口径空载对比 `nnue_v9_mb` vs 现役 `nnue_v8_mb` 在四大基准（`JBS-L1` / `JBS-v2.1` / 冻结 `JBS-v2 Hard` / `JBS-v3 Clinical`）
   覆盖 `p4_hybrid(CHAMP_1, 350ms)` 与 `expert3_nnue40` 双形态；
4. 双种子 128 局镜像直接对抗（`20261202` + `20261129`）：`expert3_nnue40(nnue_v9_mb)` vs `expert3_nnue40(nnue_v8_mb)`；
5. 64 局 `JBS-L2` 镜像对抗：`p4_hybrid(CHAMP_1 + nnue_v9_mb, 350ms)` vs `expert2`（`seed=20261129`）；
6. 严格在退出前恢复现役基线 NNUE 槽位，输出硬门控 `promote_recommended`。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    run_jbs_l2_duplicate,
)
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles
from junqi.jbs_v2_hard import build_jbs_v2_hard_puzzles, compute_jbs_v2_oracle_scores
from junqi.jbs_v3_clinical import build_jbs_v3_clinical_puzzles, compute_jbs_v3_oracle_scores
from junqi.nnue import (
    NNUE_INPUT_DIM_V3,
    NNUE_NUM_BUCKETS,
    QuantizedNNUE,
    eval_expert_from_62ch_batch,
    extract_nnue_dense_from_62ch,
    load_global_nnue_dual,
)
from junqi.state import WIN_SCORE
from scripts.eval_batch72_nnue_v8_gate import (
    _eval_all_jbs_with_nnue,
    _run_nnue_h2h_64g,
    _sha256,
    _verify_nnue_bit_exact_and_latency,
)
from scripts.train_nnue import _compute_quiet_damp, _eval_split_metrics


def _eval_offline_nnue_pair(
    cand_nnue: str,
    base_nnue: str,
    teacher_val_npz: str,
    p1_test_npz: str = "datasets/p1_v7_74ch/test.npz",
) -> Dict[str, Any]:
    """同口径离线评测 candidate vs baseline NNUE 在 teacher_val 与冻结 p1_test 上的 SearchMAE / AUC。"""
    def _load_eval(npz_path: str, is_teacher: bool) -> Dict[str, np.ndarray]:
        with np.load(npz_path) as d:
            st = d["states"][:, :62].astype(np.float32).copy()
            assert float(np.abs(st[:, 35]).max()) == 0.0, f"{npz_path} ch35 != 0"
            vm = st[:, 0:24].sum(axis=(1, 2, 3)) > 0.5
            st = st[vm]
            hv = d["has_values"].astype(bool)[vm]
            vz = d["values"].astype(np.float32)[vm]
            xu, xt = extract_nnue_dense_from_62ch(st, is_seat_turn=True, input_dim=NNUE_INPUT_DIM_V3)
            exp = eval_expert_from_62ch_batch(st)
            qd = _compute_quiet_damp(st)
            if is_teacher:
                deg = d["teacher_degraded"].astype(bool)[vm]
                raw_tb = np.clip(d["teacher_best_score"].astype(np.float32)[vm], -400.0, 400.0)
                hs = (~deg) & (np.abs(raw_tb) < WIN_SCORE * 0.4) & (np.abs(raw_tb - exp) <= 85.0)
                hb = xu[:, 1616:1625].argmax(axis=1)
                pb = np.clip((hb + 1) >> 1, 0, NNUE_NUM_BUCKETS - 1)
                tb = raw_tb.copy()
                for b in range(NNUE_NUM_BUCKETS):
                    mb = hs & (pb == b)
                    if mb.sum() >= 30:
                        tb[pb == b] -= float(np.median(raw_tb[mb] - exp[mb]))
            else:
                tb = np.zeros(len(st), dtype=np.float32)
                hs = np.zeros(len(st), dtype=bool)
        return {"xu": xu, "xt": xt, "exp": exp, "qd": qd, "hv": hv, "vz": vz, "hs": hs, "tb": tb}

    va = _load_eval(teacher_val_npz, is_teacher=True) if os.path.isfile(teacher_val_npz) else None
    te = _load_eval(p1_test_npz, is_teacher=False) if os.path.isfile(p1_test_npz) else None

    out: Dict[str, Any] = {}
    for tag, jpath in (("base", base_nnue), ("cand", cand_nnue)):
        q = QuantizedNNUE.load(jpath)
        res_t: Dict[str, Any] = {}
        for bw in (0.40, 1.00):
            blk: Dict[str, Any] = {}
            if va is not None:
                d_va = q.eval_dense_batch(va["xu"][:, : q.input_dim], va["xt"][:, : q.input_dim])
                blk["teacher_val"] = _eval_split_metrics(
                    va["exp"], d_va, va["qd"],
                    has_val=va["hv"], val_z=va["vz"], has_search=va["hs"], search_sc=va["tb"],
                    scale=150.0, blend=bw,
                )
            if te is not None:
                d_te = q.eval_dense_batch(te["xu"][:, : q.input_dim], te["xt"][:, : q.input_dim])
                blk["p1_test"] = _eval_split_metrics(
                    te["exp"], d_te, te["qd"],
                    has_val=te["hv"], val_z=te["vz"], has_search=te["hs"], search_sc=te["tb"],
                    scale=150.0, blend=bw,
                )
            res_t[f"{bw:.2f}"] = blk
        out[tag] = res_t
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 76 Phase 2 — NNUE v9 vs NNUE v8 Unloaded Gate")
    ap.add_argument("--cand", default="models/nnue_v9_mb.jnnue")
    ap.add_argument("--base", default="models/nnue_v8_mb.jnnue")
    ap.add_argument("--model", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--teacher-val", default="datasets/p2_teacher_v9_nnue_62ch/val.npz")
    ap.add_argument("--out", default="reports/batch76_nnue_v9_gate.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert os.path.isfile(args.cand), f"Missing {args.cand}"
    assert os.path.isfile(args.base), f"Missing {args.base}"

    parity = _verify_nnue_bit_exact_and_latency(args.cand)
    print(
        f"[NNUE-v9 Gate] 1/5 Parity diff={parity['max_abs_diff']} | eval={parity['blob_eval_ns']} ns | buckets={parity['buckets_verified']}",
        flush=True,
    )

    offline = _eval_offline_nnue_pair(args.cand, args.base, args.teacher_val)
    base_mae040 = float(offline["base"]["0.40"].get("teacher_val", {}).get("search_mae_nnue", 999.0))
    cand_mae040 = float(offline["cand"]["0.40"].get("teacher_val", {}).get("search_mae_nnue", 999.0))
    base_auc100 = float(offline["base"]["1.00"].get("p1_test", {}).get("decisive_auc_nnue", 0.0))
    cand_auc100 = float(offline["cand"]["1.00"].get("p1_test", {}).get("decisive_auc_nnue", 0.0))
    print(
        f"[NNUE-v9 Gate] 2/5 Offline: Val@0.40 SearchMAE base={base_mae040:.3f} vs cand={cand_mae040:.3f} | "
        f"p1_test@1.00 AUC base={base_auc100:.4f} vs cand={cand_auc100:.4f}",
        flush=True,
    )

    print("[NNUE-v9 Gate] 3/5 四大静态靶场空载横评 (base vs cand)...", flush=True)
    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)
    p_v3 = build_jbs_v3_clinical_puzzles()
    o_v3 = compute_jbs_v3_oracle_scores(p_v3, oracle_depth=5, oracle_ms=550)

    res_base = _eval_all_jbs_with_nnue(args.base, args.model, p_l1, o_l1, p_v2a, o_v2a, p_v2f, o_v2f, p_v3, o_v3, device)
    print(f"  [JBS | base] {json.dumps(res_base, ensure_ascii=False)}", flush=True)
    res_cand = _eval_all_jbs_with_nnue(args.cand, args.model, p_l1, o_l1, p_v2a, o_v2a, p_v2f, o_v2f, p_v3, o_v3, device)
    print(f"  [JBS | cand] {json.dumps(res_cand, ensure_ascii=False)}", flush=True)

    print("[NNUE-v9 Gate] 4/5 双种子 128 局镜像直接对抗 (expert3_nnue40 cand vs base)...", flush=True)
    h1 = _run_nnue_h2h_64g(args.cand, args.base, seed=20261202)
    print(f"  seed=20261202: {h1['wins_v8']}W/{h1['draws']}D/{h1['losses_v8']}L = {h1['score_rate_v8']*100:.2f}%", flush=True)
    h2 = _run_nnue_h2h_64g(args.cand, args.base, seed=20261129)
    print(f"  seed=20261129: {h2['wins_v8']}W/{h2['draws']}D/{h2['losses_v8']}L = {h2['score_rate_v8']*100:.2f}%", flush=True)

    tot_w = h1["wins_v8"] + h2["wins_v8"]
    tot_d = h1["draws"] + h2["draws"]
    tot_l = h1["losses_v8"] + h2["losses_v8"]
    tot_g = tot_w + tot_d + tot_l
    h2h_128g = {
        "games": tot_g,
        "wins_cand": tot_w,
        "draws": tot_d,
        "losses_cand": tot_l,
        "score_rate_cand": round((tot_w + 0.5 * tot_d) / max(1, tot_g), 4),
    }
    print(f"  128g 汇总: {h2h_128g}", flush=True)

    print("[NNUE-v9 Gate] 5/5 64 局 JBS-L2: p4_hybrid(CHAMP_1 + nnue_v9_mb, 350ms) vs expert2...", flush=True)
    load_global_nnue_dual(args.cand)
    l2_64g = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        seed=20261129,
        model_a=args.model,
        time_limit_ms=350,
        device=device,
    )
    print(
        f"  64g L2 vs expert2: {l2_64g['wins_a']}W/{l2_64g['draws']}D/{l2_64g['losses_a']}L = "
        f"{l2_64g['score_rate_a']*100:.2f}% | SPRT={l2_64g['sprt']['decision']} (LLR={l2_64g['sprt']['llr']:+.2f})",
        flush=True,
    )

    # 恢复基线槽位避免副作用
    load_global_nnue_dual(args.base)

    p4_b = res_base["p4_hybrid"]
    p4_c = res_cand["p4_hybrid"]
    exp_b = res_base["expert3_nnue40"]
    exp_c = res_cand["expert3_nnue40"]

    promote_recommended = (
        parity["max_abs_diff"] == 0.0
        and cand_mae040 <= base_mae040
        and h2h_128g["score_rate_cand"] > 0.50
        and tot_w > tot_l
        and p4_c["jbs_l1"] == 100.0
        and p4_c["jbs_v2_1_blunder"] == 0.0
        and p4_c["jbs_v2_frozen_blunder"] == 0.0
        and p4_c["jbs_v2_frozen"] >= p4_b["jbs_v2_frozen"] - 0.5
        and p4_c["jbs_v3_clinical"] >= p4_b["jbs_v3_clinical"] - 0.5
        and exp_c["jbs_v2_frozen"] >= exp_b["jbs_v2_frozen"] - 1.0
        and exp_c["jbs_v3_clinical"] >= exp_b["jbs_v3_clinical"] - 1.0
        and l2_64g["score_rate_a"] >= 0.60
        and l2_64g["sprt"]["decision"] == "accept_h1"
    )

    rep = {
        "stage": "Batch 76 Phase 2 — P1/P2/P4 Unloaded NNUE v9 vs NNUE v8 Gate",
        "model_used": args.model,
        "cand_nnue": args.cand,
        "cand_sha256": _sha256(args.cand),
        "cand_bytes": os.path.getsize(args.cand),
        "base_nnue": args.base,
        "base_sha256": _sha256(args.base),
        "parity_and_latency": parity,
        "offline_comparison": offline,
        "jbs_base": res_base,
        "jbs_cand": res_cand,
        "h2h_64g_seed_20261202": h1,
        "h2h_64g_seed_20261129": h2,
        "h2h_128g_combined": h2h_128g,
        "jbs_l2_64g_cand_vs_expert2": l2_64g,
        "promote_recommended": bool(promote_recommended),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"\n[NNUE-v9 Gate] 完成 ({rep['elapsed_sec']:.1f}s) | promote_recommended={promote_recommended} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
