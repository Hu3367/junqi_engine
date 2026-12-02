"""第七十三批第 4 步（阶段：P3 / P4）— V7.5 vs 现役 V7.4_Soup（挂载 NNUE v8）六维空载权威验收门控脚本：
1. 冻结人类测试集 `datasets/p1_v7_74ch/test` 价值健康度同口径对比 + `macro_val` + `blunder_val` + 0-ply 策略熵监测；
2. 四大标准靶场全套空载横评：`JBS-L1 (36)`、`JBS-v2.1 Audited (100)`、冻结 `JBS-v2 Hard (90)`、`JBS-v3 Clinical (48)`
   （同时覆盖 `nn_policy`、`gumbel_mcts_48` 与 `p4_hybrid(350ms)`）；
3. 异构基准对抗：`JBS-L2` 64 局 `p4_hybrid(V7.5, 350ms)` vs `expert2` (`seed=20261129`)；
4. 直接代际晋升赛 `V7.5 vs 现役 V7.4_Soup`：
   - 32 局 `JBS-L2 p4_hybrid(260ms)` 镜像对抗 (`seed=20261203`)；
   - 24 局 `ply 0` 全盘 25v25 `gumbel_mcts_36` 镜像对抗 (`seed=202675`)；
   - 24 局 `ply 0` 全盘 25v25 `p4hybrid_ms220` 镜像对抗 (`seed=202689`)；
5. 四局真人实战全部 13 处临床分水岭（历史 3 局 8 处 + `game_20261202_211537` 5 处）原盘复测 + 受保护模型 SHA256 守卫。
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles, evaluate_jbs_v2_1_audited
from junqi.jbs_v2_hard import (
    build_jbs_v2_hard_puzzles,
    compute_jbs_v2_oracle_scores,
    evaluate_jbs_v2_hard,
)
from junqi.jbs_v3_clinical import (
    build_jbs_v3_clinical_puzzles,
    compute_jbs_v3_oracle_scores,
    evaluate_jbs_v3_clinical,
)
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.state import Action
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.eval_v7_1_macro_gate import _audit_human_3games
from scripts.eval_v7_3_grand_gate import run_fullboard_25v25_duplicate
from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite
from tests.test_game20261202_clinical_fixes import _replay_positions


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def _measure_policy_sharpness(model_path: str, p1_x: np.ndarray, device: str) -> Dict[str, float]:
    net = JunqiNet.load_from_file(model_path, device=device)
    net.eval()
    xs = torch.from_numpy(p1_x[:1024]).float().to(device)
    p_logits, _ = net(xs)
    probs = F.softmax(p_logits, dim=-1)
    max_p1 = float(probs.max(dim=-1).values.mean().item())
    ent = float((-(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)).mean().item())
    del net
    return {"mean_max_p1": round(max_p1, 4), "mean_entropy": round(ent, 4)}


def _audit_game_20261202(model_path: str, device: str) -> Dict[str, Any]:
    ensure_default_nnue_loaded()
    pos_map, _ = _replay_positions({37, 87, 93, 197, 205})
    hyb = HybridDecisionEngine(model_path=model_path, tactical_depth=3, time_limit_ms=1400, device=device, seed=42)
    checks = {}
    for ply, pred in (
        (37, lambda a: a != Action("move", (9, 1), (8, 0))),
        (87, lambda a: a.kind == "move" and a.frm == (6, 0)),
        (93, lambda a: a != Action("move", (2, 1), (2, 2))),
        (197, lambda a: a.kind == "move" and a.frm != (4, 1)),
        (205, lambda a: a.kind == "move" and a.frm != (4, 1)),
    ):
        st, hc = pos_map[ply]
        av = {k for k, v in hc.items() if v >= 2}
        hyb.reset()
        top = hyb.choose_actions(st, topn=2, avoid=av, history_counts=hc)[0][0]
        checks[f"ply_{ply}"] = {"chosen": str(top), "passed": bool(pred(top))}
    checks["passed_count"] = sum(1 for k, v in checks.items() if k.startswith("ply_") and v["passed"])
    return checks


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert ensure_default_nnue_loaded()

    cand_model = "models/v7_5_74ch_wdl_rl.pt"
    base_model = "models/v7_4_soup_74ch_wdl_rl.pt"
    assert os.path.isfile(cand_model), f"Missing {cand_model}"

    # 1) 冻结 p1_v7_74ch/test 价值健康度 + 独立验证集 + 策略锐度对比
    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=202675 + 99)

    def _offline_eval(mp: str) -> Dict[str, Any]:
        net = JunqiNet.load_from_file(mp, device=device)
        vh = evaluate_value_health(net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
        ok, det = value_acceptance(vh)
        mac = evaluate_macro_val_suite(net, va_macro, device=device)
        bl = evaluate_hard_npz(net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sharp = _measure_policy_sharpness(mp, p1_te["x"], device=device)
        return {"value_health": vh, "accepted": ok, "detail": det, "macro_val": mac, "blunder_val": bl, "sharpness": sharp}

    off_base = _offline_eval(base_model)
    off_cand = _offline_eval(cand_model)
    print(
        f"[GATE-1 | V7.4_Soup] {off_base['detail']} | macro={off_base['macro_val']['macro_good_rate']:.4f} "
        f"bl_top1={off_base['blunder_val']['top1_near_opt_rate']:.4f} sharp={off_base['sharpness']}",
        flush=True,
    )
    print(
        f"[GATE-1 | V7.5     ] {off_cand['detail']} | macro={off_cand['macro_val']['macro_good_rate']:.4f} "
        f"bl_top1={off_cand['blunder_val']['top1_near_opt_rate']:.4f} sharp={off_cand['sharpness']}",
        flush=True,
    )
    assert off_cand["accepted"], f"V7.5 Value health failed: {off_cand['detail']}"

    # 2) 四大标准靶场全套空载横评
    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)
    p_v3 = build_jbs_v3_clinical_puzzles()
    o_v3 = compute_jbs_v3_oracle_scores(p_v3, oracle_depth=5, oracle_ms=550)

    def _eval_jbs_4(mp: str, tag: str) -> Dict[str, Any]:
        ensure_default_nnue_loaded()
        ag_nn = make_jbs_agent("nn_policy", model_path=mp, device=device)
        nn_v3 = evaluate_jbs_v3_clinical(ag_nn, p_v3, o_v3)
        nn_v2a = evaluate_jbs_v2_1_audited(ag_nn, p_v2a, o_v2a)

        ag_gm = make_jbs_agent("gumbel_mcts_48", model_path=mp, device=device)
        gm_v2a = evaluate_jbs_v2_1_audited(ag_gm, p_v2a, o_v2a)
        gm_v3 = evaluate_jbs_v3_clinical(ag_gm, p_v3, o_v3)

        ensure_default_nnue_loaded()
        ag_hyb = make_jbs_agent("p4_hybrid", model_path=mp, time_limit_ms=350, device=device)
        r_l1 = evaluate_jbs_l1(ag_hyb, p_l1, o_l1)
        r_v2a = evaluate_jbs_v2_1_audited(ag_hyb, p_v2a, o_v2a)
        r_v2f = evaluate_jbs_v2_hard(ag_hyb, p_v2f, o_v2f)
        r_v3 = evaluate_jbs_v3_clinical(ag_hyb, p_v3, o_v3)
        print(
            f"[GATE-2 | {tag}] p4_hybrid: L1={r_l1['overall_score_100']:.2f} v2.1={r_v2a['overall_score_100']:.2f} "
            f"v2-Hard={r_v2f['overall_score_100']:.2f}(bl={r_v2f['blunder_rate']:.3f}) v3={r_v3['overall_score_100']:.2f} | "
            f"gumbel48: v2.1={gm_v2a['overall_score_100']:.2f} v3={gm_v3['overall_score_100']:.2f} | "
            f"bare: v2.1={nn_v2a['overall_score_100']:.2f} v3={nn_v3['overall_score_100']:.2f}",
            flush=True,
        )
        return {
            "p4_hybrid": {
                "jbs_l1": r_l1["overall_score_100"], "jbs_l1_bl": r_l1["blunder_rate"],
                "jbs_v2_1": r_v2a["overall_score_100"], "jbs_v2_1_bl": r_v2a["blunder_rate"],
                "jbs_v2_hard": r_v2f["overall_score_100"], "jbs_v2_hard_bl": r_v2f["blunder_rate"],
                "jbs_v3": r_v3["overall_score_100"], "jbs_v3_bl": r_v3["blunder_rate"],
            },
            "gumbel_mcts_48": {
                "jbs_v2_1": gm_v2a["overall_score_100"], "jbs_v2_1_bl": gm_v2a["blunder_rate"],
                "jbs_v3": gm_v3["overall_score_100"], "jbs_v3_bl": gm_v3["blunder_rate"],
            },
            "nn_policy": {
                "jbs_v2_1": nn_v2a["overall_score_100"], "jbs_v2_1_bl": nn_v2a["blunder_rate"],
                "jbs_v3": nn_v3["overall_score_100"], "jbs_v3_bl": nn_v3["blunder_rate"],
            },
        }

    jbs_base = _eval_jbs_4(base_model, "V7.4_Soup")
    jbs_cand = _eval_jbs_4(cand_model, "V7.5")

    # 3) JBS-L2 64 局 p4_hybrid(V7.5, 350ms) vs expert2 (同种子 20261129 对照 Batch 72 的 61.72%)
    ensure_default_nnue_loaded()
    l2_vs_exp = run_jbs_l2_duplicate(
        spec_a="p4_hybrid", spec_b="expert2", boards_per_track=8, seed=20261129,
        model_a=cand_model, time_limit_ms=350, device=device,
    )
    print(
        f"[GATE-3 | L2 64g V7.5 vs expert2] {l2_vs_exp['wins_a']}W/{l2_vs_exp['draws']}D/{l2_vs_exp['losses_a']}L "
        f"= {l2_vs_exp['score_rate_a']*100:.2f}% | SPRT={l2_vs_exp['sprt']['decision']} (LLR={l2_vs_exp['sprt']['llr']:+.2f}) "
        f"| paired_delta={l2_vs_exp['paired_delta']['mean']:+.2f}",
        flush=True,
    )

    # 4A) 32 局 JBS-L2 p4_hybrid(260ms) V7.5 vs V7.4_Soup
    ensure_default_nnue_loaded()
    h2h_l2_32g = run_jbs_l2_duplicate(
        spec_a="p4_hybrid", spec_b="p4_hybrid", boards_per_track=4, seed=20261203,
        model_a=cand_model, model_b=base_model, time_limit_ms=260, device=device,
    )
    print(
        f"[GATE-4A | L2 Hybrid 32g V7.5 vs V7.4_Soup] {h2h_l2_32g['wins_a']}W/{h2h_l2_32g['draws']}D/{h2h_l2_32g['losses_a']}L "
        f"= {h2h_l2_32g['score_rate_a']*100:.2f}%",
        flush=True,
    )

    # 4B) 24 局 ply 0 全盘 25v25 Gumbel-36 V7.5 vs V7.4_Soup
    fb_gumbel_24g = run_fullboard_25v25_duplicate(
        "gumbel_mcts_36", cand_model, base_model, n_boards=12, seed=202675, device=device
    )
    print(
        f"[GATE-4B | Full-Board Gumbel-36 24g V7.5 vs V7.4_Soup] {fb_gumbel_24g['wins_a']}W/{fb_gumbel_24g['draws']}D/{fb_gumbel_24g['losses_a']}L "
        f"= {fb_gumbel_24g['score_rate_a']*100:.2f}% avg_plies={fb_gumbel_24g['avg_plies']}",
        flush=True,
    )

    # 4C) 24 局 ply 0 全盘 25v25 p4hybrid_ms220 V7.5 vs V7.4_Soup
    ensure_default_nnue_loaded()
    fb_hyb_24g = run_fullboard_25v25_duplicate(
        "p4hybrid_ms220", cand_model, base_model, n_boards=12, seed=202689, device=device
    )
    print(
        f"[GATE-4C | Full-Board p4hybrid 24g V7.5 vs V7.4_Soup] {fb_hyb_24g['wins_a']}W/{fb_hyb_24g['draws']}D/{fb_hyb_24g['losses_a']}L "
        f"= {fb_hyb_24g['score_rate_a']*100:.2f}% avg_plies={fb_hyb_24g['avg_plies']}",
        flush=True,
    )

    # 5) 四局真人实战全部 13 处临床分水岭
    ensure_default_nnue_loaded()
    clin_3g = _audit_human_3games(cand_model)
    clin_1202 = _audit_game_20261202(cand_model, device=device)
    print(f"[GATE-5 | Clinical] game_20261202 passed={clin_1202['passed_count']}/5", flush=True)

    protected = [
        "models/best.pt", "models/v5_1_62ch_rl.pt", "models/v6_1_74ch_rl.pt",
        "models/v7_1_74ch_wdl_rl.pt", "models/v7_2_74ch_wdl_rl.pt", "models/v7_3_74ch_wdl_rl.pt",
        "models/v7_4_74ch_wdl_rl.pt", "models/v7_4_soup_74ch_wdl_rl.pt",
        "models/nnue_v5_mb.jnnue", "models/nnue_v8_mb.jnnue", "junqi/jbs_v2_hard.py",
    ]
    hashes = {p: _sha256(p) for p in protected if os.path.exists(p)}

    c_p4 = jbs_cand["p4_hybrid"]
    b_p4 = jbs_base["p4_hybrid"]
    promote_recommended = (
        off_cand["accepted"]
        and c_p4["jbs_l1"] == 100.0
        and c_p4["jbs_v2_1_bl"] == 0.0
        and c_p4["jbs_v2_hard_bl"] == 0.0
        and c_p4["jbs_v2_hard"] >= b_p4["jbs_v2_hard"] - 0.5
        and c_p4["jbs_v3"] >= b_p4["jbs_v3"] - 0.5
        and l2_vs_exp["score_rate_a"] >= 0.60
        and l2_vs_exp["sprt"]["decision"] == "accept_h1"
        and fb_hyb_24g["score_rate_a"] >= 0.50
        and fb_gumbel_24g["score_rate_a"] >= 0.50
        and (fb_hyb_24g["score_rate_a"] > 0.50 or fb_gumbel_24g["score_rate_a"] > 0.50 or h2h_l2_32g["score_rate_a"] > 0.50)
        and clin_1202["passed_count"] == 5
    )

    report = {
        "batch": 73,
        "stage": "P3 / P4 (V7.5 8-Gen Elite-League 64/120 RL vs V7.4_Soup 6D Unloaded Gate)",
        "candidate_model": cand_model,
        "candidate_sha256": _sha256(cand_model),
        "baseline_model": base_model,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "offline_v7_4_soup": off_base,
        "offline_v7_5": off_cand,
        "jbs_v7_4_soup": jbs_base,
        "jbs_v7_5": jbs_cand,
        "jbs_l2_64g_v7_5_vs_expert2": l2_vs_exp,
        "h2h_32g_l2_hybrid_v7_5_vs_v7_4_soup": h2h_l2_32g,
        "h2h_24g_fullboard_gumbel36_v7_5_vs_v7_4_soup": fb_gumbel_24g,
        "h2h_24g_fullboard_hybrid220_v7_5_vs_v7_4_soup": fb_hyb_24g,
        "clinical_3games_audit": clin_3g,
        "clinical_game_20261202_audit": clin_1202,
        "promote_recommended": promote_recommended,
        "sha256_integrity": hashes,
    }
    os.makedirs("reports", exist_ok=True)
    out_p = "reports/batch73_v7_5_grand_gate.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[GATE] 全部完成 ({report['elapsed_sec']:.1f}s) | promote_recommended={promote_recommended} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
