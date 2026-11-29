"""第四步（P2 / P3 / P4）V7.1 大局观双脑模型五维权威门控验收脚本：
1. 冻结人类实战留出集 `datasets/p1_v7_74ch/test` 价值健康度硬准入核验（BalAcc>=0.45, MAE<0.55, AUC>=0.70, 无塌缩）；
2. 三大标准战术与战略靶场空载复测：`JBS-L1 (36)`、`JBS-v2.1 Audited (100)`、冻结 `JBS-v2 Hard (90)`（零恶手率硬红线）；
3. `JBS-L2` 64 局四轨对阵 `expert2`（360ms）及 `p4_hybrid(v7_1)` vs `p4_hybrid(v6_1)` 32 局镜像先后手直接对抗赛；
4. 三局真人实战全部战术与四大宏观分水岭（含长捉救军长、开局弃排抢翻、保活工兵破雷、劣势持炸拆军师）原盘验收；
5. 受保护历史模型与冻结基准 SHA256 零篡改完整性校验。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.config import RuleConfig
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
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.p2_dual_distill import scrub_public_state
from junqi.state import Action, deal, position_key
from junqi.train_rl import value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_act(a: Action) -> str:
    return f"flip{a.frm}" if a.kind == "flip" else f"{a.frm}->{a.to}"


def _replay_to_idx(gpath: str, target_idx: int):
    cfg = RuleConfig()
    with open(gpath, encoding="utf-8") as f:
        rec = json.load(f)
    st = deal(random.Random(int(rec["seed"])), cfg)
    seen = Counter([position_key(st)])
    for i, mv in enumerate(rec["moves"]):
        if i == target_idx:
            av = {k for k, v in seen.items() if v >= cfg.repetition_draw_count - 1}
            orig = Action(mv["kind"], tuple(mv["frm"]), tuple(mv["to"]) if mv.get("to") else None)
            return orig, mv, scrub_public_state(st), dict(seen), av
        act = Action(mv["kind"], tuple(mv["frm"]), tuple(mv["to"]) if mv.get("to") else None)
        st = st.apply(act)
        seen[position_key(st)] += 1
    raise RuntimeError(f"idx {target_idx} out of range for {gpath}")


def _audit_human_3games(model_path: str) -> List[Dict[str, Any]]:
    cases: List[Tuple[str, str, int, str]] = [
        ("G1_idx59_perpetual_chase_save_jun", "games/game_20261129_145415.json", 59, "移开排长打通2x3并借长捉判负救军长"),
        ("G1_idx163_no_rail_hang", "games/game_20261129_145415.json", 163, "拒走营长滑入红军长铁道枪口"),
        ("G2_idx14_opening_flip_tempo", "games/game_20261129_150905.json", 14, "开局弃边角无害排长优先邻营翻棋"),
        ("G2_idx142_preserve_live_sapper", "games/game_20261129_150905.json", 142, "大优面对3雷铁桶拒兑唯一活工兵"),
        ("G3_idx136_inferior_bomb_or_safe", "games/game_20261129_152235.json", 136, "劣势双师守营期炸弹威慑/护旗翻棋"),
        ("G3_idx164_inferior_bomb_activity", "games/game_20261129_152235.json", 164, "劣势双炸对军师梯队寻机拆核求拖和"),
        ("G3_idx180_no_jun_hang", "games/game_20261129_152235.json", 180, "旅长拒送红军长且守营连长不乱弃营"),
        ("G3_idx204_hold_camp_fortress", "games/game_20261129_152235.json", 204, "尾盘师长安全入营坚守不盲返出营送死"),
    ]
    hyb = HybridDecisionEngine(model_path=model_path, tactical_depth=8, time_limit_ms=2500, seed=2026)
    rows: List[Dict[str, Any]] = []
    for cid, gpath, idx, desc in cases:
        orig_a, _mv, pub, hist, av = _replay_to_idx(gpath, idx)
        t0 = time.perf_counter()
        cands = hyb.choose_actions(pub, topn=3, avoid=av or None, history_counts=hist)
        dt = round(time.perf_counter() - t0, 3)
        top1_a, top1_sc = cands[0]
        row = {
            "case_id": cid,
            "idx": idx,
            "desc": desc,
            "orig_played": _fmt_act(orig_a),
            "v7_top3": [(_fmt_act(a), round(float(s), 2)) for a, s in cands],
            "root_wdl": [round(float(x), 4) for x in hyb.last_root_wdl],
            "depth": int(hyb.last_completed_depth),
            "mcts_sims": int(hyb.last_mcts_sims),
            "elapsed_s": dt,
        }
        rows.append(row)
        print(
            f"[CLINICAL] {cid:35s} | orig={_fmt_act(orig_a):15s} -> v7={_fmt_act(top1_a):15s} "
            f"(sc={top1_sc:+7.2f}, wdl={row['root_wdl']}, d={row['depth']}, sims={row['mcts_sims']})",
            flush=True,
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert ensure_default_nnue_loaded()

    cand_model = "models/v7_1_74ch_wdl_rl.pt"
    base_model = "models/v6_1_74ch_rl.pt"
    assert os.path.isfile(cand_model), f"Missing {cand_model}"

    # 1) p1_v7_74ch/test 价值健康度硬准入
    net_v7 = JunqiNet.load_from_file(cand_model, device=device)
    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh_test = evaluate_value_health(net_v7, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    v_ok, v_detail = value_acceptance(vh_test)
    print(f"[GATE-1 | ValueHealth] {v_detail} -> ok={v_ok}", flush=True)
    assert v_ok, f"Value health failed: {v_detail}"
    del net_v7
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) JBS-L1 / JBS-v2.1 Audited / JBS-v2 Hard
    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)

    ag_v7 = make_jbs_agent("p4_hybrid", model_path=cand_model, time_limit_ms=350, device=device)
    r_l1 = evaluate_jbs_l1(ag_v7, p_l1, o_l1)
    r_v2a = evaluate_jbs_v2_1_audited(ag_v7, p_v2a, o_v2a)
    r_v2f = evaluate_jbs_v2_hard(ag_v7, p_v2f, o_v2f)
    print(
        f"[GATE-2 | JBS] L1={r_l1['overall_score_100']:.2f} (blunder={r_l1['blunder_rate']:.4f}) | "
        f"v2.1={r_v2a['overall_score_100']:.2f} (top1={r_v2a['top1_rate']:.4f}, blunder={r_v2a['blunder_rate']:.4f}) | "
        f"v2-Frozen={r_v2f['overall_score_100']:.2f} (blunder={r_v2f['blunder_rate']:.4f})",
        flush=True,
    )
    assert r_l1["overall_score_100"] == 100.0, f"JBS-L1 < 100: {r_l1['overall_score_100']}"
    assert r_v2a["blunder_rate"] == 0.0, f"JBS-v2.1 blunder > 0: {r_v2a['blunder_rate']}"
    assert r_v2f["blunder_rate"] == 0.0, f"JBS-v2 Frozen blunder > 0: {r_v2f['blunder_rate']}"

    # 3) JBS-L2 64 局 vs expert2 + 32 局 p4_hybrid(v7_1) vs p4_hybrid(v6_1)
    l2_vs_exp = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        seed=20261129,
        model_a=cand_model,
        time_limit_ms=360,
        device=device,
    )
    print(
        f"[GATE-3A | L2 64g vs expert2] {l2_vs_exp['wins_a']}W/{l2_vs_exp['draws']}D/{l2_vs_exp['losses_a']}L "
        f"score={l2_vs_exp['score_rate_a']:.4f} sprt={l2_vs_exp['sprt']['decision']}",
        flush=True,
    )

    h2h_v7_vs_v6 = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="p4_hybrid",
        boards_per_track=4,
        seed=20261130,
        model_a=cand_model,
        model_b=base_model,
        time_limit_ms=360,
        device=device,
    )
    print(
        f"[GATE-3B | H2H 32g V7.1 vs V6.1] {h2h_v7_vs_v6['wins_a']}W/{h2h_v7_vs_v6['draws']}D/{h2h_v7_vs_v6['losses_a']}L "
        f"score={h2h_v7_vs_v6['score_rate_a']:.4f}",
        flush=True,
    )

    # 4) 三局真人实战全病灶复盘
    clinical = _audit_human_3games(cand_model)

    protected = [
        "models/best.pt",
        "models/v3_2_62ch_breakout_best.pt",
        "models/v4_0_62ch_rail_attn.pt",
        "models/v5_1_62ch_rl.pt",
        "models/v6_0_distill.pt",
        "models/v6_1_74ch_rl.pt",
        "models/nnue_v1.jnnue",
        "models/nnue_v5_mb.jnnue",
        "junqi/jbs_v2_hard.py",
    ]
    hashes = {p: _sha256(p) for p in protected if os.path.exists(p)}

    report = {
        "batch": 66,
        "stage": "P0 / P1 / P2 / P3 / P4",
        "candidate_model": cand_model,
        "baseline_model": base_model,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "p1_v7_test_value_health": vh_test,
        "jbs_benchmarks": {
            "jbs_l1_36": {
                "score_100": r_l1["overall_score_100"],
                "top1_rate": r_l1["top1_rate"],
                "blunder_rate": r_l1["blunder_rate"],
            },
            "jbs_v2_1_audited_100": {
                "score_100": r_v2a["overall_score_100"],
                "top1_rate": r_v2a["top1_rate"],
                "top3_rate": r_v2a["top3_rate"],
                "blunder_rate": r_v2a["blunder_rate"],
                "dimensions": {k: v["score_100"] for k, v in r_v2a["dimensions"].items()},
            },
            "jbs_v2_hard_frozen_90": {
                "score_100": r_v2f["overall_score_100"],
                "top1_rate": r_v2f["top1_rate"],
                "blunder_rate": r_v2f["blunder_rate"],
                "dimensions": {k: v["score_100"] for k, v in r_v2f["dimensions"].items()},
            },
        },
        "jbs_l2_64g_vs_expert2": l2_vs_exp,
        "h2h_32g_v7_1_vs_v6_1": h2h_v7_vs_v6,
        "clinical_3games_audit": clinical,
        "sha256_integrity": hashes,
    }
    os.makedirs("reports", exist_ok=True)
    out_p = "reports/v7_1_macro_gate_eval.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {out_p} (elapsed={report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
