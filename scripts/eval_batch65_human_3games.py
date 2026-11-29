"""第六十五批（P1 / P4）三局真人实战复盘根因修复与权威基准验收脚本：
1. 三局真人实战（game_20261129_145415 / 150905 / 152235）关键病灶步在 GUI 深算档（5000ms）原盘复测对比；
2. p4_hybrid(v6_1) 在 JBS-L1 (36)、JBS-v2.1 Audited (100) 与冻结 JBS-v2 Hard (90) 空载验收；
3. 标准 JBS-L2 64 局四轨实战赛（seed=20261129，360ms）；
4. 受保护模型与冻结题库 SHA256 完整性核验。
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.analysis import is_dead_draw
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
from junqi.nnue import ensure_default_nnue_loaded
from junqi.p2_dual_distill import scrub_public_state
from junqi.state import Action, deal, position_key


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_act(a: Action) -> str:
    if a.kind == "flip":
        return f"flip{a.frm}"
    return f"{a.frm}->{a.to}"


def _replay_to_ply(gpath: str, target_ply: int):
    cfg = RuleConfig()
    with open(gpath, encoding="utf-8") as f:
        rec = json.load(f)
    st = deal(random.Random(int(rec["seed"])), cfg)
    seen = Counter([position_key(st)])
    for i, mv in enumerate(rec["moves"]):
        if i == target_ply:
            av = {k for k, v in seen.items() if v >= cfg.repetition_draw_count - 1}
            orig = Action(mv["kind"], tuple(mv["frm"]), tuple(mv["to"]) if mv.get("to") else None)
            return orig, mv, scrub_public_state(st), dict(seen), av
        act = Action(mv["kind"], tuple(mv["frm"]), tuple(mv["to"]) if mv.get("to") else None)
        st = st.apply(act)
        seen[position_key(st)] += 1
    raise RuntimeError(f"ply {target_ply} out of range for {gpath}")


def _audit_clinical_cases() -> List[Dict[str, Any]]:
    cases: List[Tuple[str, str, int, str]] = [
        ("G1_Ply31_bomb_waste", "games/game_20261129_145415.json", 31, "避免蓝炸弹(1,3)->(1,2)空走送红营长白换"),
        ("G1_Ply55_save_jun", "games/game_20261129_145415.json", 55, "驻营蓝营长(9,1)腾笼救下蓝军长(10,1)"),
        ("G1_Ply59_no_corner_coffin", "games/game_20261129_145415.json", 59, "蓝军长(11,1)拒吃(11,0)工兵自锁死角"),
        ("G1_Ply163_no_rail_hang", "games/game_20261129_145415.json", 163, "拒走蓝营长(9,2)->(10,2)滑入红军长铁道枪口"),
        ("G2_Ply122_no_forced_trade", "games/game_20261129_150905.json", 122, "避免0-ply先验压迫蓝师长(1,0)->(3,0)盲目兑子"),
        ("G2_Ply180_late_heavy_breakout", "games/game_20261129_150905.json", 180, "1暗子大优尾盘司/军/师解禁出营前压破局"),
        ("G3_Ply140_no_si_rail_hang", "games/game_20261129_152235.json", 140, "拒走蓝营长(10,4)->(10,0)送红司令一步白吃"),
        ("G3_Ply180_no_jun_hang", "games/game_20261129_152235.json", 180, "拒走蓝旅长(0,1)->(1,1)送红军长且守营连长不乱跑"),
        ("G3_Ply192_hold_camp_defense", "games/game_20261129_152235.json", 192, "纯明劣势守营允许行营间安全互倒"),
        ("G3_Ply204_no_false_dead_draw", "games/game_20261129_152235.json", 204, "修复is_dead_draw误判导致0.0s盲走连长出营送死"),
    ]
    hyb_deep = HybridDecisionEngine(
        model_path="models/v6_1_74ch_rl.pt",
        tactical_depth=9,
        time_limit_ms=5000,
        seed=2026,
    )
    results: List[Dict[str, Any]] = []
    for cid, gpath, ply, desc in cases:
        orig_act, orig_mv, pub, hist, av = _replay_to_ply(gpath, ply)
        dd_now, dd_reason = is_dead_draw(pub)
        t0 = time.perf_counter()
        cands = hyb_deep.choose_actions(pub, topn=3, avoid=av or None, history_counts=hist)
        dt = round(time.perf_counter() - t0, 3)
        new_top1, new_score = cands[0]
        results.append(
            {
                "case_id": cid,
                "ply": ply,
                "desc": desc,
                "orig_move": _fmt_act(orig_act),
                "orig_ai_time_s": orig_mv.get("ai_time_s"),
                "new_top1": _fmt_act(new_top1),
                "new_score": round(float(new_score), 2),
                "new_depth": int(hyb_deep.last_completed_depth),
                "new_mcts_sims": int(hyb_deep.last_mcts_sims),
                "new_time_s": dt,
                "is_dead_draw_now": bool(dd_now),
                "dead_draw_reason": dd_reason,
                "changed_from_blunder": new_top1 != orig_act,
            }
        )
        print(
            f"[CLINICAL] {cid:30s} | orig={_fmt_act(orig_act):16s} -> "
            f"new={_fmt_act(new_top1):16s} (score={new_score:+7.2f}, d={hyb_deep.last_completed_depth}, t={dt:.2f}s)",
            flush=True,
        )
    return results


def main() -> None:
    t0 = time.perf_counter()
    assert ensure_default_nnue_loaded()

    clinical = _audit_clinical_cases()

    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)

    ag_hyb = make_jbs_agent("p4_hybrid", model_path="models/v6_1_74ch_rl.pt", time_limit_ms=350)
    r_l1 = evaluate_jbs_l1(ag_hyb, p_l1, o_l1)
    r_v2a = evaluate_jbs_v2_1_audited(ag_hyb, p_v2a, o_v2a)
    r_v2f = evaluate_jbs_v2_hard(ag_hyb, p_v2f, o_v2f)

    print(
        f"[BENCH] JBS-L1={r_l1['overall_score_100']:.2f} (blunder={r_l1['blunder_rate']:.4f}) | "
        f"JBS-v2.1={r_v2a['overall_score_100']:.2f} (top1={r_v2a['top1_rate']:.4f}, blunder={r_v2a['blunder_rate']:.4f}) | "
        f"JBS-v2-Frozen={r_v2f['overall_score_100']:.2f} (blunder={r_v2f['blunder_rate']:.4f})",
        flush=True,
    )

    assert r_l1["overall_score_100"] == 100.0, f"JBS-L1 regression: {r_l1['overall_score_100']}"
    assert r_v2a["blunder_rate"] == 0.0, f"JBS-v2.1 blunder regression: {r_v2a['blunder_rate']}"
    assert r_v2f["blunder_rate"] == 0.0, f"JBS-v2 Hard blunder regression: {r_v2f['blunder_rate']}"

    l2_res = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        seed=20261129,
        model_a="models/v6_1_74ch_rl.pt",
        time_limit_ms=360,
    )
    print(
        f"[JBS-L2 64g] {l2_res['wins_a']}W/{l2_res['draws']}D/{l2_res['losses_a']}L "
        f"score={l2_res['score_rate_a']:.4f} sprt={l2_res['sprt']['decision']}",
        flush=True,
    )

    protected = [
        "models/best.pt",
        "models/v3_2_62ch_breakout_best.pt",
        "models/v4_0_62ch_rail_attn.pt",
        "models/nnue_v1.jnnue",
        "models/v6_1_74ch_rl.pt",
        "models/nnue_v5_mb.jnnue",
        "junqi/jbs_v2_hard.py",
    ]
    hashes = {p: _sha256(p) for p in protected if os.path.exists(p)}

    report = {
        "batch": 65,
        "stage": "P1 / P4",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "clinical_3games_deep5s": clinical,
        "p4_hybrid_v6_1": {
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
        "jbs_l2_64g_360ms": l2_res,
        "sha256_integrity": hashes,
    }
    os.makedirs("reports", exist_ok=True)
    out_path = "reports/batch65_human_3games_clinical_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
