"""合成并检验 V7.4 三冠王模型汤 (`models/v7_4_soup_74ch_wdl_rl.pt`)：
融合同盆地三代互补自博弈冠军（总计 1,088 局自博弈轨迹）：
- `V7.4` (全盘 25v25 52.08% 胜 V7.2 + 人类留出集 BalAcc=0.495 / AUC=0.788)
- `V7.2` (JBS-v2 Frozen=85.00 + Gumbel-32 53.91% 胜 V6.1)
- `V7.3` (独立错题 Top-1=38.59% + 纯神经 Gumbel-48 v2.1=89.60)
"""
from __future__ import annotations

import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.jbs_suite import _compute_oracle_scores, build_jbs_l1_puzzles, evaluate_jbs_l1, make_jbs_agent
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles, evaluate_jbs_v2_1_audited
from junqi.jbs_v2_hard import build_jbs_v2_hard_puzzles, compute_jbs_v2_oracle_scores, evaluate_jbs_v2_hard
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.run_v7_4_elite_rl import recalibrate_bn_stats
from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ensure_default_nnue_loaded()

    m72 = JunqiNet.load_from_file("models/v7_2_74ch_wdl_rl.pt", device=device)
    m73 = JunqiNet.load_from_file("models/v7_3_74ch_wdl_rl.pt", device=device)
    m74 = JunqiNet.load_from_file("models/v7_4_74ch_wdl_rl.pt", device=device)

    p1_tr_x = load_p1_arrays("datasets/p1_v7_74ch", "train")["x"]
    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=202674 + 99)

    soup = JunqiNet.load_from_file("models/v7_4_74ch_wdl_rl.pt", device=device)
    sd72, sd73, sd74 = m72.state_dict(), m73.state_dict(), m74.state_dict()
    sd_s = copy.deepcopy(sd74)
    for k in sd_s:
        if sd_s[k].is_floating_point():
            if k.startswith(("macro_value_head", "card_value_head", "value_head", "value_logit_adj")):
                # 价值与宏观相变头倾斜 V7.4 (0.55) + V7.2 (0.30) + V7.3 (0.15)
                sd_s[k] = 0.55 * sd74[k] + 0.30 * sd72[k] + 0.15 * sd73[k]
            else:
                # 共享主干与指针策略头均衡融合三冠王 (0.40 V7.4 + 0.35 V7.2 + 0.25 V7.3)
                sd_s[k] = 0.40 * sd74[k] + 0.35 * sd72[k] + 0.25 * sd73[k]
    soup.load_state_dict(sd_s)
    recalibrate_bn_stats(soup, p1_tr_x, device=device)

    out_pt = "models/v7_4_soup_74ch_wdl_rl.pt"
    soup.save(out_pt)

    vh = evaluate_value_health(soup, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    mv = evaluate_macro_val_suite(soup, va_macro, device=device)
    bv = evaluate_hard_npz(soup, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    print(
        f"[SOUP | Offline] BalAcc={vh['balanced_acc']:.4f} MAE={vh['mae']:.4f} AUC={vh['auc']:.4f} | "
        f"macro={mv['macro_good_rate']:.4f} (kl={mv['macro_wdl_kl']:.4f}) | "
        f"blunder_top1={bv['top1_near_opt_rate']:.4f} bl25={bv['blunder_rate_25']:.4f} regret={bv['mean_regret']:.2f}",
        flush=True,
    )

    ag = make_jbs_agent("p4_hybrid", model_path=out_pt, time_limit_ms=350, device=device)
    p1 = build_jbs_l1_puzzles()
    o1 = _compute_oracle_scores(p1)
    pv2a = build_jbs_v2_1_audited_puzzles()
    ov2a = compute_jbs_v2_oracle_scores(pv2a, 6, 250)
    pv2f = build_jbs_v2_hard_puzzles()
    ov2f = compute_jbs_v2_oracle_scores(pv2f, 6, 250)
    r1 = evaluate_jbs_l1(ag, p1, o1)
    ra = evaluate_jbs_v2_1_audited(ag, pv2a, ov2a)
    rf = evaluate_jbs_v2_hard(ag, pv2f, ov2f)
    ag_gm = make_jbs_agent("gumbel_mcts_48", model_path=out_pt, device=device)
    gm = evaluate_jbs_v2_1_audited(ag_gm, pv2a, ov2a)
    print(
        f"[SOUP | JBS] L1={r1['overall_score_100']:.2f} | "
        f"v2.1={ra['overall_score_100']:.2f} (top1={ra['top1_rate']:.4f}, bl={ra['blunder_rate']:.4f}) | "
        f"v2-Frozen={rf['overall_score_100']:.2f} (bl={rf['blunder_rate']:.4f}) | "
        f"Gumbel48_v2.1={gm['overall_score_100']:.2f} (top1={gm['top1_rate']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
