"""Phase 4 production wiring, graceful NNUE fallback, and protected-baseline integrity tests."""
from __future__ import annotations

import hashlib
import json
import os

from junqi.ai import ExpertAgent, default_v3_model_path
from junqi.config import EvalWeights, RuleConfig, SearchConfig
from junqi.gui import resolve_gui_expert_weights
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.nnue import DEFAULT_NNUE_PATH, ensure_default_nnue_loaded
from junqi.state import deal


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_default_v3_model_points_to_v7_4_soup():
    mp = default_v3_model_path()
    assert mp == "models/v7_4_soup_74ch_wdl_rl.pt"
    assert os.path.isfile(mp)
    hyb = HybridDecisionEngine(model_path=mp, tactical_depth=2, time_limit_ms=60, device="cpu", seed=42)
    assert getattr(hyb.net, "in_channels", 0) == 74
    assert getattr(hyb.net, "attn_blocks", 0) == 3
    assert getattr(hyb.net, "use_pointer_policy", False) is True
    assert getattr(hyb.net, "use_card_scalars", False) is True
    assert getattr(hyb.net, "use_macro_wdl", False) is True
    import random
    st = deal(random.Random(42), RuleConfig())
    acts = hyb.choose_actions(st, topn=2)
    assert len(acts) >= 1


def test_gui_expert_nnue_wiring_and_missing_file_fallback():
    assert DEFAULT_NNUE_PATH == "models/nnue_v8_mb.jnnue"
    w_ok = resolve_gui_expert_weights(EvalWeights())
    assert abs(w_ok.nnue_weight - 0.40) < 1e-9

    # Missing .jnnue file must gracefully degrade to nnue_weight == 0.0 without raising
    w_missing = resolve_gui_expert_weights(EvalWeights(), nnue_path="models/non_existent_xyz_999.jnnue")
    assert w_missing.nnue_weight == 0.0

    # Restore default NNUE and verify ExpertAgent runs cleanly with nnue_weight=0.40
    assert ensure_default_nnue_loaded()
    import random
    st = deal(random.Random(2026), RuleConfig())
    for _ in range(10):
        if st.is_terminal():
            break
        st = st.apply(st.legal_actions()[0])
    exp = ExpertAgent(SearchConfig(depth=2, time_limit_ms=60), weights=w_ok, seed=2026)
    scored = exp.choose_actions(st, topn=1)
    assert len(scored) == 1


def test_protected_baseline_weights_untouched():
    hash_file = "reports/overnight_protected_hashes.json"
    assert os.path.isfile(hash_file)
    with open(hash_file, encoding="utf-8") as f:
        recorded = json.load(f)
    hashes = recorded.get("hashes", recorded)
    for rel_path, expected_sha in hashes.items():
        if isinstance(expected_sha, dict):
            expected_sha = expected_sha.get("sha256", "")
        assert os.path.isfile(rel_path), f"Protected file missing: {rel_path}"
        actual_sha = _sha256(rel_path)
        assert actual_sha == expected_sha, f"Protected file modified! {rel_path}: {actual_sha} != {expected_sha}"
