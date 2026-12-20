"""Unit tests for H20 8-arm extensions: G4 fail-only, G5 state-routed dual, checkpoint pinning, and JSONL metrics."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

from opsd.trainer.sls_mix import (
    all_fail_mask,
    annealed_beta,
    monotone_binary_task_weights,
    monotone_fail_only_task_weights,
    state_routed_dual_params,
    summarize_binary_group_states,
)


def test_monotone_fail_only_weights():
    uids = ["g_fail"] * 4 + ["g_mix"] * 4 + ["g_win"] * 4
    successes = [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1]
    rewards = list(successes)
    beta = 0.08
    weights = monotone_fail_only_task_weights(uids, successes, rewards, beta=beta)
    # All-fail group (p=0): all 4 failed -> lambda = 1 - 0.08 = 0.92
    for w in weights[:4]:
        assert math.isclose(w, 0.92, rel_tol=1e-9)
    # Mixed group (p=0.5): winners -> 1.0 (pure GRPO); failures -> 1 - 0.08 * 0.5 = 0.96
    assert math.isclose(weights[4], 1.0, rel_tol=1e-9)
    assert math.isclose(weights[5], 0.96, rel_tol=1e-9)
    assert math.isclose(weights[6], 1.0, rel_tol=1e-9)
    assert math.isclose(weights[7], 0.96, rel_tol=1e-9)
    # All-win group (p=1.0): None (masked out)
    assert all(w is None for w in weights[8:])


def test_state_routed_dual_params():
    uids = ["g_fail"] * 4 + ["g_mix"] * 4 + ["g_win"] * 4
    successes = [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]
    rewards = list(successes)
    weights, gammas = state_routed_dual_params(uids, successes, rewards, beta=0.08, eta=0.6)
    # All-fail: additive OPSD (1 - 0.08), gamma = 0.0
    assert all(math.isclose(w, 0.92, rel_tol=1e-9) for w in weights[:4])
    assert all(g == 0.0 for g in gammas[:4])
    # Mixed (p=0.25): weight=1.0, gamma = 0.6 * (1 - 0.25) = 0.45
    assert all(w == 1.0 for w in weights[4:8])
    assert all(math.isclose(g, 0.45, rel_tol=1e-9) for g in gammas[4:8])
    # All-win: weight=None, gamma=0.0
    assert all(w is None for w in weights[8:])
    assert all(g == 0.0 for g in gammas[8:])


def test_group_state_summary():
    uids = ["a", "a", "b", "b", "c", "c"]
    successes = [0, 0, 1, 0, 1, 1]
    stats = summarize_binary_group_states(uids, successes)
    assert math.isclose(stats["sls/all_fail_frac"], 1 / 3)
    assert math.isclose(stats["sls/mixed_frac"], 1 / 3)
    assert math.isclose(stats["sls/all_win_frac"], 1 / 3)
    assert math.isclose(stats["sls/pass_rate_mean"], 0.5)


def test_annealed_beta_endpoints_and_fixed():
    assert math.isclose(annealed_beta(0, beta_start=0.08, beta_end=0.015, start_step=0, end_step=150), 0.08)
    assert math.isclose(annealed_beta(150, beta_start=0.08, beta_end=0.015, start_step=0, end_step=150), 0.015)
    assert math.isclose(annealed_beta(200, beta_start=0.08, beta_end=0.015, start_step=0, end_step=150), 0.015)
    # G7 fixed beta (no annealing)
    assert math.isclose(annealed_beta(100, beta_start=0.08, beta_end=0.08, start_step=0, end_step=0), 0.08)
    # G8 zero annealing sprint
    assert math.isclose(annealed_beta(0, beta_start=0.15, beta_end=0.0, start_step=0, end_step=140), 0.15)
    assert math.isclose(annealed_beta(140, beta_start=0.15, beta_end=0.0, start_step=0, end_step=140), 0.0)


def test_monotone_unchanged():
    uids = ["g1", "g1", "g2", "g2"]
    successes = [0, 1, 1, 1]
    weights = monotone_binary_task_weights(uids, successes, successes, beta=0.08)
    assert math.isclose(weights[0], 0.96)
    assert math.isclose(weights[1], 0.96)
    assert weights[2] is None and weights[3] is None


def test_sign_aligned_gate_and_softclip_math():
    # Pure Python numerical check of G6 (sign_aligned_gate) & G8 (softclip_calibrated)
    a_grpo = [0.0, 0.0, 1.0, 1.0, -1.0, -1.0]
    a_sdpo = [5.0, -5.0, 2.0, -20.0, -3.0, 10.0]
    lam = 0.9

    # G6: token-level sign gate — all-fail passes, mixed only keeps a_grpo * a_sdpo >= 0
    g6_mixed = []
    for g, s in zip(a_grpo, a_sdpo):
        aligned = (g == 0.0) or (g * s >= 0.0)
        eff_s = s if aligned else 0.0
        val = lam * g + (1.0 - lam) * eff_s
        g6_mixed.append(val)
        if g != 0.0:
            assert (val > 0) == (g > 0), f"G6 flipped sign: g={g}, s={s}, val={val}"
    # Winning token with teacher spike -20.0 must be gated off -> pure lam * g = 0.9
    assert math.isclose(g6_mixed[3], 0.9)
    # Failing token with teacher disagreement +10.0 must be gated off -> pure lam * g = -0.9
    assert math.isclose(g6_mixed[5], -0.9)
    # All-fail tokens retain teacher direction
    assert math.isclose(g6_mixed[0], 0.5) and math.isclose(g6_mixed[1], -0.5)

    # G8: tanh softclip + bounded RMS calibration
    tau = 2.0
    soft_sd = [tau * math.tanh(s / tau) for s in a_sdpo]
    assert max(abs(x) for x in soft_sd) <= tau
    rms_sd = math.sqrt(sum(x * x for x in soft_sd) / len(soft_sd) + 1e-8)
    mixed_g = [g for g in a_grpo if g != 0.0]
    rms_grpo = math.sqrt(sum(g * g for g in mixed_g) / len(mixed_g) + 1e-8)
    scale = min(4.0, max(0.25, rms_grpo / max(rms_sd, 1e-6)))
    cal_sd = [x * scale for x in soft_sd]
    rms_cal = math.sqrt(sum(x * x for x in cal_sd) / len(cal_sd))
    assert math.isclose(rms_cal, rms_grpo, rel_tol=1e-3)


def test_all_fail_mask_prevents_overlong_leak():
    uids = ["f", "f", "m", "m", "w", "w"]
    succ = [0, 0, 1, 0, 1, 1]
    af = all_fail_mask(uids, succ)
    assert af == [True, True, False, False, False, False]
    # Simulate an overlong-penalized all-fail group producing non-zero spurious a_grpo (+0.3, -0.3)
    raw_a_grpo = [0.3, -0.3, 1.0, -1.0, 0.0, 0.0]
    eff_a_grpo = [0.0 if flag else g for flag, g in zip(af, raw_a_grpo)]
    assert eff_a_grpo[:2] == [0.0, 0.0]
    assert eff_a_grpo[2:4] == [1.0, -1.0]


def test_verify_exported_tau2_checkout():
    from opsd.tau2_bench.source import verify_checkout

    root = Path(__file__).resolve().parents[4]
    tau2_dir = root / "cache/skyrl/tau2-bench/1d244f5dca42944b67a379b44bfeb9f5748f189d"
    assert verify_checkout(tau2_dir) == tau2_dir.resolve()


if __name__ == "__main__":
    test_monotone_fail_only_weights()
    test_state_routed_dual_params()
    test_group_state_summary()
    test_annealed_beta_endpoints_and_fixed()
    test_monotone_unchanged()
    test_sign_aligned_gate_and_softclip_math()
    test_all_fail_mask_prevents_overlong_leak()
    test_verify_exported_tau2_checkout()
    print("[PASS] All H20 SLS mode (G3-G8) and tau2-checkout unit tests passed!")
