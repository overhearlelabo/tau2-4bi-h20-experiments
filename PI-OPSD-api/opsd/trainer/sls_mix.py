"""Task-level SLS weights for ALFWorld's outcome and invalid-action rewards."""

import math
from collections import defaultdict
from statistics import fmean, pstdev


def task_weights(uids, successes, rewards, *, kappa, reward_scale, max_turns):
    """Return one weight per trajectory, with None for fully saturated groups."""
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("OPSD_SLS_KAPPA must be finite and positive")
    group_indices = defaultdict(list)
    for index, (uid, success, reward) in enumerate(zip(uids, successes, rewards, strict=True)):
        if success not in (0, 1) or not math.isfinite(reward):
            raise ValueError("SLS requires a binary outcome and a finite environment reward per rollout")
        group_indices[uid].append(index)

    # ALFWorld pays 10 on success and charges 0.1 per invalid action, all scaled uniformly.
    max_reward = 10.0 * reward_scale
    max_dispersion = (max_reward + 0.1 * max_turns * reward_scale) / 2
    weights = [None] * len(uids)
    for indices in group_indices.values():
        group_rewards = [rewards[i] for i in indices]
        if all(successes[i] == 1 and math.isclose(rewards[i], max_reward, abs_tol=1e-7) for i in indices):
            continue
        mastery = fmean(successes[i] for i in indices)
        dispersion = pstdev(group_rewards)
        weight = min(1.0, kappa * math.expm1(mastery) * dispersion / max_dispersion)
        for i in indices:
            weights[i] = weight
    return weights


def binary_task_weights(uids, successes, rewards, *, kappa):
    """SLS for tau2: raw binary outcome rewards, before overlong shaping.

    The maximum population standard deviation on [0, 1] is 0.5.
    All-success groups are saturated; all-failure groups retain pure distillation.
    """
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("OPSD_SLS_KAPPA must be finite and positive")
    groups = defaultdict(list)
    for i, (uid, success, reward) in enumerate(zip(uids, successes, rewards, strict=True)):
        if success not in (0, 1) or reward not in (0, 1) or success != reward:
            raise ValueError("tau2 SLS requires matching binary raw reward and success")
        groups[uid].append(i)
    weights = [None] * len(uids)
    for indices in groups.values():
        mastery = fmean(successes[i] for i in indices)
        if mastery == 1:
            continue
        dispersion = pstdev(rewards[i] for i in indices)
        weight = min(1.0, kappa * math.expm1(mastery) * dispersion / 0.5)
        for i in indices:
            weights[i] = weight
    return weights
def annealed_beta(step: int, *, beta_start: float, beta_end: float, start_step: int, end_step: int) -> float:
    """Linearly anneal OPSD ceiling beta from beta_start to beta_end over [start_step, end_step]."""
    for name, value in (("beta_start", beta_start), ("beta_end", beta_end)):
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be finite and in [0, 1]")
    if end_step <= start_step:
        return beta_end
    progress = min(1.0, max(0.0, (step - start_step) / (end_step - start_step)))
    return beta_start + (beta_end - beta_start) * progress


def monotone_binary_task_weights(uids, successes, rewards, *, beta: float):
    """Monotone SLS weights for tau2: lambda(p) = 1 - beta * (1 - p), with None for p == 1."""
    if not math.isfinite(beta) or not (0.0 <= beta <= 1.0):
        raise ValueError("SLS beta must be finite and in [0, 1]")
    groups = defaultdict(list)
    for i, (uid, success, reward) in enumerate(zip(uids, successes, rewards, strict=True)):
        if success not in (0, 1) or reward not in (0, 1) or success != reward:
            raise ValueError("tau2 SLS requires matching binary raw reward and success")
        groups[uid].append(i)
    weights = [None] * len(uids)
    for indices in groups.values():
        mastery = fmean(successes[i] for i in indices)
        if mastery == 1:
            continue
        weight = 1.0 - beta * (1.0 - mastery)
        for i in indices:
            weights[i] = weight
    return weights


def monotone_fail_only_task_weights(uids, successes, rewards, *, beta: float):
    """Failure-gated annealed SLS weights for tau2.

    - All-win groups (p_g == 1): None (saturated, masked out).
    - Failed rollouts (R_i == 0, including all-fail groups p_g == 0): lambda = 1 - beta * (1 - p_g),
      so w_SD = beta * (1 - p_g) guides failed rollouts with dense teacher credit.
    - Winning rollouts in mixed groups (R_i == 1, 0 < p_g < 1): lambda = 1.0 (w_SD = 0.0),
      so newly discovered winning trajectories receive pure GRPO without negative teacher penalty.
    """
    if not math.isfinite(beta) or not (0.0 <= beta <= 1.0):
        raise ValueError("SLS beta must be finite and in [0, 1]")
    groups = defaultdict(list)
    for i, (uid, success, reward) in enumerate(zip(uids, successes, rewards, strict=True)):
        if success not in (0, 1) or reward not in (0, 1) or success != reward:
            raise ValueError("tau2 SLS requires matching binary raw reward and success")
        groups[uid].append(i)
    weights = [None] * len(uids)
    for indices in groups.values():
        mastery = fmean(successes[i] for i in indices)
        if mastery == 1:
            continue
        fail_lambda = 1.0 - beta * (1.0 - mastery)
        for i in indices:
            weights[i] = fail_lambda if successes[i] == 0 else 1.0
    return weights


def state_routed_dual_params(uids, successes, rewards, *, beta: float, eta: float):
    """State-routed dual mechanism for tau2.

    Returns ``(weights, dual_gammas)`` aligned with ``uids``:
    - All-win groups (p_g == 1): weight=None (masked out), gamma=0.0.
    - All-fail groups (p_g == 0): weight=1 - beta (additive OPSD with w_SD=beta, since A_GRPO == 0),
      gamma=0.0.
    - Mixed groups (0 < p_g < 1): weight=1.0, gamma=eta * (1 - p_g) > 0, activating sign-preserving
      multiplicative credit redistribution ``A_hat = A_GRPO * ((1 - gamma) + gamma * clip(ratio))``.
    """
    if not math.isfinite(beta) or not (0.0 <= beta <= 1.0):
        raise ValueError("SLS beta must be finite and in [0, 1]")
    if not math.isfinite(eta) or not (0.0 <= eta <= 1.0):
        raise ValueError("SLS dual eta must be finite and in [0, 1]")
    groups = defaultdict(list)
    for i, (uid, success, reward) in enumerate(zip(uids, successes, rewards, strict=True)):
        if success not in (0, 1) or reward not in (0, 1) or success != reward:
            raise ValueError("tau2 SLS requires matching binary raw reward and success")
        groups[uid].append(i)
    weights = [None] * len(uids)
    dual_gammas = [0.0] * len(uids)
    for indices in groups.values():
        mastery = fmean(successes[i] for i in indices)
        if mastery == 1:
            continue
        if mastery == 0:
            fail_lambda = 1.0 - beta
            for i in indices:
                weights[i] = fail_lambda
                dual_gammas[i] = 0.0
        else:
            gamma = eta * (1.0 - mastery)
            for i in indices:
                weights[i] = 1.0
                dual_gammas[i] = gamma
    return weights, dual_gammas


def all_fail_mask(uids, successes):
    """Return per-trajectory bool indicating whether the trajectory belongs to an all-fail group (p_g == 0)."""
    groups = defaultdict(list)
    for i, uid in enumerate(uids):
        groups[uid].append(i)
    mask = [False] * len(uids)
    for indices in groups.values():
        if all(successes[i] == 0 for i in indices):
            for i in indices:
                mask[i] = True
    return mask


def summarize_binary_group_states(uids, successes):
    """Return group-level state fractions (all_fail, mixed, all_win) and mean pass rate."""
    groups = defaultdict(list)
    for i, uid in enumerate(uids):
        groups[uid].append(successes[i])
    if not groups:
        return {
            "sls/all_fail_frac": 0.0,
            "sls/mixed_frac": 0.0,
            "sls/all_win_frac": 0.0,
            "sls/pass_rate_mean": 0.0,
        }
    n_groups = len(groups)
    all_fail = sum(1 for vals in groups.values() if all(v == 0 for v in vals))
    all_win = sum(1 for vals in groups.values() if all(v == 1 for v in vals))
    mixed = n_groups - all_fail - all_win
    return {
        "sls/all_fail_frac": all_fail / n_groups,
        "sls/mixed_frac": mixed / n_groups,
        "sls/all_win_frac": all_win / n_groups,
        "sls/pass_rate_mean": fmean(successes),
    }
