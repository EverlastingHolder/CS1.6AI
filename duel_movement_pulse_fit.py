"""Fit a cautious screen-conditioned action-value table from random movement pulses.

Each input row describes one uniformly randomized movement interval with its
eight-element screen observation and measured short-horizon reward. The model
shares a state-value estimate across actions and learns shrunken action
residuals. Scenario-blocked validation uses the known 1/4 randomization
probability to estimate the learned policy's value against the ordinary action.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Iterable, Mapping

import numpy as np


ACTION_NAMES = ("forward", "strafe_left", "strafe_right", "stand")
FEATURE_NAMES = (
    "bias",
    "directly_seen",
    "signed_bearing",
    "box_height",
    "recency",
    "bearing_velocity",
    "cover_left",
    "cover_right",
)
INTERVAL_SECONDS = 0.50
MINIMUM_GAIN = 0.04
RIDGE_STRENGTH = 4.0
ACTION_COUNT = len(ACTION_NAMES)
FEATURE_COUNT = len(FEATURE_NAMES)
PROPENSITY = 1.0 / ACTION_COUNT


def _integer(value: object, field: str, row_index: int, upper: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"transition {row_index}: {field} must be an integer")
    if value < 0 or (upper is not None and value >= upper):
        constraint = f" in 0..{upper - 1}" if upper is not None else " nonnegative"
        raise ValueError(f"transition {row_index}: {field} must be{constraint}")
    return value


def _transition(
    row: Mapping[str, object], row_index: int,
) -> tuple[str, str, int, int, np.ndarray, float, bool]:
    required = {"scenario", "round", "action", "ordinary_action", "features", "reward"}
    missing = required - row.keys()
    if missing:
        raise ValueError(f"transition {row_index}: missing fields {sorted(missing)}")

    scenario, round_id = row["scenario"], row["round"]
    if not isinstance(scenario, str) or not scenario:
        raise ValueError(f"transition {row_index}: scenario must be a nonempty string")
    if not isinstance(round_id, str) or not round_id:
        raise ValueError(f"transition {row_index}: round must be a nonempty string")

    action = _integer(row["action"], "action", row_index, ACTION_COUNT)
    ordinary_action = _integer(row["ordinary_action"], "ordinary_action", row_index, ACTION_COUNT)
    try:
        features = np.asarray(row["features"], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"transition {row_index}: features must be eight finite numbers") from error
    if features.shape != (FEATURE_COUNT,) or not np.isfinite(features).all():
        raise ValueError(f"transition {row_index}: features must be eight finite numbers")
    if not math.isclose(float(features[0]), 1.0, abs_tol=1e-6):
        raise ValueError(f"transition {row_index}: features[0] must be the bias 1")
    if features[1] not in (0.0, 1.0):
        raise ValueError(f"transition {row_index}: directly_seen must be 0 or 1")
    if np.any(np.abs(features[2]) > 1.0 + 1e-6):
        raise ValueError(f"transition {row_index}: signed_bearing must be normalized to [-1, 1]")
    if np.any((features[3:5] < -1e-6) | (features[3:5] > 1.0 + 1e-6)):
        raise ValueError(f"transition {row_index}: box_height and recency must be normalized to [0, 1]")
    if np.any(np.abs(features[5]) > 1.0 + 1e-6):
        raise ValueError(f"transition {row_index}: bearing_velocity must be normalized to [-1, 1]")
    if np.any((features[6:8] < -1e-6) | (features[6:8] > 1.0 + 1e-6)):
        raise ValueError(f"transition {row_index}: cover scores must be in [0, 1]")

    ordinary_diagonal = row.get("ordinary_diagonal", False)
    if not isinstance(ordinary_diagonal, bool):
        raise ValueError(f"transition {row_index}: ordinary_diagonal must be a boolean")

    try:
        reward = float(row["reward"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"transition {row_index}: reward must be finite and between -1 and 1") from error
    if not math.isfinite(reward) or not -1.0 <= reward <= 1.0:
        raise ValueError(f"transition {row_index}: reward must be finite and between -1 and 1")
    return scenario, round_id, action, ordinary_action, features, reward, ordinary_diagonal


def _design(features: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Represent Q(s,a) as one shared linear value plus an action residual."""
    result = np.zeros((len(features), FEATURE_COUNT * (ACTION_COUNT + 1)), dtype=np.float64)
    result[:, :FEATURE_COUNT] = features
    for action in range(ACTION_COUNT):
        rows = actions == action
        start = FEATURE_COUNT * (action + 1)
        result[rows, start:start + FEATURE_COUNT] = features[rows]
    return result


def _fit_coefficients(features: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> np.ndarray:
    design = _design(features, actions)
    penalty = np.eye(design.shape[1], dtype=np.float64) * RIDGE_STRENGTH
    # Keep the shared intercept near the empirical reward mean while allowing
    # the residual intercepts to shrink toward zero.
    penalty[0, 0] = 1e-6
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ rewards)
    shared = coefficients[:FEATURE_COUNT]
    residuals = coefficients[FEATURE_COUNT:].reshape(ACTION_COUNT, FEATURE_COUNT)
    return residuals + shared


def _scores(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return features @ weights.T


def _decisions(scores: np.ndarray, ordinary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    proposed = np.argmax(scores, axis=1)
    best = scores[np.arange(len(scores)), proposed]
    fallback = scores[np.arange(len(scores)), ordinary]
    chosen = np.where(best > fallback + MINIMUM_GAIN, proposed, ordinary)
    return chosen.astype(np.int64), (chosen != ordinary)


def _grouped_validation(
    scenarios: np.ndarray,
    actions: np.ndarray,
    ordinary: np.ndarray,
    features: np.ndarray,
    rewards: np.ndarray,
    ordinary_diagonal: np.ndarray,
) -> dict[str, object]:
    unique_scenarios = sorted(set(str(value) for value in scenarios))
    result: dict[str, object] = {
        "scheme": "leave-one-scenario-out",
        "random_action_propensity": PROPENSITY,
        "minimum_gain": MINIMUM_GAIN,
        "scenarios": len(unique_scenarios),
        "folds": [],
    }
    if len(unique_scenarios) < 2:
        result["available"] = False
        result["reason"] = "At least two scenarios are needed for scenario-blocked validation."
        return result

    fold_rows: list[dict[str, object]] = []
    heldout_estimates: list[float] = []
    pooled_dr_terms: list[float] = []
    changed_count = 0
    excluded_diagonal_count = 0
    for scenario in unique_scenarios:
        held_out = scenarios == scenario
        training = ~held_out
        if not np.any(training):
            continue
        weights = _fit_coefficients(features[training], actions[training], rewards[training])
        held_features = features[held_out]
        held_actions = actions[held_out]
        held_ordinary = ordinary[held_out]
        held_rewards = rewards[held_out]
        comparable = ~ordinary_diagonal[held_out]
        excluded_diagonal_count += int(np.sum(~comparable))
        held_features = held_features[comparable]
        held_actions = held_actions[comparable]
        held_ordinary = held_ordinary[comparable]
        held_rewards = held_rewards[comparable]
        if len(held_actions) == 0:
            continue
        predicted_values = _scores(held_features, weights)
        learned, changed = _decisions(predicted_values, held_ordinary)
        row_indexes = np.arange(len(held_actions))
        learned_values = predicted_values[row_indexes, learned]
        ordinary_values = predicted_values[row_indexes, held_ordinary]
        correction_learned = (
            (held_actions == learned) * (held_rewards - learned_values) / PROPENSITY
        )
        correction_ordinary = (
            (held_actions == held_ordinary) * (held_rewards - ordinary_values) / PROPENSITY
        )
        dr_terms = learned_values - ordinary_values + correction_learned - correction_ordinary
        estimate = float(np.mean(dr_terms))
        heldout_estimates.append(estimate)
        pooled_dr_terms.extend(float(value) for value in dr_terms)
        changed_count += int(np.sum(changed))
        fold_rows.append({
            "scenario": scenario,
            "samples": int(np.sum(held_out)),
            "changed_from_ordinary": int(np.sum(changed)),
            "ordinary_mean_reward": float(np.mean(held_rewards[held_actions == held_ordinary]))
            if np.any(held_actions == held_ordinary) else None,
            "doubly_robust_gain_vs_ordinary": estimate,
        })

    scenario_mean = float(np.mean(heldout_estimates)) if heldout_estimates else None
    result.update({
        "available": bool(fold_rows),
        "folds": fold_rows,
        "changed_from_ordinary": changed_count,
        "excluded_ordinary_diagonal_comparisons": excluded_diagonal_count,
        "doubly_robust_gain_pooled": float(np.mean(pooled_dr_terms)) if pooled_dr_terms else None,
        "doubly_robust_gain_mean_scenario": scenario_mean,
        "doubly_robust_gain_std_scenario": float(np.std(heldout_estimates, ddof=1))
        if len(heldout_estimates) > 1 else None,
    })
    return result


def fit(transitions: Iterable[Mapping[str, object]]) -> tuple[dict[str, object], dict[str, object]]:
    """Fit action values from uniform random pulses and return a Rust setting.

    Scenario IDs are used only to form held-out folds and count coverage. They
    never enter the screen-conditioned action-value model.
    """
    normalized = []
    for row_index, row in enumerate(transitions):
        if not isinstance(row, Mapping):
            raise ValueError(f"transition {row_index}: each transition must be a mapping")
        normalized.append(_transition(row, row_index))
    if not normalized:
        raise ValueError("at least one measured movement transition is required")

    scenarios = np.asarray([row[0] for row in normalized], dtype=object)
    round_ids = np.asarray([row[1] for row in normalized], dtype=object)
    actions = np.asarray([row[2] for row in normalized], dtype=np.int64)
    ordinary = np.asarray([row[3] for row in normalized], dtype=np.int64)
    features = np.stack([row[4] for row in normalized])
    rewards = np.asarray([row[5] for row in normalized], dtype=np.float64)
    ordinary_diagonal = np.asarray([row[6] for row in normalized], dtype=bool)
    weights = _fit_coefficients(features, actions, rewards)

    action_counts = Counter(int(action) for action in actions)
    scenario_action_counts: dict[str, dict[str, int]] = {}
    scenario_counts = Counter(str(scenario) for scenario in scenarios)
    by_scenario_action: dict[str, Counter[int]] = defaultdict(Counter)
    for scenario, action in zip(scenarios, actions, strict=True):
        by_scenario_action[str(scenario)][int(action)] += 1
    for scenario in sorted(by_scenario_action):
        scenario_action_counts[scenario] = {
            ACTION_NAMES[action]: by_scenario_action[scenario][action]
            for action in range(ACTION_COUNT)
        }

    validation = _grouped_validation(
        scenarios, actions, ordinary, features, rewards, ordinary_diagonal,
    )
    action_sample_floor = 20
    weak_reasons = []
    if len(normalized) < 200:
        weak_reasons.append("fewer than 200 measured pulses")
    if len(scenario_counts) < 6:
        weak_reasons.append("fewer than six scenarios")
    if any(action_counts[action] < action_sample_floor for action in range(ACTION_COUNT)):
        weak_reasons.append("at least one action has fewer than 20 measured pulses")
    if validation.get("available") and validation.get("changed_from_ordinary", 0) < 25:
        weak_reasons.append("fewer than 25 held-out decisions differ from the ordinary action")

    setting = {
        "mode": "learned",
        "seconds": INTERVAL_SECONDS,
        "weights": [[round(float(value), 6) for value in row] for row in weights],
        "minimum_gain": MINIMUM_GAIN,
    }
    details: dict[str, object] = {
        "algorithm": "shared linear action values with ridge-shrunk action residuals",
        "action_names": list(ACTION_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "transitions": len(normalized),
        "rounds": len(set(str(value) for value in round_ids)),
        "ordinary_diagonal_training_transitions": int(np.sum(ordinary_diagonal)),
        "scenarios": len(scenario_counts),
        "action_counts": {ACTION_NAMES[action]: action_counts[action] for action in range(ACTION_COUNT)},
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "scenario_action_counts": scenario_action_counts,
        "ridge_strength": RIDGE_STRENGTH,
        "policy_selection": {
            "method": "choose highest estimated action value only when it exceeds the current ordinary action by minimum_gain",
            "minimum_gain": MINIMUM_GAIN,
            "ordinary_action_fallback": True,
        },
        "grouped_validation": validation,
        "estimate_strength": "weak" if weak_reasons else "screened",
        "weak_estimate_reasons": weak_reasons,
        "limitations": [
            "Outcome estimates may remain noisy with few pulses per action and scenario.",
            "The linear value function does not represent all interactions or player intent.",
            "Randomized short-horizon action value is local to the sampled controller and starts.",
        ],
    }
    return setting, details


__all__ = ["ACTION_NAMES", "FEATURE_NAMES", "fit"]
