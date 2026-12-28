"""Separate structural module scope from empirical task difficulty."""

from __future__ import annotations

import re

MODULE_DECL_RE = re.compile(r"\bmodule\s+[A-Za-z_]\w*\b")
EASY_PASS_RATE = 0.5
EASY_REWARD_MEAN = 0.75

# Main curriculum difficulty grading: Pass@8 on the student policy.
PASS8_SAMPLES = 8
PASS8_TEMPERATURE = 0.8
PASS8_TOP_P = 0.8
MEDIUM_MIN_PASS_RATE = 0.25
MEDIUM_MAX_PASS_RATE = 0.75

# Local test profile stays Pass@2 (2 pass easy, 1 medium, 0 hard).
LOCAL_TEST_SAMPLES = 2

DIFFICULTY_ROUTES = {
    "easy": "discard",
    "medium": "rl",
    "hard": "sft",
}


def classify_module_scope(rtl: str) -> str:
    """Return single-module or multi-module from module declarations in RTL."""
    return "multi-module" if len(MODULE_DECL_RE.findall(rtl)) > 1 else "single-module"


def classify_sample_difficulty(passes: int, samples: int) -> str:
    """Difficulty from verification pass-rate bands [0.25, 0.75] for medium.

    Pass@8: 0-1/8 hard (<0.25), 2-6/8 medium (0.25-0.75), 7-8/8 easy (>0.75).
    Pass@2 (local test): 0/2 hard, 1/2 medium, 2/2 easy.
    """
    if samples <= 0 or passes <= 0:
        return "hard"
    rate = min(passes, samples) / samples
    if rate < MEDIUM_MIN_PASS_RATE:
        return "hard"
    if rate > MEDIUM_MAX_PASS_RATE:
        return "easy"
    return "medium"


def classify_local_test_difficulty(passes: int, samples: int = LOCAL_TEST_SAMPLES) -> str:
    """Local Pass@2 label: 2 passes easy, 1 medium, 0 hard."""
    return classify_sample_difficulty(passes, samples)


def difficulty_route(difficulty: str) -> str:
    """Map empirical difficulty to its curriculum consumer (discard / rl / sft)."""
    return DIFFICULTY_ROUTES.get(difficulty, "unrated")


def classify_difficulty(
    *,
    pass_rate: float | None = None,
    mean_reward: float | None = None,
) -> str:
    """Derive easy/medium/hard from model performance; unrated without evidence."""
    if pass_rate is not None:
        if pass_rate <= 0.0:
            return "hard"
        if pass_rate >= EASY_PASS_RATE:
            return "easy"
        return "medium"
    if mean_reward is not None:
        if mean_reward <= 0.0:
            return "hard"
        if mean_reward >= EASY_REWARD_MEAN:
            return "easy"
        return "medium"
    return "unrated"
