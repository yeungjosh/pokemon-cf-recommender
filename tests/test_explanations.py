"""Unit tests for src.app.explanations.generate_cf_explanation."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app.explanations import generate_cf_explanation  # noqa: E402


def make_model(sim):
    """Minimal stand-in for CollaborativeFilteringModel (3 known Pokemon)."""
    return SimpleNamespace(
        pokemon_to_idx={"A": 0, "B": 1, "C": 2},
        similarity_matrix=sim,
    )


FLAT = [[0.0] * 3 for _ in range(3)]


def test_pairs_above_threshold_are_listed_with_percentage():
    sim = [[0, 0.8, 0], [0.8, 0, 0], [0, 0, 0]]
    text = generate_cf_explanation(["A"], ["B"], 0.5, 0.5, make_model(sim))
    assert "**B** appears with **A** in 80% of teams" in text


def test_pairs_sorted_and_capped_at_three():
    sim = [[0, 0.4, 0.9], [0.4, 0, 0.6], [0.9, 0.6, 0]]
    text = generate_cf_explanation(["A", "B"], ["B", "C"], 0.5, 0.5, make_model(sim))
    lines = [l for l in text.splitlines() if "appears with" in l]
    assert len(lines) == 3
    assert "90%" in lines[0]


def test_fallback_when_no_similar_pairs_or_unknown_pokemon():
    text = generate_cf_explanation(["A", "Unknown"], ["Mystery"], 0.5, 0.5, make_model(FLAT))
    assert "complements your team based on overall team patterns" in text
    assert "appears with" not in text


def test_cohesion_tiers():
    m = make_model(FLAT)
    assert "highly cohesive" in generate_cf_explanation(["A"], ["B"], 0, 0.6, m)
    assert "well-balanced" in generate_cf_explanation(["A"], ["B"], 0, 0.4, m)
    assert "diverse coverage" in generate_cf_explanation(["A"], ["B"], 0, 0.1, m)


def test_recommendation_strength_tiers_use_weighted_score():
    m = make_model(FLAT)
    # composite = 0.7*cf + 0.3*cohesion
    assert "Highly Recommended" in generate_cf_explanation(["A"], ["B"], 1.0, 0.5, m)  # 0.85
    assert "**Recommended**" in generate_cf_explanation(["A"], ["B"], 0.7, 0.5, m)  # 0.64
    assert "**Viable**" in generate_cf_explanation(["A"], ["B"], 0.2, 0.2, m)  # 0.20


def test_boundaries_are_exclusive():
    m = make_model(FLAT)
    # cohesion exactly 0.5 is not "high"; similarity exactly 0.3 is not mentioned
    assert "well-balanced" in generate_cf_explanation(["A"], ["B"], 0, 0.5, m)
    sim = [[0, 0.3, 0], [0.3, 0, 0], [0, 0, 0]]
    assert "appears with" not in generate_cf_explanation(["A"], ["B"], 0, 0, make_model(sim))
