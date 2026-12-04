"""Checks for the plain-English explanation (src/narrative.py)."""
import pandas as pd
import pytest

from src.narrative import build_narrative, describe_feature, sensor_phrase


def make_local(rows, prediction, p_damaged, base=0.45):
    """Build a minimal explain_one()-style result from (feature, value, shap) rows."""
    table = pd.DataFrame(rows, columns=["feature", "value", "shap"])
    table = table.reindex(table["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return {
        "prediction": prediction,
        "condition": "Damaged" if prediction else "Healthy",
        "confidence": p_damaged if prediction else 1 - p_damaged,
        "probability_damaged": p_damaged,
        "base_value": base,
        "table": table,
    }


# Test 111 as printed in the project's PDF walkthrough, plus one opposing feature.
TEST_111 = [
    ("floor3_skewness", -0.27, 0.099),
    ("floor2_skewness", 0.1493, 0.099),
    ("floor3_crest_factor", 5.161, 0.050),
    ("floor3_energy_75_160Hz", 0.004843, 0.043),
    ("floor3_peak", 2.211, 0.041),
    ("floor1_energy_25_50Hz", 0.02, -0.020),
    ("base_rms", 0.5, -0.001),
]


def test_damaged_explanation_for_test_111():
    n = build_narrative(make_local(TEST_111, 1, 0.97), truth={"state": 12, "condition": "Damaged"})
    assert n["question"] == "Why do you say the structure is damaged?"
    assert n["verdict"] == "Damaged" and n["probability_text"] == "97%"
    assert n["actual"] == {"state": 12, "condition": "Damaged", "agrees": True}
    assert [d["feature"] for d in n["drivers"]][:2] == ["floor3_skewness", "floor2_skewness"]
    assert len(n["drivers"]) == 5 and all(d["shap"] > 0 for d in n["drivers"])
    text = " ".join(n["summary"])
    assert "floors 2 and 3" in text and "damage prediction" in text
    assert "lopsided" in text and "sharp spikes" in text
    assert "+0.332" in text                     # 0.099 + 0.099 + 0.050 + 0.043 + 0.041
    assert "between floors 2 and 3" in text     # LANL bumper context
    assert "floor1_energy_25_50Hz" in n["counter"] and "base_rms" not in n["counter"]  # |shap| < 0.005 skipped


def test_disagreement_with_truth_is_flagged():
    n = build_narrative(make_local(TEST_111, 1, 0.97), truth={"state": 3, "condition": "Healthy"})
    assert n["actual"]["agrees"] is False


def test_healthy_explanation_uses_negative_contributions():
    rows = [("floor3_kurtosis", 3.0, -0.08), ("floor2_skewness", 0.0, -0.05), ("floor1_rms", 0.5, 0.02)]
    n = build_narrative(make_local(rows, 0, 0.05), lanl_context=True)
    assert n["verdict"] == "Healthy" and n["probability_text"] == "5%"
    assert n["drivers_title"].endswith("towards Healthy")
    assert all(d["shap"] < 0 for d in n["drivers"])
    text = " ".join(n["summary"])
    assert "healthy prediction" in text and "bumper" not in text
    # clues are described as measurements with normal-looking values, never as lopsidedness "looking healthy"
    assert "measurements of" in text and "look like those of the healthy recordings" in text
    assert "bigger swings" not in text and "sharp spikes" not in text
    assert "floor1_rms" in n["counter"]


def test_uncertain_prediction_says_so_and_no_truth_means_no_actual():
    n = build_narrative(make_local(TEST_111, 1, 0.52))
    assert "low" in n["certainty"] and "manually" in n["certainty"]
    assert n["actual"] is None


def test_lanl_context_can_be_switched_off():
    n = build_narrative(make_local(TEST_111, 1, 0.97), lanl_context=False)
    assert "bumper" not in " ".join(n["summary"])


@pytest.mark.parametrize("name,sensor,category", [
    ("floor3_skewness", "floor3", "shape"),
    ("base_energy_75_160Hz", "base", "frequency"),
    ("floor2_crest_factor", "floor2", "spikes"),
    ("floor1_rms", "floor1", "strength"),
])
def test_describe_feature(name, sensor, category):
    s, words, c = describe_feature(name)
    assert (s, c) == (sensor, category) and words


def test_sensor_phrase():
    assert sensor_phrase(["floor3", "floor2"]) == "floors 2 and 3"
    assert sensor_phrase(["floor1"]) == "floor 1"
    assert sensor_phrase(["floor1", "base"]) == "floor 1 and the base"
    assert sensor_phrase(["floor1", "floor2", "floor3"]) == "floors 1, 2 and 3"