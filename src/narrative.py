"""Turn one SHAP result into a plain-English answer to "Why do you say that?".

Used by the dashboard (/api/predict) and by demo.py. Nothing here is invented: every sentence is
built from the model's own SHAP values, probability and feature names, plus the engineering
reasoning already written down in features.py (impacts make vibration lopsided and spiky).
"""
from __future__ import annotations

import re

from src import config

NUMBER_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}

# feature type -> (what it measures, in plain words ; cue category)
FEATURE_WORDS = {
    "skewness": ("how lopsided the vibration is (skewness)", "shape"),
    "kurtosis": ("how often extreme spikes occur (kurtosis)", "spikes"),
    "crest_factor": ("how sharp the peaks are compared with normal shaking (crest factor)", "spikes"),
    "peak": ("the largest single vibration peak", "spikes"),
    "peak_to_peak": ("the full swing from the lowest to the highest vibration", "spikes"),
    "rms": ("overall vibration strength (RMS)", "strength"),
    "std": ("overall vibration strength (standard deviation)", "strength"),
    "mean": ("the average vibration level", "strength"),
    "dominant_freq": ("the main vibration frequency", "frequency"),
    "spectral_centroid": ("the average vibration frequency", "frequency"),
    "spectral_energy": ("the total vibration energy", "frequency"),
}
CATEGORY_PHRASES = {
    "shape": "lopsided vibration (bigger swings in one direction)",
    "spikes": "sharp spikes",
    "strength": "a change in overall vibration strength",
    "frequency": "a shift in how the vibration energy is spread across frequencies",
}
CATEGORY_MEASURES = {  # neutral wording for Healthy verdicts: what was measured, not what was found
    "shape": "how lopsided the vibration is",
    "spikes": "how sharp the vibration peaks are",
    "strength": "overall vibration strength",
    "frequency": "how the vibration energy is spread across frequencies",
}
SENSOR_LABELS = {"base": "base", "floor1": "floor 1", "floor2": "floor 2", "floor3": "floor 3"}
MIN_COUNTER_SHAP = 0.005  # ignore opposing features smaller than this (probability units)


def describe_feature(name: str) -> tuple[str, str, str]:
    """Split e.g. 'floor3_skewness' into (sensor key, plain description, cue category)."""
    sensor, rest = name.split("_", 1)
    band = re.fullmatch(r"energy_(\d+)_(\d+)Hz", rest)
    if band:
        return sensor, f"vibration energy between {band.group(1)} and {band.group(2)} Hz", "frequency"
    words, category = FEATURE_WORDS.get(rest, (rest.replace("_", " "), "other"))
    return sensor, words, category


def sensor_phrase(sensors: list[str]) -> str:
    """['floor3', 'floor2'] -> 'floors 2 and 3'; ['base', 'floor1'] -> 'floor 1 and the base'."""
    floors = sorted(s[-1] for s in sensors if s.startswith("floor"))
    parts = []
    if len(floors) == 1:
        parts.append(f"floor {floors[0]}")
    elif floors:
        parts.append("floors " + ", ".join(floors[:-1]) + " and " + floors[-1])
    if "base" in sensors:
        parts.append("the base")
    return " and ".join(parts)


def join_phrases(items: list[str]) -> str:
    """['a', 'b', 'c'] -> 'a, b and c'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _certainty(confidence: float) -> str:
    if confidence >= 0.90:
        label = "very high"
    elif confidence >= 0.75:
        label = "high"
    elif confidence >= 0.60:
        label = "moderate"
    else:
        label = "low, because the model is close to undecided, so inspect the structure manually"
    return f"Model certainty: {label} ({confidence:.0%})."


def build_narrative(local: dict, truth: dict | None = None, lanl_context: bool = True, top_n: int = 5) -> dict:
    """Plain-English explanation for one prediction.

    local        : result of explain.explain_one()
    truth        : {"state": int, "condition": "Damaged"/"Healthy"} when the true answer is known, else None
    lanl_context : mention where the LANL bumper sits (skip for synthetic smoke-test data)
    """
    verdict = local["condition"]
    damaged = local["prediction"] == 1
    p_damaged = float(local["probability_damaged"])
    table = local["table"]  # sorted by |SHAP|, columns feature / value / shap

    aligned = table[table["shap"] > 0] if damaged else table[table["shap"] < 0]
    opposed = table[table["shap"] < 0] if damaged else table[table["shap"] > 0]
    top = aligned.head(top_n)

    drivers, sensor_weight, categories = [], {}, []
    for r in top.itertuples():
        sensor, words, category = describe_feature(r.feature)
        drivers.append({
            "feature": r.feature,
            "sensor": SENSOR_LABELS.get(sensor, sensor),
            "meaning": f"{SENSOR_LABELS.get(sensor, sensor)}: {words}",
            "value": float(r.value),
            "shap": float(r.shap),
        })
        sensor_weight[sensor] = sensor_weight.get(sensor, 0.0) + abs(float(r.shap))
        if category not in categories and category in CATEGORY_PHRASES:
            categories.append(category)

    sensors = sorted(sensor_weight, key=sensor_weight.get, reverse=True)
    total = float(top["shap"].sum())
    towards = "damage" if damaged else "healthy"
    n = len(drivers)

    summary = []
    if drivers:
        summary.append(
            f"The AI found that vibration characteristics from {sensor_phrase(sensors)} were contributing "
            f"most strongly towards its {towards} prediction."
        )
        cue_text = join_phrases([CATEGORY_PHRASES[c] for c in categories])
        if not damaged and categories:
            measured = join_phrases([CATEGORY_MEASURES[c] for c in categories])
            summary.append(
                f"The strongest clues come from measurements of {measured}. Their values look like those of "
                "the healthy recordings the model learned from."
            )
        elif cue_text:
            if damaged and ("shape" in categories or "spikes" in categories):
                summary.append(
                    f"The strongest clues point to {cue_text}. Knocks or impacts, such as a loose part "
                    "hitting something, typically make a structure's vibration lopsided and spiky."
                )
            elif damaged:
                summary.append(
                    f"The strongest clues point to {cue_text}. Damage can change how a structure's "
                    "vibration energy is distributed."
                )
        summary.append(
            f"Together these {NUMBER_WORDS.get(n, n).lower()} features changed the damage probability by "
            f"{total:+.3f}. With all {len(table)} features the model moves from its starting average of "
            f"{local['base_value']:.2f} to {p_damaged:.2f}."
        )
        if damaged and lanl_context and sensors and sensors[0] in ("floor2", "floor3"):
            summary.append(
                "In the LANL test frame the damage (a bumper) sits between floors 2 and 3, so evidence "
                "from these floors matches where the real damage was placed."
            )

    counter = None
    opposing = opposed[opposed["shap"].abs() >= MIN_COUNTER_SHAP].head(2)
    if len(opposing):
        items = ", ".join(f"{r.feature} ({r.shap:+.3f})" for r in opposing.itertuples())
        counter = (f"Evidence pointing the other way (towards "
                   f"{'Healthy' if damaged else 'Damaged'}): {items}.")

    actual = None
    if truth:
        actual = {
            "state": truth["state"],
            "condition": truth["condition"],
            "agrees": truth["condition"] == verdict,
        }

    return {
        "question": f"Why do you say the structure is {verdict.lower()}?",
        "verdict": verdict,
        "probability_damaged": p_damaged,
        "probability_text": f"{p_damaged:.0%}",
        "actual": actual,
        "drivers_title": f"{NUMBER_WORDS.get(n, n)} largest contributions towards {verdict}",
        "drivers": drivers,
        "summary": summary,
        "counter": counter,
        "certainty": _certainty(float(local["confidence"])),
        "caveat": ("SHAP shows what drove the model's decision, not proof of the physical cause. "
                   + config.DISCLAIMER),
    }