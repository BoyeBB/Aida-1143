# Step 32 | Phase 5: Concrete model serving module

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
LOGGER = logging.getLogger("concrete_serving")


def sha256_file(path):
    """Calculate the SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


@lru_cache(maxsize=1)
def load_bundle():
    """Load and verify the deployment model and configuration."""

    config_path = BASE_DIR / "config.json"

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    model_path = BASE_DIR / config["model_file"]
    helper_path = BASE_DIR / config["helper_file"]

    if sha256_file(model_path) != config["model_sha256"]:
        raise RuntimeError("Model SHA-256 verification failed.")

    if sha256_file(helper_path) != config["helper_sha256"]:
        raise RuntimeError("Helper SHA-256 verification failed.")

    # Only load a model from this trusted deployment package.
    model = joblib.load(model_path)

    LOGGER.info("Concrete model loaded successfully.")

    return model, config


def validate_input(rows, required_columns):
    """Validate raw concrete mixtures before prediction."""

    if isinstance(rows, dict):
        frame = pd.DataFrame([rows])

    elif isinstance(rows, pd.DataFrame):
        frame = rows.copy()

    elif isinstance(rows, list) and all(
        isinstance(row, dict) for row in rows
    ):
        frame = pd.DataFrame(rows)

    else:
        raise ValueError(
            "Input must be a dictionary, list of dictionaries, "
            "or pandas DataFrame."
        )

    if frame.empty:
        raise ValueError("At least one input row is required.")

    missing = [
        column for column in required_columns
        if column not in frame.columns
    ]

    extra = [
        column for column in frame.columns
        if column not in required_columns
    ]

    if missing or extra:
        raise ValueError(
            f"Missing columns: {missing}; "
            f"Unexpected columns: {extra}"
        )

    frame = frame[required_columns].copy()

    try:
        frame = frame.apply(
            pd.to_numeric, errors="raise"
        ).astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "Every input must be numeric."
        ) from exc

    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(
            "Missing, NaN, or infinite values are not allowed."
        )

    ingredients = [
        column for column in required_columns
        if column != "Age"
    ]

    if (frame[ingredients] < 0).any().any():
        raise ValueError(
            "Concrete ingredient quantities cannot be negative."
        )

    if (frame["Water"] <= 0).any():
        raise ValueError(
            "Water must be greater than zero."
        )

    if (frame["Age"] <= 0).any():
        raise ValueError(
            "Concrete age must be greater than zero."
        )

    return frame


def predict_concrete(rows):
    """Predict concrete strength and its validation-based range."""

    model, config = load_bundle()

    try:
        frame = validate_input(
            rows, config["input_columns"]
        )
    except ValueError as exc:
        LOGGER.warning("Rejected input: %s", exc)
        raise

    raw_predictions = np.asarray(
        model.predict(frame), dtype=float
    )

    adjusted = raw_predictions * config["bias_factor"]

    if not np.isfinite(adjusted).all():
        raise RuntimeError("Model returned a non-finite prediction.")

    half_width = config["range_half_width"]

    lower = np.maximum(
        0, adjusted * (1 - half_width)
    )

    upper = adjusted * (1 + half_width)

    results = []

    for estimate, low, high in zip(
        adjusted, lower, upper
    ):
        results.append({
            "predicted_strength_mpa": float(estimate),
            "range_lower_mpa": float(low),
            "range_upper_mpa": float(high),
            "intended_use": config["intended_use"]
        })

    LOGGER.info(
        "Successfully predicted %d concrete mixture(s).",
        len(results)
    )

    return results
