# Step 37 | Phase 5: Concrete strength prediction API

import logging

from flask import Flask, jsonify, request

from concrete_serving import load_bundle, predict_concrete

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)


@app.get("/health")
def health():
    """Check whether the deployed model is available."""
    try:
        model, config = load_bundle()

        return jsonify({
            "status": "healthy",
            "model": config["model_name"],
            "dataset": config["dataset"],
            "intended_use": config["intended_use"]
        }), 200

    except Exception:
        app.logger.exception("Health check failed.")

        return jsonify({
            "status": "unhealthy"
        }), 503


@app.post("/predict")
def predict():
    """Predict strength for one or more concrete mixtures."""

    payload = request.get_json(silent=True)

    if payload is None:
        return jsonify({
            "error": "A valid JSON request body is required."
        }), 400

    # Accept either a raw row or {"rows": [...]}.
    rows = (
        payload.get("rows", payload)
        if isinstance(payload, dict)
        else payload
    )

    try:
        predictions = predict_concrete(rows)

        return jsonify({
            "count": len(predictions),
            "predictions": predictions
        }), 200

    except ValueError as error:
        return jsonify({
            "error": str(error)
        }), 400

    except Exception:
        app.logger.exception("Prediction failed.")

        return jsonify({
            "error": "Prediction service unavailable."
        }), 503


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
