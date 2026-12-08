# Step 35 | Phase 5: Standalone concrete batch prediction job

from pathlib import Path

import pandas as pd

from concrete_serving import predict_concrete

BASE_DIR = Path(__file__).resolve().parent


def run_batch():
    input_path = BASE_DIR / "sample_input.csv"
    output_path = BASE_DIR / "batch_predictions.csv"

    # Read raw concrete ingredient data.
    input_data = pd.read_csv(input_path)

    # Use the same validated serving function as production.
    predictions = predict_concrete(input_data)

    # Combine each input row with its prediction and range.
    output_data = input_data.copy()

    output_data["Predicted_Strength_MPa"] = [
        result["predicted_strength_mpa"]
        for result in predictions
    ]

    output_data["Range_Lower_MPa"] = [
        result["range_lower_mpa"]
        for result in predictions
    ]

    output_data["Range_Upper_MPa"] = [
        result["range_upper_mpa"]
        for result in predictions
    ]

    output_data.to_csv(output_path, index=False)

    print("PHASE 5 - BATCH PREDICTION JOB")
    print("Input rows:", len(input_data))
    print("Output rows:", len(output_data))
    print("Output file:", output_path)
    print("\nPREDICTION RESULTS")
    print(
        output_data[
            [
                "Predicted_Strength_MPa",
                "Range_Lower_MPa",
                "Range_Upper_MPa"
            ]
        ].round(2).to_string(index=False)
    )

    return output_path


if __name__ == "__main__":
    run_batch()
