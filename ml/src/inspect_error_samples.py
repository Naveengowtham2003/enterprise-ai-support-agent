
from pathlib import Path

import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[1]
ERROR_DIR = ML_ROOT / "data" / "processed" / "model_errors"

SAMPLES_DIR = ERROR_DIR / "samples"


def inspect_errors(filename: str, sample_size: int = 3) -> None:
    path = ERROR_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Error file not found: {path}")

    df = pd.read_csv(path)

    # Select representative examples from each actual/predicted pair.
    samples = (
        df.sort_values("confidence", ascending=False)
        .groupby(["actual", "predicted"], group_keys=False)
        .head(sample_size)
        .reset_index(drop=True)
    )

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = SAMPLES_DIR / f"sample_{filename}"
    samples.to_csv(output_path, index=False)

    print(f"\n========== {filename.upper()} ==========")
    print(f"Total errors: {len(df)}")
    print(f"Representative samples: {len(samples)}")
    print(f"Saved to: {output_path}")

    for _, row in samples.iterrows():
        print("\n" + "=" * 75)
        print(f"Actual: {row['actual']}")
        print(f"Predicted: {row['predicted']}")
        print(f"Confidence: {row['confidence']:.4f}")
        print(f"Source row: {row['source_row_id']}")
        print(f"Text:\n{row['text']}")


def main() -> None:
    inspect_errors("queue_errors.csv")
    inspect_errors("priority_errors.csv")


if __name__ == "__main__":
    main()
