"""
Evaluate all models on the same evaluation sets with the same metrics.

Evaluation sets:
- valid, test               : in-distribution (MAGE)
- ood_gpt4                  : human vs GPT-4 (unseen model + unseen domains)
- ood_gpt4_para             : human vs paraphrased GPT-4
- ood_human_para            : human vs human text paraphrased by an AI (MAGE labels it AI)

Each OOD set uses the same original human texts as negatives.

Metrics (positive class = AI):
accuracy, balanced_accuracy, precision, recall, f1, fpr (human flagged as AI), auroc

Output: results/metrics.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
PRED_DIR = ROOT / "results" / "predictions"
RESULTS_DIR = ROOT / "results"

MODELS = ["tfidf_lr", "distilbert"]

OOD_PAIRS = {
    "ood_gpt4": ["human", "gpt4"],
    "ood_gpt4_para": ["human", "gpt4_para"],
    "ood_human_para": ["human", "human_para"],
}


def compute_metrics(y_true, prob, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) > 0 else np.nan,
        "auroc": roc_auc_score(y_true, prob),
    }


def load_predictions(model, split, expected_rows):
    preds = pd.read_csv(PRED_DIR / f"{model}_{split}.csv")
    if len(preds) != expected_rows:
        raise ValueError(
            f"{model}_{split}.csv has {len(preds)} rows, expected {expected_rows}"
        )
    return preds.sort_values("row_id").reset_index(drop=True)


def main():
    data = {
        "valid": pd.read_csv(DATA_DIR / "valid.csv", usecols=["is_ai"]),
        "test": pd.read_csv(DATA_DIR / "test.csv", usecols=["is_ai"]),
        "ood": pd.read_csv(DATA_DIR / "ood.csv", usecols=["is_ai", "subset"]),
    }

    rows = []
    for model in MODELS:
        # In-distribution
        for split in ["valid", "test"]:
            df = data[split]
            preds = load_predictions(model, split, len(df))
            m = compute_metrics(df["is_ai"].values, preds["prob_ai"].values, preds["pred_ai"].values)
            rows.append({"model": model, "eval_set": split, **m})

        # OOD pairs
        ood = data["ood"]
        ood_preds = load_predictions(model, "ood", len(ood))
        for name, subsets in OOD_PAIRS.items():
            mask = ood["subset"].isin(subsets).values
            m = compute_metrics(
                ood.loc[mask, "is_ai"].values,
                ood_preds.loc[mask, "prob_ai"].values,
                ood_preds.loc[mask, "pred_ai"].values,
            )
            rows.append({"model": model, "eval_set": name, **m})

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS_DIR / "metrics.csv", index=False)

    pd.set_option("display.width", 200)
    print("All metrics (positive class = AI):\n")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n\nSide by side -- key metrics:\n")
    for metric in ["balanced_accuracy", "f1", "fpr", "auroc"]:
        table = metrics.pivot(index="eval_set", columns="model", values=metric)
        table = table.reindex(["valid", "test"] + list(OOD_PAIRS))[MODELS]
        print(f"--- {metric} ---")
        print(table.to_string(float_format=lambda x: f"{x:.3f}"))
        print()

    print(f"Saved: {RESULTS_DIR / 'metrics.csv'}")


if __name__ == "__main__":
    main()