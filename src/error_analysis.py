"""
Error analysis.

In-distribution test set (per model):
- by text length (words)      -> results/error_by_length.csv
- by AI generator (recall)    -> results/error_by_generator.csv
- by generation method        -> results/error_by_method.csv
- by domain                   -> results/error_by_domain.csv
- most confident mistakes     -> results/error_examples.csv

OOD set (per model):
- by domain and subset        -> results/error_ood_by_domain.csv
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
PRED_DIR = ROOT / "results" / "predictions"
RESULTS_DIR = ROOT / "results"

MODELS = ["tfidf_lr", "distilbert"]
LENGTH_BINS = [0, 25, 50, 100, 200, 400, np.inf]
LENGTH_LABELS = ["1-25", "26-50", "51-100", "101-200", "201-400", "400+"]
OOD_SUBSETS = ["human", "gpt4", "gpt4_para", "human_para"]
N_EXAMPLES = 10


def clean_generator(g):
    g = g.replace("trubo", "turbo")
    if re.fullmatch(r"\d+B", g):
        g = f"llama-{g}"
    return g


def attach_predictions(df, split):
    for model in MODELS:
        preds = pd.read_csv(PRED_DIR / f"{model}_{split}.csv").sort_values("row_id")
        assert len(preds) == len(df), f"{model}_{split}: row count mismatch"
        df[f"prob_{model}"] = preds["prob_ai"].values
        df[f"pred_{model}"] = preds["pred_ai"].values
    return df


def group_metrics(df, pred_col, prob_col):
    """Metrics for a group that may contain one or both classes."""
    y = df["is_ai"].values
    pred = df[pred_col].values
    out = {"n": len(df), "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum())}

    ai = y == 1
    human = y == 0
    out["recall_ai"] = pred[ai].mean() if ai.any() else np.nan
    out["fpr"] = pred[human].mean() if human.any() else np.nan

    if ai.any() and human.any():
        out["balanced_accuracy"] = balanced_accuracy_score(y, pred)
        out["auroc"] = roc_auc_score(y, df[prob_col].values)
    else:
        out["balanced_accuracy"] = np.nan
        out["auroc"] = np.nan
    return out


def breakdown(df, by):
    rows = []
    for model in MODELS:
        for key, group in df.groupby(by, observed=True):
            m = group_metrics(group, f"pred_{model}", f"prob_{model}")
            rows.append({"model": model, by: key, **m})
    return pd.DataFrame(rows)


def show(title, table, index, metrics, order=None):
    print(f"\n=== {title} ===")
    for metric in metrics:
        pivot = table.pivot(index=index, columns="model", values=metric)[MODELS]
        counts = table[table["model"] == MODELS[0]].set_index(index)["n"]
        pivot.insert(0, "n", counts)
        if order is not None:
            pivot = pivot.reindex(order)
        print(f"--- {metric} ---")
        print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))


def main():
    pd.set_option("display.width", 200)

    # ------------------------------------------------------------------
    # In-distribution test set
    # ------------------------------------------------------------------
    test = pd.read_csv(DATA_DIR / "test.csv")
    test["generator"] = test["generator"].apply(clean_generator)
    test["length_bin"] = pd.cut(
        test["n_words"], bins=LENGTH_BINS, labels=LENGTH_LABELS
    ).astype(str)
    test = attach_predictions(test, "test")

    # 1. Length
    by_length = breakdown(test, "length_bin")
    by_length.to_csv(RESULTS_DIR / "error_by_length.csv", index=False)
    show("By text length (words)", by_length, "length_bin",
         ["balanced_accuracy", "recall_ai", "fpr", "auroc"], order=LENGTH_LABELS)

    # 2. Generator (AI rows only -> recall = detection rate), plus median length
    ai_only = test[test["is_ai"] == 1]
    by_gen = breakdown(ai_only, "generator")[["model", "generator", "n", "recall_ai"]]
    median_words = ai_only.groupby("generator")["n_words"].median()
    by_gen["median_words"] = by_gen["generator"].map(median_words)
    by_gen.to_csv(RESULTS_DIR / "error_by_generator.csv", index=False)

    pivot = by_gen.pivot(index="generator", columns="model", values="recall_ai")[MODELS]
    pivot.insert(0, "median_words", median_words)
    pivot.insert(0, "n", ai_only.groupby("generator").size())
    pivot = pivot.sort_values("distilbert")
    print("\n=== Detection rate (recall) by AI generator, sorted by DistilBERT ===")
    print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))

    human_median = test.loc[test["is_ai"] == 0, "n_words"].median()
    print(f"(median words of human texts in test: {human_median:.0f})")

    # 3. Method (AI rows only)
    by_method = breakdown(ai_only, "method")[["model", "method", "n", "recall_ai"]]
    by_method.to_csv(RESULTS_DIR / "error_by_method.csv", index=False)
    pivot = by_method.pivot(index="method", columns="model", values="recall_ai")[MODELS]
    print("\n=== Detection rate (recall) by generation method ===")
    print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))

    # 4. Domain
    by_domain = breakdown(test, "domain")
    by_domain.to_csv(RESULTS_DIR / "error_by_domain.csv", index=False)
    show("By domain (test)", by_domain, "domain", ["balanced_accuracy", "recall_ai", "fpr"])

    # 5. Most confident mistakes
    examples = []
    for model in MODELS:
        prob = f"prob_{model}"
        fp = test[(test["is_ai"] == 0) & (test[f"pred_{model}"] == 1)].nlargest(N_EXAMPLES, prob)
        fn = test[(test["is_ai"] == 1) & (test[f"pred_{model}"] == 0)].nsmallest(N_EXAMPLES, prob)
        for kind, rows in [("human_flagged_as_ai", fp), ("ai_missed", fn)]:
            for _, r in rows.iterrows():
                examples.append({
                    "model": model,
                    "error_type": kind,
                    "prob_ai": round(r[prob], 4),
                    "src": r["src"],
                    "n_words": r["n_words"],
                    "text_preview": r["text"][:300].replace("\n", " "),
                })
    pd.DataFrame(examples).to_csv(RESULTS_DIR / "error_examples.csv", index=False)

    # ------------------------------------------------------------------
    # OOD set: by domain and subset
    # ------------------------------------------------------------------
    ood = pd.read_csv(DATA_DIR / "ood.csv")
    ood = attach_predictions(ood, "ood")

    rows = []
    for model in MODELS:
        for (domain, subset), group in ood.groupby(["domain", "subset"]):
            rows.append({
                "model": model,
                "domain": domain,
                "subset": subset,
                "n": len(group),
                "share_flagged_ai": group[f"pred_{model}"].mean(),
            })
    ood_table = pd.DataFrame(rows)
    ood_table.to_csv(RESULTS_DIR / "error_ood_by_domain.csv", index=False)

    print("\n=== OOD: share flagged as AI, by domain and subset ===")
    print("(for 'human' this is the false positive rate; for the others it is the detection rate)")
    for model in MODELS:
        pivot = ood_table[ood_table["model"] == model].pivot(
            index="domain", columns="subset", values="share_flagged_ai"
        )[OOD_SUBSETS]
        print(f"--- {model} ---")
        print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\nSaved: error_by_length.csv, error_by_generator.csv, error_by_method.csv, "
          "error_by_domain.csv, error_examples.csv, error_ood_by_domain.csv (in results/)")


if __name__ == "__main__":
    main()