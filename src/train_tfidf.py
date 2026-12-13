"""
Model 1: TF-IDF (word 1-2 grams) + Logistic Regression.

- Fits the vectorizer on train only.
- Picks C by validation F1.
- Saves the model to models/tfidf_lr.joblib
- Saves predictions for valid / test / ood to results/predictions/tfidf_lr_<split>.csv
  (columns: row_id, prob_ai, pred_ai) -- row_id is the row index in data/processed/<split>.csv
- Saves top features to results/tfidf_top_features.csv
"""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
PRED_DIR = ROOT / "results" / "predictions"
RESULTS_DIR = ROOT / "results"

MODEL_NAME = "tfidf_lr"
C_VALUES = [8, 16, 32, 64, 128]
TOP_K_FEATURES = 25


def load(split):
    return pd.read_csv(DATA_DIR / f"{split}.csv")


def save_predictions(split, probs):
    out = pd.DataFrame({
        "row_id": np.arange(len(probs)),
        "prob_ai": probs,
        "pred_ai": (probs >= 0.5).astype(int),
    })
    out.to_csv(PRED_DIR / f"{MODEL_NAME}_{split}.csv", index=False)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    train, valid, test, ood = load("train"), load("valid"), load("test"), load("ood")

    print("Fitting TF-IDF on train ...")
    t0 = time.time()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
        sublinear_tf=True,
        lowercase=True,
    )
    X_train = vectorizer.fit_transform(train["text"])
    X_valid = vectorizer.transform(valid["text"])
    print(f"  vocabulary size: {len(vectorizer.vocabulary_):,}  ({time.time() - t0:.1f}s)")

    y_train, y_valid = train["is_ai"].values, valid["is_ai"].values

    print("\nTuning C on validation set ...")
    best_c, best_f1, best_clf = None, -1, None
    for c in C_VALUES:
        t0 = time.time()
        clf = LogisticRegression(C=c, max_iter=2000, solver="liblinear")
        clf.fit(X_train, y_train)
        preds = clf.predict(X_valid)
        acc = accuracy_score(y_valid, preds)
        f1 = f1_score(y_valid, preds)
        print(f"  C={c:<4} valid acc={acc:.4f}  f1={f1:.4f}  ({time.time() - t0:.1f}s)")
        if f1 > best_f1:
            best_c, best_f1, best_clf = c, f1, clf
    print(f"Best C = {best_c} (valid F1 = {best_f1:.4f})")

    joblib.dump({"vectorizer": vectorizer, "clf": best_clf}, MODEL_DIR / f"{MODEL_NAME}.joblib")

    print("\nPredicting and saving ...")
    for split, df in [("valid", valid), ("test", test), ("ood", ood)]:
        probs = best_clf.predict_proba(vectorizer.transform(df["text"]))[:, 1]
        save_predictions(split, probs)
        acc = accuracy_score(df["is_ai"], (probs >= 0.5).astype(int))
        print(f"  {split:<6} accuracy = {acc:.4f}")

    # Quick look at OOD subsets: share of texts predicted as AI
    ood_probs = best_clf.predict_proba(vectorizer.transform(ood["text"]))[:, 1]
    ood = ood.assign(pred_ai=(ood_probs >= 0.5).astype(int))
    print("\nOOD: share predicted as AI, by subset")
    print(ood.groupby("subset")["pred_ai"].mean().round(4).to_string())

    # Top features
    names = np.array(vectorizer.get_feature_names_out())
    coefs = best_clf.coef_[0]
    top_ai = np.argsort(coefs)[-TOP_K_FEATURES:][::-1]
    top_human = np.argsort(coefs)[:TOP_K_FEATURES]
    features = pd.DataFrame({
        "top_ai_feature": names[top_ai],
        "ai_weight": coefs[top_ai].round(3),
        "top_human_feature": names[top_human],
        "human_weight": coefs[top_human].round(3),
    })
    features.to_csv(RESULTS_DIR / "tfidf_top_features.csv", index=False)
    print(f"\nTop {TOP_K_FEATURES} features:")
    print(features.to_string(index=False))


if __name__ == "__main__":
    main()