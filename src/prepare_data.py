"""
Build processed datasets from the raw MAGE CSVs.

Outputs (in data/processed/):
- train.csv : balanced sample, 20k human + 20k AI
- valid.csv : balanced sample, 2.5k human + 2.5k AI
- test.csv  : full in-distribution test set
- ood.csv   : unseen domains + unseen model (GPT-4), incl. paraphrased versions

Added columns:
- is_ai     : 1 = AI-generated, 0 = human-written (MAGE's 'label' is the opposite)
- domain    : source dataset, e.g. cmv, eli5, sci_gen, cnn
- method    : how AI text was produced (continuation / specified / topical),
              'paraphrase' for paraphrased OOD rows, 'none' for human text
- generator : model that produced the text, 'human' for human text
- subset    : OOD only -> human / gpt4 / gpt4_para / human_para
- n_words   : text length in words
"""

from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = RAW_DIR / "processed"

SEED = 42
TRAIN_PER_CLASS = 20_000
VALID_PER_CLASS = 2_500

# Order matters: check the longer '_para' suffixes before the plain ones.
OOD_SUFFIXES = [
    ("_human_para", "human_para"),
    ("_gpt4_para", "gpt4_para"),
    ("_human", "human"),
    ("_gpt4", "gpt4"),
]


def parse_src(src):
    """Split a MAGE 'src' string into (domain, method, generator)."""
    if "_machine_" in src:
        domain, rest = src.split("_machine_", 1)
        method, generator = rest.split("_", 1)
        return domain, method, generator

    for suffix, kind in OOD_SUFFIXES:
        if src.endswith(suffix):
            domain = src[: -len(suffix)]
            if kind == "human":
                return domain, "none", "human"
            if kind == "gpt4":
                return domain, "prompted", "gpt4"
            if kind == "gpt4_para":
                return domain, "paraphrase", "gpt4"
            if kind == "human_para":
                return domain, "paraphrase", "gpt-3.5-turbo"

    return src, "unknown", "unknown"


def add_columns(df):
    df = df.copy()
    df["text"] = df["text"].astype(str)
    df["is_ai"] = 1 - df["label"]
    parsed = df["src"].apply(parse_src)
    df["domain"] = parsed.str[0]
    df["method"] = parsed.str[1]
    df["generator"] = parsed.str[2]
    df["n_words"] = df["text"].str.split().str.len()
    return df


def clean(df):
    before = len(df)
    df = df[df["text"].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset="text")
    print(f"  cleaned: {before:,} -> {len(df):,} rows")
    return df


def balanced_sample(df, per_class):
    parts = []
    for value in [0, 1]:
        group = df[df["is_ai"] == value]
        n = min(per_class, len(group))
        parts.append(group.sample(n=n, random_state=SEED))
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def summary(name, df):
    human = (df["is_ai"] == 0).sum()
    ai = (df["is_ai"] == 1).sum()
    print(f"  {name:<6} rows={len(df):>6,}  human={human:>6,}  ai={ai:>6,}  "
          f"domains={df['domain'].nunique():>2}  generators={df['generator'].nunique():>2}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["text", "label", "src"]

    print("Loading test / valid ...")
    test = clean(add_columns(pd.read_csv(RAW_DIR / "test.csv", usecols=cols)))
    valid = clean(add_columns(pd.read_csv(RAW_DIR / "valid.csv", usecols=cols)))

    print("Loading train (this takes a moment) ...")
    train = clean(add_columns(pd.read_csv(RAW_DIR / "train.csv", usecols=cols)))

    # Leakage guard: no text in train may also appear in valid or test.
    held_out = set(test["text"]) | set(valid["text"])
    before = len(train)
    train = train[~train["text"].isin(held_out)]
    print(f"  removed {before - len(train):,} train rows that also appear in valid/test")

    # Same guard between valid and test.
    valid = valid[~valid["text"].isin(set(test["text"]))]

    print("Sampling ...")
    train_s = balanced_sample(train, TRAIN_PER_CLASS)
    valid_s = balanced_sample(valid, VALID_PER_CLASS)

    print("Building OOD set ...")
    ood_gpt = pd.read_csv(RAW_DIR / "test_ood_set_gpt.csv", usecols=cols)
    ood_para = pd.read_csv(RAW_DIR / "test_ood_set_gpt_para.csv", usecols=cols)
    ood_para = ood_para[ood_para["src"].str.endswith("_para")]  # human originals already in ood_gpt
    ood = add_columns(pd.concat([ood_gpt, ood_para], ignore_index=True))

    def ood_subset(src):
        for suffix, kind in OOD_SUFFIXES:
            if src.endswith(suffix):
                return kind
        return "unknown"

    ood["subset"] = ood["src"].apply(ood_subset)
    ood = clean(ood)

    out_cols = ["text", "is_ai", "label", "src", "domain", "method", "generator", "n_words"]
    train_s[out_cols].to_csv(OUT_DIR / "train.csv", index=False)
    valid_s[out_cols].to_csv(OUT_DIR / "valid.csv", index=False)
    test[out_cols].to_csv(OUT_DIR / "test.csv", index=False)
    ood[out_cols + ["subset"]].to_csv(OUT_DIR / "ood.csv", index=False)

    print("\nSaved to data/processed/:")
    summary("train", train_s)
    summary("valid", valid_s)
    summary("test", test)
    summary("ood", ood)

    print("\nOOD subsets:")
    print(ood.groupby("subset")["is_ai"].agg(["count", "mean"]).rename(
        columns={"mean": "share_is_ai"}).to_string())

    print("\nTrain generators (top 10):")
    print(train_s["generator"].value_counts().head(10).to_string())

    unknown = (train_s["method"] == "unknown").sum() + (test["method"] == "unknown").sum()
    print(f"\nRows with unparsed src: {unknown}")


if __name__ == "__main__":
    main()