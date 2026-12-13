"""
Quick exploration of the MAGE CSV files.

For each file prints:
- number of rows and the column names
- label counts
- the most common 'src' values (source/domain + generator), if that column exists
- text length (in words) percentiles per label
- one short example per label, so we can confirm which label = human
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FILES = [
    "test_ood_set_gpt.csv",
    "test_ood_set_gpt_para.csv",
    "test.csv",
    "valid.csv",
    "train.csv",
]


def explore(filename):
    path = DATA_DIR / filename
    print("=" * 80)
    print(f"FILE: {filename}")
    print("=" * 80)

    df = pd.read_csv(path)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    if "label" in df.columns:
        print("\nLabel counts:")
        print(df["label"].value_counts().to_string())

    if "src" in df.columns:
        print(f"\nUnique 'src' values: {df['src'].nunique()}")
        print("Top 15 'src' values:")
        print(df["src"].value_counts().head(15).to_string())

    if "text" in df.columns:
        df["n_words"] = df["text"].astype(str).str.split().str.len()
        print("\nText length (words) by label:")
        print(
            df.groupby("label")["n_words"]
            .describe(percentiles=[0.1, 0.5, 0.9])
            .round(1)
            .to_string()
        )

        print("\nOne example per label (first 200 characters):")
        for label_value, group in df.groupby("label"):
            row = group.iloc[0]
            src = row["src"] if "src" in df.columns else "n/a"
            snippet = str(row["text"])[:200].replace("\n", " ")
            print(f"\n  label={label_value} | src={src}")
            print(f"  {snippet}...")

    print()


def main():
    for filename in FILES:
        explore(filename)


if __name__ == "__main__":
    main()