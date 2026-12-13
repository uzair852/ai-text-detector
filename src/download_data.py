"""
Download the MAGE dataset (yaful/MAGE) from Hugging Face into the data/ folder.

Files:
- train.csv                  : main training set (~400 MB, we will subsample later)
- valid.csv                  : validation set
- test.csv                   : in-distribution test set
- test_ood_set_gpt.csv       : unseen domains + unseen model (GPT-4)
- test_ood_set_gpt_para.csv  : same as above, but paraphrased (attack set)
"""

from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "yaful/MAGE"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FILES = [
    "test_ood_set_gpt.csv",
    "test_ood_set_gpt_para.csv",
    "test.csv",
    "valid.csv",
    "train.csv",
]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        target = DATA_DIR / filename
        if target.exists():
            print(f"[skip] {filename} already exists")
            continue

        print(f"[downloading] {filename} ...")
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="dataset",
            local_dir=DATA_DIR,
        )

    print("\nDownloaded files:")
    for filename in FILES:
        path = DATA_DIR / filename
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {filename:<28} {size_mb:8.1f} MB")


if __name__ == "__main__":
    main()