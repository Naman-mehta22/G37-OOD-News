import os
os.environ["HF_HOME"] = r"D:\G37-OOD-News\data\hf_cache"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import pandas as pd
from datasets import load_dataset
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/splits", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

SEEDS = [42, 102, 2026]

def prepare_ag_news():
    print("1/2 Downloading AG News from Hugging Face (fancyzhx/ag_news)...")
    ds = load_dataset("fancyzhx/ag_news")
    label_names = ds["train"].features["label"].names  # ['World', 'Sports', 'Business', 'Sci/Tech']

    train_df = pd.DataFrame(ds["train"])
    test_df = pd.DataFrame(ds["test"])

    # Two category shifts:
    # 1. Hide 'Sci/Tech' (label 3) -> Coarse/Far-OOD shift
    # 2. Hide 'Business' (label 2) -> Closer/Near-OOD shift
    shifts = {
        "ag_news_holdout_scitech": 3,
        "ag_news_holdout_business": 2,
    }

    stats = []
    for shift_name, ood_label in shifts.items():
        id_train_full = train_df[train_df["label"] != ood_label].copy()
        id_test = test_df[test_df["label"] != ood_label].copy()
        ood_test = test_df[test_df["label"] == ood_label].copy()

        id_classes = sorted(id_train_full["label"].unique())
        label_map = {orig: idx for idx, orig in enumerate(id_classes)}
        id_train_full["mapped_label"] = id_train_full["label"].map(label_map)

        tr_idx, val_idx = train_test_split(
            id_train_full.index.tolist(),
            test_size=0.15,
            random_state=42,
            stratify=id_train_full["mapped_label"]
        )

        split_payload = {
            "dataset": "AG News",
            "shift_name": shift_name,
            "held_out_ood_label_id": int(ood_label),
            "held_out_ood_topic": label_names[ood_label],
            "id_label_map": {label_names[k]: v for k, v in label_map.items()},
            "seeds": SEEDS,
            "train_indices": tr_idx,
            "val_indices": val_idx,
            "id_test_indices": id_test.index.tolist(),
            "ood_test_indices": ood_test.index.tolist(),
        }

        with open(f"data/splits/{shift_name}.json", "w") as f:
            json.dump(split_payload, f, indent=2)

        stats.append({
            "Split": shift_name,
            "Held-Out OOD Topic": label_names[ood_label],
            "ID Classes": len(id_classes),
            "ID Train": len(tr_idx),
            "ID Val": len(val_idx),
            "ID Test": len(id_test),
            "OOD Test": len(ood_test),
        })
    return stats

def prepare_20newsgroups():
    print("2/2 Downloading 20 Newsgroups (stripping headers/footers/quotes)...")
    ng_train = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"), data_home="data/raw")
    ng_test = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"), data_home="data/raw")

    train_df = pd.DataFrame({"text": ng_train.data, "label": ng_train.target})
    test_df = pd.DataFrame({"text": ng_test.data, "label": ng_test.target})

    train_df = train_df[train_df["text"].str.strip().str.len() > 20].reset_index(drop=True)
    test_df = test_df[test_df["text"].str.strip().str.len() > 20].reset_index(drop=True)

    train_df.to_parquet("data/raw/20ng_train.parquet")
    test_df.to_parquet("data/raw/20ng_test.parquet")

    shifts = {
        "20ng_near_holdout_mac": 4,     # comp.sys.mac.hardware (Near-OOD)
        "20ng_far_holdout_space": 14,   # sci.space (Far-OOD)
    }

    stats = []
    for shift_name, ood_label in shifts.items():
        id_train_full = train_df[train_df["label"] != ood_label].copy()
        id_test = test_df[test_df["label"] != ood_label].copy()
        ood_test = test_df[test_df["label"] == ood_label].copy()

        id_classes = sorted(id_train_full["label"].unique())
        label_map = {orig: idx for idx, orig in enumerate(id_classes)}
        id_train_full["mapped_label"] = id_train_full["label"].map(label_map)

        tr_idx, val_idx = train_test_split(
            id_train_full.index.tolist(),
            test_size=0.15,
            random_state=42,
            stratify=id_train_full["mapped_label"]
        )

        split_payload = {
            "dataset": "20 Newsgroups",
            "shift_name": shift_name,
            "held_out_ood_label_id": int(ood_label),
            "held_out_ood_topic": ng_train.target_names[ood_label],
            "id_label_map": {ng_train.target_names[k]: v for k, v in label_map.items()},
            "seeds": SEEDS,
            "train_indices": tr_idx,
            "val_indices": val_idx,
            "id_test_indices": id_test.index.tolist(),
            "ood_test_indices": ood_test.index.tolist(),
        }

        with open(f"data/splits/{shift_name}.json", "w") as f:
            json.dump(split_payload, f, indent=2)

        stats.append({
            "Split": shift_name,
            "Held-Out OOD Topic": ng_train.target_names[ood_label],
            "ID Classes": len(id_classes),
            "ID Train": len(tr_idx),
            "ID Val": len(val_idx),
            "ID Test": len(id_test),
            "OOD Test": len(ood_test),
        })
    return stats

if __name__ == "__main__":
    s1 = prepare_ag_news()
    s2 = prepare_20newsgroups()
    table1 = pd.DataFrame(s1 + s2)
    table1.to_csv("outputs/tables/table1_dataset_stats.csv", index=False)
    print("\n=== TABLE 1: DATASET STATISTICS ===")
    print(table1.to_string(index=False))