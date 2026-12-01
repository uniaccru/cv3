"""Select the chosen breeds from the Kaggle dataset and build data/train and data/val.

Usage:
    python src/prepare_data.py --labels raw/labels.csv --images raw/train --out data
"""
import argparse
import os
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split

from common import BREEDS


def copy_files(part, images_dir, out_dir, split_name):
    for _, row in part.iterrows():
        dst_dir = os.path.join(out_dir, split_name, row["breed"])
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy(os.path.join(images_dir, f"{row['id']}.jpg"), dst_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True, help="path to labels.csv")
    parser.add_argument("--images", required=True, help="folder with train images")
    parser.add_argument("--out", default="data")
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.labels)
    df = df[df["breed"].isin(BREEDS)]  # keep only rows (images) of the chosen breeds
    print(df["breed"].value_counts())

    # stratify keeps the breed proportions equal in train and val
    train_df, val_df = train_test_split(
        df, test_size=args.val_size, stratify=df["breed"], random_state=args.seed
    )

    # remove old split folders, otherwise old breeds could remain there
    for split in ("train", "val"):
        shutil.rmtree(os.path.join(args.out, split), ignore_errors=True)

    copy_files(train_df, args.images, args.out, "train")
    copy_files(val_df, args.images, args.out, "val")
    print(f"train: {len(train_df)} images, val: {len(val_df)} images")


if __name__ == "__main__":
    main()
