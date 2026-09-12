"""
split_audit.py — reproduce exp8's unpaired partition and measure what is in each half.

Read-only. Reads model/data/manifest.csv and model/data/splits.json, prints a table,
writes nothing.

It replicates data/dataset.py:334-361 exactly: sort subject ids, shuffle with a
dedicated RandomState seeded by data.unpaired_split_seed, take the first half as
domain A (the MRI side) and the rest as domain B (the CT side).

    python review_test_Folder/evidence/split_audit.py
    python review_test_Folder/evidence/split_audit.py --seed 7    # try another split
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
REGIONS = ["abdomen", "brain", "musculoskeletal", "spine"]

# Preprocessing/pipeline_config.py:208-229 — frozen into the manifest per row.
HU_SPAN = {"brain": 80.0, "abdomen": 400.0, "musculoskeletal": 500.0, "spine": 500.0}


def partition(subjects, seed):
    """data/dataset.py:347-350, verbatim in behaviour."""
    order = list(sorted(subjects))
    np.random.RandomState(int(seed)).shuffle(order)
    half = len(order) // 2
    return set(order[:half]), set(order[half:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1337,
                    help="data.unpaired_split_seed (base.yaml default: 1337)")
    args = ap.parse_args()

    manifest = pd.read_csv(REPO / "model" / "data" / "manifest.csv")
    train_subjects = json.loads(
        (REPO / "model" / "data" / "splits.json").read_text())["splits"]["train"]
    train = manifest[manifest["subject_id"].isin(train_subjects)]

    a_ids, b_ids = partition(train["subject_id"].unique(), args.seed)
    a = train[train["subject_id"].isin(a_ids)]
    b = train[train["subject_id"].isin(b_ids)]

    print(f"seed={args.seed}  train subjects={len(train_subjects)}  "
          f"train slices={len(train)}")
    print(f"domain A (MRI): {len(a_ids)} subjects, {len(a)} slices")
    print(f"domain B (CT):  {len(b_ids)} subjects, {len(b)} slices")
    print(f"epoch length = max(A, B) = {max(len(a), len(b))} items "
          f"(dataset.py:377-381; the smaller half is drawn with replacement)\n")

    ca = a["body_region"].value_counts()
    cb = b["body_region"].value_counts()
    print(f"{'region':<18}{'MRI in':>16}{'CT target':>16}{'skew':>9}{'1 unit':>9}")
    print("-" * 68)
    for r in REGIONS:
        na, nb = int(ca.get(r, 0)), int(cb.get(r, 0))
        pa = 100 * na / max(len(a), 1)
        pb = 100 * nb / max(len(b), 1)
        skew = (pb / pa) if pa else float("inf")
        print(f"{r:<18}{na:>7} ({pa:4.1f}%){nb:>7} ({pb:4.1f}%)"
              f"{skew:>8.2f}x{HU_SPAN[r]:>7.0f} HU")
    print("-" * 68)
    print(f"{'total':<18}{len(a):>7}{'':>8}{len(b):>7}\n")

    print("skew = share of the CT pool / share of the MRI pool. A region with skew > 1")
    print("is over-represented in what D_B enforces relative to what G is fed, so the")
    print("cheapest way to reduce adversarial loss on ANY input is to look more like it.")
    print("'1 unit' is what one normalised intensity unit is worth in HU for that")
    print("region - the generator is never told which of these it should be targeting.")

    thin = [r for r in REGIONS if int(cb.get(r, 0)) < 30]
    if thin:
        print()
        for r in thin:
            print(f"WARNING: the CT pool holds {int(cb.get(r, 0))} {r} slices. D_B has "
                  f"effectively\n         never seen a {r} CT, so {r} is untrained "
                  f"in every sense.")


if __name__ == "__main__":
    main()
