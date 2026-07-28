#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Check the number of text-3D pairs in T3DR-HIT / Elephant-style link files.

Default paths follow the current H2ARN_UNCHA_Phyclip training/testing setup:
  train link: ./save/Elephant_link_train.json
  test  link: ./save/Elephant_link_test.json

Run:
  cd /home/ubuntu/WorkSpace_cyy/H2ARN_UNCHA_Phyclip
  python check_t3drhit_v2_count.py --expected 8935

Optional feature-shape check:
  python check_t3drhit_v2_count.py --expected 8935 --check_features
"""

import argparse
import json
import os
from typing import Any, Dict, List, Tuple


def load_json(path: str) -> List[Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Link file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_link_item(item: Any) -> Tuple[str, int, str, int]:
    """
    Supports both formats:

    1) Current linked-feature format:
       [[text_feature_path, text_index], [pc_feature_path, pc_index]]

    2) Simplified format:
       [text_index, pc_index]
    """
    if (
        isinstance(item, (list, tuple))
        and len(item) == 2
        and isinstance(item[0], (list, tuple))
        and isinstance(item[1], (list, tuple))
    ):
        txt_path, txt_idx = item[0][0], int(item[0][1])
        pc_path, pc_idx = item[1][0], int(item[1][1])
        return str(txt_path), txt_idx, str(pc_path), pc_idx

    if isinstance(item, (list, tuple)) and len(item) == 2:
        txt_idx, pc_idx = int(item[0]), int(item[1])
        return "", txt_idx, "", pc_idx

    raise ValueError(f"Unsupported link item format: {item}")


def summarize_links(name: str, links: List[Any]) -> Dict[str, Any]:
    parsed = [parse_link_item(x) for x in links]

    text_items = [(txt_path, txt_idx) for txt_path, txt_idx, _, _ in parsed]
    pc_items = [(pc_path, pc_idx) for _, _, pc_path, pc_idx in parsed]
    pair_items = parsed

    txt_indices = [x[1] for x in text_items]
    pc_indices = [x[1] for x in pc_items]

    stat = {
        "name": name,
        "num_pairs": len(parsed),
        "num_unique_pairs": len(set(pair_items)),
        "num_unique_texts": len(set(text_items)),
        "num_unique_3d": len(set(pc_items)),
        "duplicate_pairs": len(parsed) - len(set(pair_items)),
        "min_text_idx": min(txt_indices) if txt_indices else None,
        "max_text_idx": max(txt_indices) if txt_indices else None,
        "min_3d_idx": min(pc_indices) if pc_indices else None,
        "max_3d_idx": max(pc_indices) if pc_indices else None,
    }
    return stat


def print_stat(stat: Dict[str, Any]) -> None:
    print(f"\n[{stat['name']}]")
    print(f"  pairs          : {stat['num_pairs']}")
    print(f"  unique pairs   : {stat['num_unique_pairs']}")
    print(f"  duplicate pairs: {stat['duplicate_pairs']}")
    print(f"  unique texts   : {stat['num_unique_texts']}")
    print(f"  unique 3D      : {stat['num_unique_3d']}")
    print(f"  text idx range : {stat['min_text_idx']} -> {stat['max_text_idx']}")
    print(f"  3D idx range   : {stat['min_3d_idx']} -> {stat['max_3d_idx']}")


def tensor_shape(path: str):
    import torch

    if path is None or path == "":
        return None
    if not os.path.exists(path):
        print(f"  [missing] {path}")
        return None

    x = torch.load(path, map_location="cpu")
    if hasattr(x, "shape"):
        return tuple(x.shape)
    if isinstance(x, dict):
        return {
            k: tuple(v.shape) if hasattr(v, "shape") else type(v).__name__
            for k, v in x.items()
        }
    return type(x).__name__


def maybe_check_features(args) -> None:
    if not args.check_features:
        return

    print("\n[Feature tensor shapes]")
    paths = [
        ("train_txt", args.train_txt_path),
        ("train_txt_mask", args.train_txt_mask_path),
        ("train_3d", args.train_cld_path),
        ("test_txt", args.test_txt_path),
        ("test_txt_mask", args.test_txt_mask_path),
        ("test_3d", args.test_cld_path),
    ]
    for name, path in paths:
        print(f"  {name}: {path}")
        print(f"    shape: {tensor_shape(path)}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_link_path", default="./save/Elephant_link_train.json")
    parser.add_argument("--test_link_path", default="./save/Elephant_link_test.json")

    # Optional feature paths, only loaded when --check_features is used.
    parser.add_argument("--train_txt_path", default="./feature/Elephant/train/txt_features_CLIP.pt")
    parser.add_argument("--train_txt_mask_path", default="./feature/Elephant/train/txt_masks_CLIP.pt")
    parser.add_argument("--train_cld_path", default="./feature/Elephant/train/pc_features_DGCNN.pt")
    parser.add_argument("--test_txt_path", default="./feature/Elephant/test/txt_features_CLIP.pt")
    parser.add_argument("--test_txt_mask_path", default="./feature/Elephant/test/txt_masks_CLIP.pt")
    parser.add_argument("--test_cld_path", default="./feature/Elephant/test/pc_features_DGCNN.pt")

    parser.add_argument("--expected", type=int, default=8935)
    parser.add_argument("--check_features", action="store_true")

    args = parser.parse_args()

    train_links = load_json(args.train_link_path)
    test_links = load_json(args.test_link_path)

    train_stat = summarize_links("train", train_links)
    test_stat = summarize_links("test", test_links)

    print_stat(train_stat)
    print_stat(test_stat)

    total_pairs = train_stat["num_pairs"] + test_stat["num_pairs"]
    total_unique_pairs = train_stat["num_unique_pairs"] + test_stat["num_unique_pairs"]

    print("\n[Total]")
    print(f"  train pairs + test pairs        : {total_pairs}")
    print(f"  train unique pairs + test unique: {total_unique_pairs}")
    print(f"  expected                        : {args.expected}")

    if total_pairs == args.expected:
        print("  result                          : OK, total pair count matches expected.")
    else:
        print("  result                          : NOT MATCHED.")
        print(f"  difference                      : {total_pairs - args.expected}")

    maybe_check_features(args)


if __name__ == "__main__":
    main()
