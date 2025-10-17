from __future__ import annotations

from typing import Dict, List, Tuple

from datasets import load_dataset, DatasetDict


def load_ag_news() -> DatasetDict:
    """Load the AG News dataset."""
    return load_dataset("ag_news")


def create_label_mappings(ag_news: DatasetDict) -> Tuple[Dict[int, str], Dict[str, int]]:
    labels = ag_news["train"].features["label"].names
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}
    return id2label, label2id


def explore_dataset(ag_news: DatasetDict) -> None:
    print(ag_news)
    print("\n--- 示例数据 ---")
    sample = ag_news["train"][0]
    print(sample)


def get_texts_for_testing(ag_news: DatasetDict) -> List[str]:
    indices = [0, 2, 3, 5, 6]
    return [ag_news["test"][i]["text"] for i in indices]