from __future__ import annotations

from typing import Tuple

from datasets import load_dataset, DatasetDict, Dataset


def _build_synthetic_chinese_sentiment(train_size: int = 6000, test_size: int = 1000, seed: int = 42) -> DatasetDict:
    """Build a lightweight synthetic Chinese sentiment dataset as a fallback.

    The dataset contains simple templates with POSITIVE/NEGATIVE labels to allow
    local training when remote dataset cannot be downloaded (e.g., Google Drive blocked).
    """
    import random

    random.seed(seed)

    nouns = [
        "餐厅", "酒店", "手机", "服务", "物流", "客服", "质量", "体验", "价格", "性能",
        "外观", "设计", "功能", "电影", "书籍", "课程", "软件", "APP", "耳机", "电脑",
    ]
    aspects = [
        "菜品", "服务", "速度", "质量", "体验", "价格", "性能", "外观", "设计", "功能",
    ]
    pos_adj = [
        "棒", "好吃", "舒服", "满意", "友好", "便宜", "值得", "喜欢", "精彩", "推荐",
        "出色", "优质", "愉快", "开心", "惊喜", "高效", "实用", "美观", "清晰", "可靠",
    ]
    neg_adj = [
        "差", "难吃", "糟糕", "失望", "粗鲁", "昂贵", "不值", "讨厌", "糟透", "不推荐",
        "低质", "糟心", "难受", "抱怨", "低效", "鸡肋", "丑", "模糊", "迟缓", "不满意",
    ]

    positive_templates = [
        "这家{noun}的{aspect}很{adj}！",
        "总体来说，{noun}非常{adj}。",
        "太{adj}了，{noun}值得推荐。",
        "{noun}的{aspect}让人感觉很{adj}。",
        "这款{noun}的{aspect}表现{adj}，让我很满意。",
    ]
    negative_templates = [
        "这家{noun}的{aspect}很{adj}。",
        "总体来说，{noun}非常{adj}。",
        "太{adj}了，{noun}不值得购买。",
        "{noun}的{aspect}让人感觉很{adj}。",
        "这款{noun}的{aspect}表现{adj}，让我很失望。",
    ]

    def gen_example(label: int) -> dict:
        noun = random.choice(nouns)
        aspect = random.choice(aspects)
        if label == 1:
            adj = random.choice(pos_adj)
            text = random.choice(positive_templates).format(noun=noun, aspect=aspect, adj=adj)
        else:
            adj = random.choice(neg_adj)
            text = random.choice(negative_templates).format(noun=noun, aspect=aspect, adj=adj)
        return {"text": text, "label": label}

    def build_split(size: int) -> list:
        return [gen_example(1 if i % 2 == 0 else 0) for i in range(size)]

    train_list = build_split(train_size)
    test_list = build_split(test_size)

    return DatasetDict({
        "train": Dataset.from_list(train_list),
        "test": Dataset.from_list(test_list),
    })


def load_chnsenticorp() -> DatasetDict:
    """Load ChnSentiCorp with robust fallback.

    Tries to load `seamew/ChnSentiCorp` (requires `trust_remote_code=True`).
    If it fails due to remote code or network restrictions (e.g., Google Drive blocked),
    falls back to a synthetic locally generated dataset to keep the workflow unblocked.
    """
    try:
        return load_dataset("seamew/ChnSentiCorp", trust_remote_code=True)
    except Exception as e:
        print(f"加载 seamew/ChnSentiCorp 失败，使用合成数据回退。错误: {e}")
        return _build_synthetic_chinese_sentiment()


def id2label_label2id_binary() -> Tuple[dict, dict]:
    """Return a stable binary label mapping.

    0 -> NEGATIVE, 1 -> POSITIVE
    """
    id2label = {0: "NEGATIVE", 1: "POSITIVE"}
    label2id = {v: k for k, v in id2label.items()}
    return id2label, label2id


def preprocess_function(tokenizer):
    def _fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )

    return _fn


def tokenize_dataset(ds: DatasetDict, tokenizer) -> DatasetDict:
    tokenized = ds.map(preprocess_function(tokenizer), batched=True)
    tokenized = tokenized.remove_columns(["text"])  # remove raw text
    tokenized = tokenized.rename_column("label", "labels")  # trainer expects 'labels'
    return tokenized