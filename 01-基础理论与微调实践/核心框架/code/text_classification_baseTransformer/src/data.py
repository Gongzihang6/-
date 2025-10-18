from __future__ import annotations

from typing import Dict, List, Tuple

from datasets import load_dataset, DatasetDict

# 加载AG News数据集
def load_ag_news() -> DatasetDict:
    """Load the AG News dataset."""
    # Hugging Face datasets 库中最核心的函数之一，负责在 Hugging Face Hub 上查找、下载、缓存并加载指定的数据集。
    return load_dataset("ag_news")  

# 创建数字标签label到字符串标签的映射
def create_label_mappings(ag_news: DatasetDict) -> Tuple[Dict[int, str], Dict[str, int]]:
    """Create mappings between label indices and label names."""
    labels = ag_news["train"].features["label"].names
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}
    return id2label, label2id

# 探索数据集，打印数据集信息和示例数据
def explore_dataset(ag_news: DatasetDict) -> None:
    """Explore the AG News dataset."""
    print(ag_news)
    print("\n--- 示例数据 ---")
    sample = ag_news["train"][0]
    print(sample)

# 获取测试集中的示例文本，用于测试模型
def get_texts_for_testing(ag_news: DatasetDict) -> List[str]:
    """Get example texts from the test set for testing."""
    indices = [0, 2, 3, 5, 6]
    return [ag_news["test"][i]["text"] for i in indices]