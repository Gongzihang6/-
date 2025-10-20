"""
模型加载模块

该模块负责根据指定的检查点加载预训练的分词器和序列分类模型。
"""
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_tokenizer(model_checkpoint: str):
    """
    从Hugging Face Hub加载分词器。

    Args:
        model_checkpoint (str): 模型的检查点名称。

    Returns:
        一个与指定模型匹配的分词器实例。
    """
    print(f"--- 正在加载分词器: {model_checkpoint} ---")
    return AutoTokenizer.from_pretrained(model_checkpoint)


def load_model(model_checkpoint: str, num_labels: int = 2):
    """
    从Hugging Face Hub加载用于序列分类的预训练模型。

    该函数不包含任何回退逻辑，如果模型加载失败，则会直接抛出异常，
    以确保严格遵循预期的模型配置。

    Args:
        model_checkpoint (str): 模型的检查点名称。
        num_labels (int): 分类任务的标签数量。默认为2（二分类）。

    Returns:
        一个用于序列分类的预训练模型实例。
    """
    print(f"--- 正在加载模型: {model_checkpoint} ---")
    return AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint,
        num_labels=num_labels
    )