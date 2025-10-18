from __future__ import annotations

from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_tokenizer(model_checkpoint: str):
    return AutoTokenizer.from_pretrained(model_checkpoint)


def load_classification_model(
    model_checkpoint: str,      # 预训练模型的标识符
    num_labels: int,            # 分类任务的类别数量
    id2label: dict[int, str],   # 标签ID到标签名称的映射
    label2id: dict[str, int],   # 标签名称到标签ID的映射
):
    return AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )