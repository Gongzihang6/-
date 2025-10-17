from __future__ import annotations

from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_tokenizer(model_checkpoint: str):
    return AutoTokenizer.from_pretrained(model_checkpoint)


def load_classification_model(
    model_checkpoint: str,
    num_labels: int,
    id2label,
    label2id,
):
    return AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )