from __future__ import annotations

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig


def load_tokenizer(model_checkpoint: str):
    return AutoTokenizer.from_pretrained(model_checkpoint)


def load_model(
    model_checkpoint: str,
    id2label,
    label2id,
):
    try:
        # 优先尝试加载预训练权重（若存在safetensors会自动使用）
        return AutoModelForSequenceClassification.from_pretrained(
            model_checkpoint,
            num_labels=len(id2label),
            id2label=id2label,
            label2id=label2id,
        )
    except Exception as e:
        # 若因安全限制或网络问题导致权重加载失败，则回退为随机初始化
        print(f"加载预训练权重失败，改用随机初始化模型。错误: {e}")
        config = AutoConfig.from_pretrained(model_checkpoint, num_labels=len(id2label), id2label=id2label, label2id=label2id)
        return AutoModelForSequenceClassification.from_config(config)