from __future__ import annotations

import argparse
from pathlib import Path

import torch

# 从src目录下导入预先写好的包
from src import data as data_mod
from src import models as models_mod
from src import infer as infer_mod
from src import train as train_mod
from src.utils import (
    get_device,
    ensure_dir,
    set_seed,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_LOG_DIR,
)
from src.pipeline_compare import run_pipeline_comparison


def main():
    # Hardcoded arguments for simplicity and robustness
    seed = 42
    model_checkpoint = "distilbert-base-uncased"
    train_batch_size = 8
    eval_batch_size = 8
    epochs = 1
    max_steps = 500

    set_seed(seed)

    # Ensure directories exist
    ensure_dir(DEFAULT_LOG_DIR)
    ensure_dir(DEFAULT_OUTPUT_DIR.parent)

    # Environment check
    device = get_device()
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

    # Load and explore dataset
    ag_news = data_mod.load_ag_news()
    data_mod.explore_dataset(ag_news)
    id2label, label2id = data_mod.create_label_mappings(ag_news)
    texts_for_testing = data_mod.get_texts_for_testing(ag_news)
    print("\n--- 用于测试的示例文本 ---")
    for t in texts_for_testing:
        print(f"- {t[:80]}...")

    # Load pretrained tokenizer & model (unfine-tuned)
    tokenizer = models_mod.load_tokenizer(model_checkpoint)
    model = models_mod.load_classification_model(
        model_checkpoint,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)
    print(f"\n模型已加载到: {device}")

    print("\n--- 使用未经微调的模型进行预测 ---")
    predictions_raw = infer_mod.classify_texts_manual(tokenizer, model, device, id2label, texts_for_testing)
    for text, label in zip(texts_for_testing, predictions_raw):
        print(f"文本: {text[:80]}...\n  -> 预测标签: {label}\n")

    # Fine-tuning (now mandatory)
    tokenized_ag_news = train_mod.tokenize_dataset(ag_news, tokenizer)
    training_args = train_mod.build_training_args(
        output_dir=str(DEFAULT_OUTPUT_DIR),
        logging_dir=str(DEFAULT_LOG_DIR),
        num_train_epochs=epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        max_steps=max_steps,
    )
    trainer = train_mod.build_trainer(model, tokenizer, tokenized_ag_news, training_args)
    print("\n--- 开始模型微调 ---")
    trainer.train()
    print("--- 模型微调完成 ---")
    best_model_path = str(DEFAULT_OUTPUT_DIR) # Use the output dir directly

    # Reload best model & tokenizer
    print(f"\n--- 从 {best_model_path} 加载微调后的模型 ---")
    model = models_mod.AutoModelForSequenceClassification.from_pretrained(best_model_path)
    tokenizer = models_mod.AutoTokenizer.from_pretrained(best_model_path)
    model.to(device)

    print("\n\n--- 使用微调后的模型进行预测 ---")
    predictions_ft = infer_mod.classify_texts_manual(tokenizer, model, device, id2label, texts_for_testing)
    for text, label in zip(texts_for_testing, predictions_ft):
        print(f"文本: {text[:80]}...\n  -> 预测标签: {label}\n")

    # Pipeline comparison
    run_pipeline_comparison(model, tokenizer, device, texts_for_testing)


if __name__ == "__main__":
    main()