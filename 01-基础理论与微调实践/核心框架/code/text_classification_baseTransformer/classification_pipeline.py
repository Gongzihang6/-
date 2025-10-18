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
    # 设置模型训练参数，接收命令行参数
    parser = argparse.ArgumentParser(description="End-to-end text classification pipeline") # 初始化命令行参数解析器
    parser.add_argument("--model_checkpoint", type=str, default="distilbert-base-uncased")  # 模型检查点路径，默认distilbert-base-uncased
    parser.add_argument("--seed", type=int, default=42)  # 随机种子，默认42
    parser.add_argument("--train_batch_size", type=int, default=8)  # 训练批次大小，默认8
    parser.add_argument("--eval_batch_size", type=int, default=8)  # 评估批次大小，默认8
    parser.add_argument("--epochs", type=int, default=10)  # 训练轮数，默认1
    parser.add_argument("--max_steps", type=int, default=500)   # 最大训练步数，默认500
    args = parser.parse_args()  # 返回解析后的参数对象

    # 输出当前模型运行参数
    print("\n--- 当前模型运行参数 ---")
    for key, value in vars(args).items():
        print(f"{key}: {value}")

    # 设置整个运行环境的随机种子，确保可重复性
    set_seed(args.seed)

    # 确保输出路径存在
    ensure_dir(DEFAULT_LOG_DIR)
    ensure_dir(DEFAULT_OUTPUT_DIR.parent)

    # 检查环境配置，torch版本，cuda配置，GPU是否可用等
    device = get_device()
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

    # 数据集加载和探索，看一下数据集长什么样子
    ag_news = data_mod.load_ag_news()
    data_mod.explore_dataset(ag_news)
    id2label, label2id = data_mod.create_label_mappings(ag_news)
    texts_for_testing = data_mod.get_texts_for_testing(ag_news)
    print("\n--- 用于测试的示例文本 ---")
    for t in texts_for_testing:
        print(f"- {t[:80]}...")     # 展示测试的示例文本中每个文本的前80个字符

    # 加载预训练的分词器和分类模型（未微调）
    tokenizer = models_mod.load_tokenizer(args.model_checkpoint)
    model = models_mod.load_classification_model(
        args.model_checkpoint,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)    # 将模型移动到指定的设备（如GPU）
    print(f"\n模型已加载到: {device}")

    print("\n--- 使用未经微调的模型进行预测 ---")
    # 展示未经微调模型对测试文本的预测结果以及真实标签
    predictions_raw = infer_mod.classify_texts_manual(tokenizer, model, device, id2label, texts_for_testing)
    true_labels = [id2label[label] for label in ag_news["test"][[0, 2, 3, 5, 6]]["label"]]
    for text, true_label, pred_label in zip(texts_for_testing, true_labels, predictions_raw):
        print(f"文本: {text[:80]}...\n  -> 真实标签: {true_label}\n  -> 预测标签: {pred_label}\n")


    # Fine-tuning
    tokenized_ag_news = train_mod.tokenize_dataset(ag_news, tokenizer)
    training_args = train_mod.build_training_args(
        output_dir=str(DEFAULT_OUTPUT_DIR),
        logging_dir=str(DEFAULT_LOG_DIR),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        max_steps=args.max_steps,
    )
    trainer = train_mod.build_trainer(model, tokenizer, tokenized_ag_news, training_args)
    print("\n--- 开始模型微调 ---")
    trainer.train()
    print("--- 模型微调完成 ---")

    best_model_path = train_mod.best_model_path_or_default(trainer, str(DEFAULT_OUTPUT_DIR))

    # Reload best model & tokenizer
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