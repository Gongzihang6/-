import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import pipeline
from safetensors.torch import save_file as safe_save_file

from typing import Optional
from src.data import load_chnsenticorp, tokenize_dataset, id2label_label2id_binary
from src.models import load_tokenizer, load_model
from src.training import build_training_args, build_trainer


DEFAULT_MODEL_CKPT = "bert-base-chinese"
DEFAULT_OUTPUT_DIR = Path("outputs/sentiment_bert_chn/best_model")
DEFAULT_LOG_DIR = Path("logs/training")


def train_and_eval(
    model_checkpoint: str = DEFAULT_MODEL_CKPT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    log_dir: Path = DEFAULT_LOG_DIR,
    train_size: int = 5000,
    eval_size: int = 1000,
    epochs: int = 1,
    lr: float = 2e-5,
    batch_size: int = 16,
    push_to_hub: bool = False,
    hub_model_id: Optional[str] = None,
):
    # Prepare dirs
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    np.random.seed(42)

    # 1) Load dataset
    ds = load_chnsenticorp()

    # 2) Tokenizer & tokenize
    tokenizer = load_tokenizer(model_checkpoint)
    tokenized = tokenize_dataset(ds, tokenizer)
    tokenized.set_format("torch")

    # Small subsets for quick training
    train_ds = tokenized["train"].shuffle(seed=42).select(range(train_size))
    eval_ds = tokenized["test"].shuffle(seed=42).select(range(eval_size))

    # 3) Labels mapping and model
    id2label, label2id = id2label_label2id_binary()
    model = load_model(model_checkpoint, id2label=id2label, label2id=label2id)
    model.to(device)

    # 4) Trainer
    training_args = build_training_args(
        output_dir=str(output_dir),
        logging_dir=str(log_dir),
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
    )
    trainer = build_trainer(model, tokenizer, train_ds, eval_ds, training_args)

    # 5) Train
    print("\n--- 开始模型微调 ---")
    trainer.train()
    print("--- 模型微调完成 ---")

    # 6) Evaluate
    print("\n--- 评估模型 ---")
    metrics = trainer.evaluate(eval_dataset=eval_ds)
    print(metrics)

    # 7) Save
    print(f"\n--- 保存模型到 {output_dir} ---")
    trainer.save_model(str(output_dir))

    # 7.1) 额外保存为safetensors并移除bin文件，避免旧版torch加载限制
    try:
        safetensors_path = output_dir / "model.safetensors"
        safe_save_file(model.state_dict(), str(safetensors_path))
        bin_path = output_dir / "pytorch_model.bin"
        if bin_path.exists():
            bin_path.unlink()
        print(f"已保存safetensors权重: {safetensors_path}")
    except Exception as e:
        print(f"保存safetensors失败，将保留pytorch_model.bin。原因: {e}")

    # 8) Optional: push to hub
    if push_to_hub and hub_model_id:
        try:
            print(f"\n--- 推送模型到 Hub: {hub_model_id} ---")
            trainer.push_to_hub(repo_id=hub_model_id, commit_message="Upload fine-tuned model")
            print("模型已成功推送到Hub!")
        except Exception as e:
            print(f"推送到Hub失败: {e}")

    # 9) Quick local pipeline test
    print("\n--- 使用pipeline进行本地模型测试 ---")
    clf = pipeline("sentiment-analysis", model=str(output_dir))
    samples = [
        "这家餐厅的菜品味道真是太棒了，服务也很好！",
        "等了两个小时才上菜，体验非常糟糕。",
        "虽然价格有点贵，但物有所值。",
    ]
    print(clf(samples))


def parse_args():
    ap = argparse.ArgumentParser(description="Chinese Sentiment Analysis Training")
    ap.add_argument("--model_checkpoint", type=str, default=DEFAULT_MODEL_CKPT)
    ap.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--log_dir", type=str, default=str(DEFAULT_LOG_DIR))
    ap.add_argument("--train_size", type=int, default=5000)
    ap.add_argument("--eval_size", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--push_to_hub", action="store_true")
    ap.add_argument("--hub_model_id", type=str, default=None)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_eval(
        model_checkpoint=args.model_checkpoint,
        output_dir=Path(args.output_dir),
        log_dir=Path(args.log_dir),
        train_size=args.train_size,
        eval_size=args.eval_size,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )