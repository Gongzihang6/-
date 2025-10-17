import torch
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import numpy as np
from sklearn.metrics import accuracy_score
from pathlib import Path

# --- Hardcoded Configuration ---
MODEL_CHECKPOINT = "distilbert-base-uncased"
OUTPUT_DIR = Path("outputs/ag_news_classifier/best_model")
LOG_DIR = Path("logs/training")
SEED = 42
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
EPOCHS = 1
MAX_STEPS = 500

# --- Main Training Logic ---
def main():
    """A self-contained, simplified training script."""
    # Ensure directories exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Set seed for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Load dataset
    print("--- Loading AG News dataset ---")
    ag_news = load_dataset("ag_news")
    labels = ag_news["train"].features["label"].names
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}
    print("Dataset loaded successfully.")

    # Load tokenizer and model
    print(f"--- Loading tokenizer and model from '{MODEL_CHECKPOINT}' ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Model loaded to: {device}")

    # Tokenize dataset
    def preprocess_function(examples):
        return tokenizer(examples["text"], truncation=True)

    print("--- Tokenizing dataset ---")
    tokenized_ag_news = ag_news.map(preprocess_function, batched=True)
    tokenized_ag_news = tokenized_ag_news.rename_column("label", "labels")
    print("Tokenization complete.")

    # Define metrics computation
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        preds = np.argmax(predictions, axis=-1)
        return {"accuracy": accuracy_score(labels, preds)}

    # Build Training Arguments
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        max_steps=MAX_STEPS,
        logging_dir=str(LOG_DIR),
        logging_steps=100,
    )

    # Build Trainer
    data_collator = DataCollatorWithPadding(tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ag_news["train"].shuffle(seed=SEED),
        eval_dataset=tokenized_ag_news["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
    )

    # Train the model
    print("\n--- Starting model fine-tuning ---")
    trainer.train()
    print("--- Model fine-tuning complete ---")

    # Save the best model
    print(f"--- Saving the best model to {OUTPUT_DIR} ---")
    trainer.save_model(str(OUTPUT_DIR))
    print("Model saved successfully.")

if __name__ == "__main__":
    main()