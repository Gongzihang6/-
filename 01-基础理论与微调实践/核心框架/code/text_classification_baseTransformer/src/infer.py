from __future__ import annotations

from typing import List, Tuple

import torch


def tokenize_texts(tokenizer, texts_list: List[str]):
    """Batch tokenization with padding and truncation."""
    print("1. 开始Tokenization...")
    inputs = tokenizer(
        texts_list,
        padding="longest",
        truncation=True,
        return_tensors="pt",
    )
    print("Tokenization完成。")
    return inputs


def get_model_predictions(model, device, tokenized_inputs) -> torch.Tensor:
    """Run forward pass and return logits."""
    print("2. 开始模型推理...")
    inputs_on_device = {k: v.to(device) for k, v in tokenized_inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs_on_device)
    logits = outputs.logits
    print("模型推理完成。")
    return logits


def post_process_results(logits: torch.Tensor, id2label) -> Tuple[List[str], List[List[float]]]:
    """Softmax + argmax, map ids to labels."""
    print("3. 开始结果后处理...")
    probabilities = torch.softmax(logits, dim=-1)
    predicted_class_ids = torch.argmax(probabilities, dim=-1)
    predicted_class_ids_cpu = predicted_class_ids.cpu().numpy()
    predicted_labels = [id2label[int(class_id)] for class_id in predicted_class_ids_cpu]
    print("后处理完成。")
    return predicted_labels, probabilities.cpu().numpy().tolist()


def classify_texts_manual(tokenizer, model, device, id2label, texts_list: List[str]) -> List[str]:
    print("\n===== 开始手动实现的分类流程 =====")
    tokenized_inputs = tokenize_texts(tokenizer, texts_list)
    logits = get_model_predictions(model, device, tokenized_inputs)
    predicted_labels, _ = post_process_results(logits, id2label)
    print("===== 手动流程结束 =====\n")
    return predicted_labels