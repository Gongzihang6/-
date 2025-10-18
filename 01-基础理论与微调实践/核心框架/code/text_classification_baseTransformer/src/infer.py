from __future__ import annotations

from typing import List, Tuple

import torch

# 进行批量分词和填充/截断
def tokenize_texts(tokenizer, texts_list: List[str]):
    """Batch tokenization with padding and truncation.
    输入一个文本列表，返回一个字典，包含输入_ids、token_type_ids、attention_mask等。
    """
    print("1. 开始Tokenization...")
    inputs = tokenizer(
        texts_list,
        padding="longest",
        truncation=True,
        return_tensors="pt",
    )
    print("Tokenization完成。")
    return inputs

# 接收模型和预处理好的数据，执行模型的前向计算，并返回模型的原始输出（logits）
def get_model_predictions(model, device, tokenized_inputs) -> torch.Tensor:
    """Run forward pass and return logits.
    输入一个模型和tokenized_inputs，返回模型的logits
    """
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
    predicted_class_ids_cpu = predicted_class_ids.cpu().numpy()     # 转换为CPU上的numpy数组
    predicted_labels = [id2label[int(class_id)] for class_id in predicted_class_ids_cpu]
    print("后处理完成。")
    return predicted_labels, probabilities.cpu().numpy().tolist()

# 调用前面的方法，完成从原始文本到分类标签的手动流程
def classify_texts_manual(tokenizer, model, device, id2label, texts_list: List[str]) -> List[str]:
    """Manual classification pipeline.
    输入一个文本列表，返回一个分类标签列表。
    """
    print("\n===== 开始手动实现的分类流程 =====")
    tokenized_inputs = tokenize_texts(tokenizer, texts_list)
    logits = get_model_predictions(model, device, tokenized_inputs)
    predicted_labels, _ = post_process_results(logits, id2label)
    print("===== 手动流程结束 =====\n")
    return predicted_labels