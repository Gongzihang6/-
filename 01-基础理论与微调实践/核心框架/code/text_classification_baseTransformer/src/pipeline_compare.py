from __future__ import annotations

from typing import List

from transformers import pipeline

from .utils import device_index, format_json

# 使用Hugging Face的Pipeline推理测试文本
def run_pipeline_comparison(model, tokenizer, device, texts_for_testing: List[str]) -> str:
    print("\n===== 使用Hugging Face Pipeline进行对比 =====")
    clf = pipeline("text-classification", model=model, tokenizer=tokenizer, device=device_index(device))
    results = clf(texts_for_testing)
    formatted = format_json(results)
    print(formatted)
    return formatted