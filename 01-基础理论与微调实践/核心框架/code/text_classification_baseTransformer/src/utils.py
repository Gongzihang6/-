'''
一些简单的工具函数
'''

from __future__ import annotations

import os
import json
import random
from pathlib import Path

import numpy as np
import torch


def get_device() -> torch.device:
    """Return CUDA if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_index(device: torch.device) -> int:
    """Return device index for transformers pipeline: 0 for GPU, -1 for CPU."""
    return 0 if device.type == "cuda" else -1


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 将一个Python对象（例如字典或列表）转换成一个格式优美、易于人类阅读的JSON字符串
def format_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=4)

# 获取当前项目的根路径，用于后续的文件路径拼接
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ag_news_classifier"
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"