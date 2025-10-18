from __future__ import annotations

import numpy as np
import evaluate


_metric_accuracy = evaluate.load("accuracy")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return _metric_accuracy.compute(predictions=predictions, references=labels)