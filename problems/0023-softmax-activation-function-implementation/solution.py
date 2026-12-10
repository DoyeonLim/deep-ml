import math
import numpy as np

def softmax(scores: list[float]) -> list[float]:
    np_scores = np.array(scores)
    final_scores = np_scores - np.max(np_scores)
    return np.exp(final_scores) / np.sum(np.exp(final_scores))