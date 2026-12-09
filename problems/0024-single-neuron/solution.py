import math
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    np_features = np.array(features)
    np_weights = np.array(weights)
    np_bias = np.array(bias)
    
    outputs = np_features @ np_weights + bias
    probabilities = 1 / (1 + np.exp(-outputs))
    mse = np.sum(np.power((probabilities - labels), 2)) / len(labels)

    return probabilities, mse