import numpy as np

def hard_voting_classifier(predictions: list[list[int]]) -> list[int]:
    """
    Implement a hard voting classifier using majority vote.
    
    Args:
        predictions: 2D list where predictions[i][j] is classifier i's prediction for sample j
        
    Returns:
        List of final predictions using majority vote
    """
    predictions = np.array(predictions)
    results = []

    for i in range(predictions.shape[1]):
        values, counts = np.unique(predictions[:, i], return_counts=True)
        results.append(int(values[np.argmax(counts)]))
    
    return results