import numpy as np

def k_nearest_neighbors(points, query_point, k):
    """
    Find k nearest neighbors to a query point
    
    Args:
        points: List of tuples representing points [(x1, y1), (x2, y2), ...]
        query_point: Tuple representing query point (x, y)
        k: Number of nearest neighbors to return
    
    Returns:
        List of k nearest neighbor points as tuples
        When distances are tied, points appearing earlier in the input list come first.
    """
    np_points = np.array(points)
    np_query = np.array(query_point)
    diff = np_points - np_query

    dis = np.linalg.norm(diff, ord=2, axis=1)
    index = np.argsort(dis, axis=-1, kind='stable')[:k]
    return [tuple(row) for row in np_points[index]]

