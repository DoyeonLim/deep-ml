import numpy as np

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    points = np.array(points, dtype=float)
    initial_centroids = np.array(initial_centroids, dtype=float)

    for i in range(max_iterations):
        diff = points[:, None, :] - initial_centroids[None, :, :]
        distance = np.linalg.norm(diff, ord=2, axis=2)
        cluster = np.argmin(distance, axis=1)
        for kk in range(k):
            c = np.mean(points[cluster==kk], axis=0)
            initial_centroids[kk] = c

    return [tuple(c) for c in initial_centroids.tolist()]