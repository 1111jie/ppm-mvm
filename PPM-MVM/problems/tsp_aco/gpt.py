import numpy as np
import numpy as np

def heuristics_v2(distance_matrix: np.ndarray) -> np.ndarray:
    n = distance_matrix.shape[0]
    dist = distance_matrix.copy()
    np.fill_diagonal(dist, np.inf)  # exclude self loops for ranking and inverse

    inv_dist = 1 / dist  # attractiveness measure
    inv_dist[dist == 0] = 0  # avoid divide by zero if zero distances off-diagonal exist

    # Determine top k neighbors per node with decaying weights emphasizing closer edges
    k = max(3, n // 4)
    weight_decay = np.linspace(1.0, 0.25, k)

    # Rank edges per node based on increasing distance (lower dist = better)
    row_ranks = np.argsort(dist, axis=1)
    scores = np.zeros_like(dist)

    for i in range(n):
        top_neighbors = row_ranks[i, :k]
        scores[i, top_neighbors] = weight_decay

    # Combine inverse distance with rank-based weights
    combined_scores = inv_dist * scores

    # Sparsify by thresholding based on median of positive scores to focus on more promising edges
    positive_scores = combined_scores[combined_scores > 0]
    if positive_scores.size > 0:
        threshold = np.median(positive_scores)
        combined_scores = np.where(combined_scores >= threshold, combined_scores, 0)
    else:
        combined_scores[:] = 0

    # Symmetrize heuristics by taking elementwise maximum to preserve best direction
    heuristics_matrix = np.maximum(combined_scores, combined_scores.T)

    # No self loops
    np.fill_diagonal(heuristics_matrix, 0)

    return heuristics_matrix
