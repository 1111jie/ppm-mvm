import numpy as np
import numpy as np

def heuristics_v2(distance_matrix: np.ndarray, coordinates: np.ndarray, demands: np.ndarray, capacity: int) -> np.ndarray:
    n = len(demands)
    heur = np.zeros_like(distance_matrix)

    # Normalize demands (except depot)
    max_demand = np.max(demands[1:]) if n > 1 else 1
    norm_demands = demands / max_demand

    # Parameters for tuning
    alpha = 2   # significance of distance inverse
    beta = 1.5  # influence of demand-based adjustment
    gamma = 1.5 # penalize edges that likely overflow capacity

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dist = distance_matrix[i, j]
            if dist == 0:
                continue
            
            # Estimate "remaining capacity" after visiting node i (exclude depot as i=0)
            cap_after_i = capacity - demands[i] if i != 0 else capacity
            
            # penalize paths to demanding nodes if capacity constraint likely breached:
            demand_j = demands[j]
            if demand_j > cap_after_i:
                penalty = gamma * (demand_j / capacity)**2  # heavier penalty exponentially if demand_j large
            else:
                penalty = 0

            base_score = (1 / dist)**alpha
            demand_factor = (1 - norm_demands[j])**beta  # prefers lower demand next
            score = base_score * demand_factor * max(0, 1 - penalty)

            heur[i, j] = score

    # sparsify: keep only the top-k edges per row to focus on most promising successors
    k = max(2, n // 5)  # hard threshold of best edges to keep per node
    for i in range(n):
        if i == 0:
            # depot can have many connections, keep top 2*k edges due to central role
            keep = 2 * k
        else:
            keep = k
        row = heur[i, :]
        if np.count_nonzero(row) > keep:
            threshold = np.partition(row, -keep)[-keep]
            row[row < threshold] = 0
            heur[i, :] = row

    return heur
