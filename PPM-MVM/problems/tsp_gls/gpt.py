import numpy as np
import numpy as np

def heuristics_v2(distance_matrix: np.ndarray) -> np.ndarray:
    # It's bad to include long edges in the solution
    # Compute the minimum distance for each node pair
    min_distances = np.min(distance_matrix, axis=1)
    
    # Create a matrix where each element is the complement of the minimum distance
    # This will give higher values for edges that are longer than the minimum required to visit all nodes
    heuristic_values = np.where(distance_matrix <= min_distances[:, None], 0, distance_matrix - min_distances[:, None])
    
    # Normalize the values to be between 0 and 1 to make them comparable
    heuristic_values = heuristic_values / np.max(heuristic_values)
    
    # Incorporate node visit order constraints by considering the complement of the minimum distance
    # for the next node in the sequence
    node_count = distance_matrix.shape[0]
    next_min_distances = np.min(distance_matrix, axis=1)
    
    # Calculate the difference between the current minimum distance and the next minimum distance
    # This will penalize large differences in node visit order
    visit_order_penalty = np.abs(min_distances[:, None] - next_min_distances[None, :])
    
    # Multiply the visit order penalty with a factor to emphasize the cost
    visit_order_penalty *= 0.1
    
    # Combine the edge length heuristic with the visit order penalty
    heuristic_values += visit_order_penalty
    
    return heuristic_values
