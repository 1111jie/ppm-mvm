from os import path
from aco import ACO
import sys
import numpy as np
from scipy.spatial import distance_matrix
import logging
import sys
import matplotlib.pyplot as plt

sys.path.insert(0, "../../../")

import gpt
from utils.utils import get_heuristic_name

possible_func_names = ["heuristics", "heuristics_v1", "heuristics_v2", "heuristics_v3"]

heuristic_name = get_heuristic_name(gpt, possible_func_names)
heuristics = getattr(gpt, heuristic_name)

N_ITERATIONS = 100
N_ANTS = 30


def solve(node_pos):
    dist_mat = distance_matrix(node_pos, node_pos)
    dist_mat[np.diag_indices_from(dist_mat)] = 1  # Prevent division by zero
    heu = heuristics(dist_mat.copy()) + 1e-9  # Avoid zero in heuristic calculation
    heu[heu < 1e-9] = 1e-9
    aco = ACO(dist_mat, heu, n_ants=30)
    obj, path = aco.run(100, return_best_path=True)
    return obj, path

def plot_tsp_path(node_pos, path, title="TSP Path-ReEvo"):
    plt.figure(figsize=(10, 6))
    plt.scatter(node_pos[:, 0], node_pos[:, 1], c='red', marker='o')  # 绘制节点
    for i in range(len(path)):
        start = path[i]
        end = path[(i + 1) % len(path)]
        plt.plot([node_pos[start, 0], node_pos[end, 0]], [node_pos[start, 1], node_pos[end, 1]], 'b-')
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    save_path = 'D:\AEL\ReEvo\chart\mutation-chart\TSP路径图\TSP_ReEvo.png'
    plt.savefig(save_path)
    plt.show()

if __name__ == "__main__":
    print("[*] Running ...")
    dataset_path = r"D:\AEL\ReEvo\chart\mutation-chart\TSP路径图\node_100.npy"
    node_positions = np.load(dataset_path)
    objs = []
    for i, node_pos in enumerate(node_positions):
        obj, path = solve(node_pos)
        objs.append(obj.item())
        print(f"Path for instance {i} (Index): {path}")
        print(f"Path for instance {i} (Coordinates): {node_pos[path]}")
    print(f"[*] Average for OBJ: {np.mean(objs)}")