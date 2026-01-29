from os import path
from aco import ACO
import sys
import numpy as np
from scipy.spatial import distance_matrix
import logging
import sys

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
    dist_mat[np.diag_indices_from(dist_mat)] = 1  # set diagonal to a large number
    heu = heuristics(dist_mat.copy()) + 1e-9
    heu[heu < 1e-9] = 1e-9
    aco = ACO(dist_mat, heu, n_ants=N_ANTS)
    obj = aco.run(N_ITERATIONS)
    return obj


if __name__ == "__main__":
    print("[*] Running ...")

    #problem_size = int(sys.argv[1])
    #root_dir = sys.argv[2]

    basepath = path.join(path.dirname(__file__), "dataset")
    # if not path.isfile(path.join(basepath, "train50_dataset.npy")):
    #     from gen_inst import generate_datasets
    #
    #     generate_datasets()
    dataset_path = path.join(basepath, f"val_dataset.npy")
    node_positions = np.load(dataset_path)
    logging.info(f"[*] Evaluating {dataset_path}")
    n_instances = node_positions.shape[0]
    objs = []
    for i, node_pos in enumerate(node_positions):
        obj = solve(node_pos)
        objs.append(obj.item())
    print(f"[*] Average for {problem_size}: {np.mean(objs)}")