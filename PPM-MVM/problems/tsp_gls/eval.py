import numpy as np
import logging
from gen_inst import TSPInstance, load_dataset, dataset_conf
from gls import guided_local_search
from tqdm import tqdm

try:
    from gpt import heuristics_v2 as heuristics
except:
    from gpt import heuristics

perturbation_moves = 30
iter_limit = 1200

def calculate_cost(inst: TSPInstance, path: np.ndarray) -> float:    #inst.distmat 是TSP实例的距离矩阵。
    return inst.distmat[path, np.roll(path, 1)].sum().item()   #np.roll(path, 1) 创建 path 的一个移位版本，
                                                                    # 将每个城市与下一个配对以求和旅行成本。

def solve(inst: TSPInstance) -> float:
    heu = heuristics(inst.distmat.copy())  #assert 确认启发式返回的矩阵尺寸符合预期，即城市数量的平方。
    assert tuple(heu.shape) == (inst.n, inst.n) #assert 确认启发式返回的矩阵尺寸符合预期，即城市数量的平方。
    result = guided_local_search(inst.distmat, heu, perturbation_moves, iter_limit) #guided_local_search 使用启发式的结果作为输入，通过指导性局部搜索
    # print(result)
    return calculate_cost(inst, result)

if __name__ == "__main__":
    import sys
    import os

    print("[*] Running ...")

    problem_size = int(sys.argv[1])
    mood = sys.argv[3]
    assert mood in ['train', 'val', "test"]

    basepath = os.path.dirname(__file__)
    # automacially generate dataset if nonexists
    if not os.path.isfile(os.path.join(basepath, f"dataset/train{dataset_conf['train'][0]}_dataset.npy")):
        from gen_inst import generate_datasets
        generate_datasets()
    
    if mood == 'train':
        dataset_path = os.path.join(basepath, f"dataset/{mood}{problem_size}_dataset.npy")
        dataset = load_dataset(dataset_path)
        n_instances = dataset[0].n

        print(f"[*] Dataset loaded: {dataset_path} with {n_instances} instances.")
        
        objs = []
        for i, instance in enumerate(dataset):
            obj = solve(instance)
            print(f"[*] Instance {i}: {obj}")
            objs.append(obj)
        
        print("[*] Average:")
        print(np.mean(objs))

    else: # mood == 'val'
        for problem_size in dataset_conf['val']:
            dataset_path = os.path.join(basepath, f"dataset/{mood}{problem_size}_dataset.npy")
            dataset = load_dataset(dataset_path)
            n_instances = dataset[0].n
            logging.info(f"[*] Evaluating {dataset_path}")

            objs = []
            for i, instance in enumerate(tqdm(dataset)):
                obj = solve(instance)
                objs.append(obj)
            
            print(f"[*] Average for {problem_size}: {np.mean(objs)}")