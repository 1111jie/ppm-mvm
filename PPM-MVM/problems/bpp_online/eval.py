"""
Adapted from https://github.com/google-deepmind/funsearch
"""

import numpy as np
import pickle
import sys
import os

from gpt import priority_v2 as priority


def get_valid_bin_indices(item: float, bins: np.ndarray) -> np.ndarray:
    """Returns indices of bins in which item can fit."""
    return np.nonzero((bins - item) >= 0)[0]


def online_binpack(
    items: tuple[float, ...], bins: np.ndarray
) -> tuple[list[list[float, ...], ...], np.ndarray]:
    """Performs online binpacking of `items` into `bins`."""
    # Track which items are added to each bin.
    packing = [[] for _ in bins]
    # Add items to bins.
    for item in items:
        # Extract bins that have sufficient space to fit item.
        valid_bin_indices = get_valid_bin_indices(item, bins)

        # --- NEW: 若没有可用 bin，则追加一个容量与 bins[0] 相同的新 bin，避免后续 argmax 空序列 ---
        if valid_bin_indices.size == 0:
            bins = np.append(bins, bins[0])
            packing.append([])
            valid_bin_indices = np.array([len(bins) - 1])

        # Score each bin based on heuristic.
        pr = priority(item, bins[valid_bin_indices])

        # --- NEW: 健壮性处理：空/NaN 时回退到 First-Fit（更中性，减少偶然“完美”）---
        if pr is None:
            pr = np.array([])
        else:
            pr = np.asarray(pr)
            # 将 NaN/Inf 设为极小，避免 argmax 异常
            pr = np.nan_to_num(pr, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)

        if pr.size == 0 or np.all(np.isneginf(pr)):
            best_bin = valid_bin_indices[0]  # First-Fit 回退
        else:
            # Add item to bin with highest priority.
            best_bin = valid_bin_indices[np.argmax(pr)]

        bins[best_bin] -= item
        packing[best_bin].append(item)
    # Remove unused bins from packing.
    packing = [bin_items for bin_items in packing if bin_items]
    return packing, bins


def evaluate(instances: dict) -> float:
    """Evaluate heuristic function on a set of online binpacking instances."""
    # List storing number of bins used for each instance.
    num_bins = []
    # Perform online binpacking for each instance.
    for name in instances:
        if name == 'l1_bound':
            continue
        instance = instances[name]
        capacity = instance['capacity']
        items = instance['items']
        items = np.array(items) if isinstance(items, list) else items
        # Create num_items bins so there will always be space for all items,
        # regardless of packing order. Array has shape (num_items,).
        bins = np.array([capacity for _ in range(instance['num_items'])])
        initial_len = len(bins)  # --- NEW: 记录初始 bin 数量 ---

        # Pack items into bins and return remaining capacity in bins_packed, which
        # has shape (num_items,).
        _, bins_packed = online_binpack(items.astype(float), bins)

        # If remaining capacity in a bin is equal to initial capacity, then it is
        # unused. Count number of used bins.
        # --- NEW: 仅统计最初那部分，避免追加的新 bin 影响统计 ---
        num_bins.append((bins_packed[:initial_len] != capacity).sum())
    # Score of heuristic function is negative of average number of bins used
    # across instances (as we want to minimize number of bins).
    return -np.mean(num_bins)


def is_valid_packing(
    packing: list[list[float, ...], ...], items: list[float], capacity: float
) -> bool:
    """Returns whether `packing` is valid.

    Returns whether `packing` is a valid packing of `items` into bins of size
    `capacity`.
    """
    # Check that items in packing are exactly the same as list of input items.
    packed_items = sum(packing, [])  # Join items in each bin into a single list.
    if sorted(packed_items) != sorted(items):
        return False

    # Check that each bin contains less than `capacity` items .
    for bin_items in packing:
        if sum(bin_items) > capacity:
            return False

    return True


def _print_result(file_name: str, avg_num_bins: float, l1_bound: float):
    eps = 1e-9
    excess = (avg_num_bins - l1_bound) / l1_bound
    print(file_name)
    print(f'\t Average number of bins: {avg_num_bins:.12f}')
    print(f'\t Lower bound on optimum: {l1_bound:.12f}')
    print(f'\t Excess: {100 * excess:.6f}%')
    if abs(avg_num_bins - l1_bound) < eps:
        print('\t Note: average is numerically at the L1 bound (within tolerance).')
    print("[*] Average (Excess %):")
    print(excess * 100)
    return excess


if __name__ == "__main__":
    print("[*] Running ...")

    # --- CLI ---
    # problem_size 仅作兼容保留；可传 -1 或具体值（5000/10000/100000）
    problem_size = int(sys.argv[1])
    root_dir = sys.argv[2]  # reserved for compatibility
    mood = sys.argv[3]
    assert mood in ['train', 'val', 'test'], "mood must be one of ['train','val','test']"
    assert problem_size in [-1, 5000, 10000, 100000]

    basepath = os.path.dirname(__file__)

    # 需要评测的全部数据集
    sizes = [5000, 10000, 100000]
    targets = [(f"weibull_{size // 1000}k_{mood}.pickle",
                os.path.join(basepath, "dataset", f"weibull_{size // 1000}k_{mood}.pickle"))
               for size in sizes]

    # 若任一目标数据集不存在，则尝试生成
    if any(not os.path.isfile(path) for _, path in targets):
        try:
            from gen_inst import generate_datasets
            print("[*] Missing dataset detected. Generating datasets ...")
            generate_datasets()
        except Exception as e:
            print(f"[!] Failed to generate datasets automatically: {e}")

    # 如果用户传入具体 problem_size，则只跑对应规模；否则跑全量
    if problem_size in sizes:
        targets = [t for t in targets if f"_{problem_size // 1000}k_" in t[0]]

    # 逐个数据集评测与输出
    all_excess = []
    for file_name, dataset_path in targets:
        if not os.path.isfile(dataset_path):
            print(f"[!] Dataset not found: {dataset_path}")
            continue

        dataset = pickle.load(open(dataset_path, 'rb'))
        avg_num_bins = -evaluate(dataset)
        l1_bound = dataset['l1_bound']
        excess = _print_result(file_name, avg_num_bins, l1_bound)
        all_excess.append(excess)

    # 汇总
    if all_excess:
        mean_excess_pct = 100 * float(np.mean(all_excess))
        print("\n[*] Summary over evaluated datasets:")
        # 对齐上方“Average (Excess %)”口径，输出总体平均超额百分比
        print(f"\tMean Excess: {mean_excess_pct:.6f}%")
    else:
        print("[!] No dataset was evaluated.")
