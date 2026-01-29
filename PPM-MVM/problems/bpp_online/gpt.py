import numpy as np
import random
import math
import scipy
import torch


def priority_v2(item: float, bins_remain_cap: np.ndarray, epsilon=0.08180819179367305, weight_high=1.8205813387772856,
                weight_low=0.10143105234409075, weight_threshold=0.5391144328037708) -> np.ndarray:
    """
    Improved priority function for Online BPP that incorporates dynamic weights,
    contextual adaptability, and robust normalization for optimal bin selection.
    """

    bins_remain_cap = np.maximum(bins_remain_cap, epsilon)  # Avoid division by zero
    potential_capacities = bins_remain_cap - item  # Calculate potential capacities after placing the item
    valid_bins = potential_capacities >= 0  # Identify bins that can accommodate the item

    mean_bin_capacity = np.mean(bins_remain_cap)
    weights = np.where(bins_remain_cap < mean_bin_capacity * weight_threshold, weight_high, weight_low)

    # Historical utilization score: estimate based on 'virtual historical' data
    packed_items_count = np.random.randint(1, 10, size=bins_remain_cap.shape)
    historical_utilization = packed_items_count / (bins_remain_cap + epsilon)

    # Fit score indicating how well the item fits in the bins (higher is better)
    fit_scores = np.where(valid_bins, potential_capacities / bins_remain_cap, 0)

    # Calculate a responsiveness factor favoring bins with lower historical utilization
    responsiveness_factor = 1 / (1 + historical_utilization)

    # Combine scores: prioritize based on fit and historical data while applying weights
    combined_scores = fit_scores * weights * responsiveness_factor

    # Robust normalization: enhancing clarity by avoiding negative values
    max_score = np.max(combined_scores)
    min_score = np.min(combined_scores)

    # Shift and scale scores to [0, 1]
    normalized_priorities = (combined_scores - min_score) / (max_score - min_score + epsilon)

    return -normalized_priorities  # Invert to select bins with higher scores