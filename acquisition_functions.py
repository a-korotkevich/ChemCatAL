import random
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import rankdata
from scipy.stats import norm
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

def _to_numpy(x):
    """Convert tensor-like objects (e.g. torch tensors) to NumPy; leave others unchanged."""
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return x.cpu().detach().numpy()
    return x


def pick_most_frequent_random_tie(lst):
    # counts = Counter(lst)
    max_count = max(counts.values())

    # all elements with highest frequency
    top_candidates = [item for item, cnt in counts.items() if cnt == max_count]

    # pick one at random
    return random.choice(top_candidates)

def top_k_frequent(lst, k):
    return [x for x, _ in Counter(lst).most_common(k)]


def k_most_frequent_random_ties(lst, k):
    # if seed is not None:
    #     random.seed(seed)

    freq = Counter(lst)

    # Sort by frequency
    items = sorted(freq.items(), key=lambda x: x[1], reverse=True)

    # If there are fewer than k unique elements
    if len(items) <= k:
        return [x for x, _ in items]

    # Find the k-th frequency (cutoff)
    kth_freq = items[k-1][1]

    # Elements strictly above cutoff - definitely included
    guaranteed = [x for x, c in items if c > kth_freq]

    # Candidates tied at cutoff
    tied = [x for x, c in items if c == kth_freq]

    # We need to fill remaining slots
    remaining = k - len(guaranteed)

    # Randomly pick from tied items
    chosen_from_ties = random.sample(tied, remaining)

    return guaranteed + chosen_from_ties


def get_scores(x,
                bounds,
                sigma_scaler=1,
                mu=None,
                sigma=None):

    x = _to_numpy(x)

    if mu == None:
        mu = np.abs(bounds[0] - bounds[1])/2 + bounds[0]
    if sigma == None:
        sigma = sigma_scaler*(np.abs(mu-bounds[0]))

    # print(f'Mu = {mu}')
    # print(f'Sigma = {sigma}')

    proba = np.exp(-(x-mu)**2/(2*sigma**2))

    return proba

def find_topk_dist_scores(x, 
                          bounds,
                          k=10,
                          proba=False,
                          sigma_scaler=1,
                          mu=None,
                          sigma=None):
    
    if proba == False:
        scores = get_scores(x, bounds, sigma_scaler, mu, sigma)
    
    else:
        scores=x

    idxs = np.argpartition(scores, -k)[-k:]
    # sorted_idxs = idxs[np.argsort(scores[idxs])[::-1]]
    # print(f'Sampling from top {k} samples')
    # topk_scores= scores[sorted_idxs]
    # topk_preds = x[sorted_idxs]
    # print(f'Top k scores {topk_scores}')
    # print(f'Top k preds {topk_preds}')

    return [int(idx) for idx in idxs]

def get_norm_cdf_scores(x,
                    bounds,
                    inverse=False,
                    sigma_scaler=1,
                    mu=None,
                    sigma=None):
    
    x = _to_numpy(x)
    
    if mu == None:
        mu = np.abs(bounds[0] - bounds[1])/2 + bounds[0]
    if sigma == None:
        sigma = sigma_scaler*(np.abs(mu-bounds[0]))

    print(f'Mu = {mu}')
    print(f'Sigma = {sigma}')
    
    if inverse:
        print('Computing scores increasing at low values')
        scores = 1-norm.cdf(x, loc=mu, scale=sigma)
    else:
        print('Computing scores increasing at high values')
        scores = norm.cdf(x, loc=mu, scale=sigma)
    
    return scores

def find_max_min(x, mode, k):
    
    '''
    Find indices of top k largest or smallest elements of an array

    Parameters
    __________
    x np.array- or torch.Tensor 1D array/torch.Tensor of predictions
    mode str 'maximum' or 'minimum' - what are we looking for
    k int top how many elements are we searching

    Return
    ______
    idxs list indices of top k elements of an array
    '''

    x = _to_numpy(x)

    if mode == 'maximum':
        idxs = np.argpartition(x, -k)[-k:]
        print(f'Sampling from top {k} largest values')
    
    elif mode == 'minimum':
        idxs = np.argpartition(x, k)[:k]
        print(f'Sampling from top {k} smallest values')

    return [int(idx) for idx in idxs]

def to_percentiles(v, method="average", kind="strict"):
    """
    Convert a 1D vector to percentile scores.

    Parameters
    ----------
    v : array-like
        Input vector.
    method : str
        How to handle ties in ranking.
        Options are the same as scipy.stats.rankdata:
        "average", "min", "max", "dense", "ordinal"
    kind : str
        Percentile convention:
        - "weak"  : fraction of values <= v_i
        - "strict": fraction of values <  v_i
        - "mean"  : average of strict and weak

    Returns
    -------
    p : np.ndarray
        Percentile scores in [0, 1].
    """
    v = np.asarray(v)
    n = len(v)

    if kind == "weak":
        r = rankdata(v, method=method)
        p = r / n

    elif kind == "strict":
        r = rankdata(v, method="min")
        p = (r - 1) / n

    elif kind == "mean":
        r_min = rankdata(v, method="min")
        r_max = rankdata(v, method="max")
        p = ((r_min - 1) + r_max) / (2 * n)

    else:
        raise ValueError("kind must be 'weak', 'strict', or 'mean'")

    return p


def find_proba_in_bounds(y_mean_pred,
                        y_std_pred,
                        bounds,
                        eps=1E-12):

    """
    Probability that each normally distributed GP prediction lies within [lower_bound, upper_bound].

    Parameters
    ----------
    y_mean : array-like, shape (n_samples,)
        Predicted means from the GPR model.

    y_std : array-like, shape (n_samples,)
        Predicted standard deviations from the GPR model.

    bounds : float
        Lowe and upper target bounds.

    eps : float, default=1e-12
        Small value to avoid division by zero.

    Returns
    -------
    acquisition : np.ndarray, shape (n_samples,)
        Probability of being inside the target range for each candidate.
    """
    y_mean_pred = np.asarray(y_mean_pred, dtype=float)
    y_std_pred = np.asarray(y_std_pred, dtype=float)
    
    lower_bound, upper_bound = bounds[0], bounds[1]

    if lower_bound >= upper_bound:
        raise ValueError("lower_bound must be smaller than upper_bound.")

    y_std_safe = np.maximum(y_std_pred, eps)

    z_upper = (upper_bound - y_mean_pred) / y_std_safe
    z_lower = (lower_bound - y_mean_pred) / y_std_safe

    acquisition = norm.cdf(z_upper) - norm.cdf(z_lower)

    return acquisition



def fill_batch_from_fronts(objectives, batch_size, threshold_0, threshold_1):
    objectives = np.asarray(objectives, dtype=float)

    if batch_size <= 0:
        return []

    feasible_mask = (
        (objectives[:, 0] <= threshold_0) &
        (objectives[:, 1] <= threshold_1)
    )

    feasible_idxs = np.flatnonzero(feasible_mask)
    infeasible_idxs = np.flatnonzero(~feasible_mask)

    batch = []

    # First: fill from Pareto fronts among feasible candidates
    if len(feasible_idxs) > 0:
        feasible_fronts = NonDominatedSorting().do(
            objectives[feasible_idxs],
            n_stop_if_ranked=min(batch_size, len(feasible_idxs))
        )

        for front in feasible_fronts:
            original_idxs = feasible_idxs[front]
            remaining = batch_size - len(batch)
            batch.extend(original_idxs[:remaining])

            if len(batch) >= batch_size:
                return list(map(int, batch))

    # Fallback: fill remaining slots with candidates having
    # the lowest values of objectives[:, 0]
    #OR FILL WITH RANDOM SAMPLES

    remaining = batch_size - len(batch)
    if remaining > 0 and len(infeasible_idxs) > 0:
        print(f'Filling {remaining} elements with fallback')
        # best_infeasible = infeasible_idxs[
        #     np.argsort(objectives[infeasible_idxs, 0])
        # ]
        
        # batch.extend(best_infeasible[:remaining])
        batch.extend(np.random.choice(infeasible_idxs, size=remaining, replace=False))

    return list(map(int, batch))