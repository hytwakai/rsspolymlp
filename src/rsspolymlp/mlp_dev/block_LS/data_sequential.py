"""Functions for computing X.T @ X and X.T @ y sequentially."""

from typing import Optional

import numpy as np

from pypolymlp.core.dataset import Dataset, DatasetList
from pypolymlp.core.params import PolymlpParams
from pypolymlp.mlp_dev.core.data_utils import PolymlpDataXY
from pypolymlp.mlp_dev.core.features import compute_features
from pypolymlp.mlp_dev.core.features_attr import get_num_features
from pypolymlp.mlp_dev.core.utils import collect_observations
from pypolymlp.mlp_dev.core.utils_scales import compute_scales
from pypolymlp.mlp_dev.core.utils_sequential import (
    estimate_peak_memory,
    sum_array,
    sum_xtx,
    symmetrize_xtx,
)
from pypolymlp.mlp_dev.core.utils_weights import apply_weights


def _get_batch_slice(n_data: int, batch_size: int) -> tuple[list[int], list[int]]:
    begin_batch = list(range(0, n_data, batch_size))
    end_batch = begin_batch[1:] + [n_data]
    if len(begin_batch) > 1:
        if (end_batch[-1] - begin_batch[-1]) < max(1, batch_size // 5):
            end_batch[-2] = n_data
            begin_batch.pop()
            end_batch.pop()
    return begin_batch, end_batch


def calc_xtx_xty(
    params: PolymlpParams,
    datasets: DatasetList,
    coefs: np.ndarray,
    selected_coefs_idxs: np.ndarray,
    data_batch_ratio: int,
    scales: Optional[np.ndarray] = None,
    min_energy: Optional[np.ndarray] = None,
    n_features_threshold: int = 50000,
    scale_threshold: float = 1e-10,
    verbose: bool = False,
):
    """Compute X.T @ X and X.T @ y."""
    n_features = get_num_features(params)

    data_xy = PolymlpDataXY()
    selected_data = {}
    for data in datasets:
        if verbose:
            print("----- Dataset:", data.name, "-----", flush=True)
        data.sort_dft()
        n_str = len(data.structures)
        batch_size_max = max(1, int(n_str * data_batch_ratio))
        _batch_size = min(batch_size_max, 40)
        begin_batch, end_batch = _get_batch_slice(n_str, _batch_size)

        n_batch = 0
        _iter = 0
        random_indices = np.random.permutation(len(begin_batch))
        while batch_size_max > n_batch:
            i_batch = random_indices[_iter]
            begin, end = begin_batch[i_batch], end_batch[i_batch]
            selected_data.setdefault(data.name, []).append([begin, end])
            if verbose:
                print(f"Structures: {begin} - {end}", flush=True)

            sliced_data = data.slice_dft(begin, end)
            data_xy = _compute_products_single_batch(
                data_xy,
                coefs,
                selected_coefs_idxs,
                params,
                sliced_data,
                scales=scales,
                min_energy=min_energy,
                n_features_threshold=n_features_threshold,
            )
            n_batch += end - begin
            _iter += 1

    if n_features > n_features_threshold:
        data_xy.xtx = symmetrize_xtx(data_xy.xtx)

    n_data = sum([len(d.energies) for d in datasets])
    scales, zero_ids = compute_scales(
        scales,
        data_xy.xe_sum,
        data_xy.xe_sq_sum,
        n_data,
        include_force=datasets.include_force,
        threshold=scale_threshold,
    )
    data_xy.xtx[zero_ids] = 0.0
    data_xy.xtx[:, zero_ids] = 0.0
    data_xy.xty[zero_ids] = 0.0

    data_xy.xtx /= scales[:, np.newaxis]
    data_xy.xtx /= scales[np.newaxis, :]
    data_xy.xty /= scales
    data_xy.scales = scales
    data_xy.min_energy = min_energy

    return data_xy, selected_data


def _compute_products_single_batch(
    data_xy: PolymlpDataXY,
    coefs: np.ndarray,
    selected_coefs_idxs: np.ndarray,
    params: PolymlpParams,
    dataset_sliced: Dataset,
    scales: Optional[np.ndarray] = None,
    min_energy: Optional[float] = None,
    n_features_threshold: int = 50000,
    verbose: bool = False,
):
    """Compute X.T @ X and X.T @ y for a single batch."""
    use_auto_weight = params.use_auto_weight
    weight_force = params.weight_force
    weight_stress = params.weight_stress

    features = compute_features(params, datasets=dataset_sliced, verbose=verbose)
    x = features.x
    n_data, n_features = x.shape

    x_sec = x[:, selected_coefs_idxs]
    mask = np.ones(n_features, dtype=bool)
    mask[selected_coefs_idxs] = False
    x_other = x[:, mask]
    coefs_other = coefs[mask]

    first_indices = features.first_indices[0]
    n_data, n_features = x_sec.shape

    if verbose:
        peak = estimate_peak_memory(
            n_data,
            n_features,
            n_features_threshold,
            use_gradient=params.solver_use_gradient,
        )
        prefix = " Estimated peak memory allocation (X.T @ X, X):"
        print(prefix, np.round(peak, 2), "(GB)", flush=True)

    if scales is None:
        ne, _, _ = features.n_data
        xe = x_sec[:ne]
        data_xy.xe_sum = sum_array(data_xy.xe_sum, np.sum(xe, axis=0))
        data_xy.xe_sq_sum = sum_array(data_xy.xe_sq_sum, np.sum(np.square(xe), axis=0))

    y = collect_observations(dataset_sliced, n_data, first_indices)

    y -= x_other @ coefs_other

    x_sec, y, w = apply_weights(
        x_sec,
        y,
        dataset=dataset_sliced,
        first_indices=first_indices,
        use_auto_weight=use_auto_weight,
        weight_force=weight_force,
        weight_stress=weight_stress,
        min_e=min_energy,
    )

    data_xy.xtx = sum_xtx(
        data_xy.xtx,
        x_sec,
        n_features_threshold=n_features_threshold,
        verbose=verbose,
    )
    data_xy.xty = sum_array(data_xy.xty, x_sec.T @ y)
    data_xy.y_sq_norm += y @ y
    data_xy.weights = w
    data_xy.total_n_data += n_data
    data_xy.cumulative_n_features = features.cumulative_n_features

    return data_xy
