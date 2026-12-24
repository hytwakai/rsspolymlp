"""Base class for solving normal equations."""

from abc import ABC, abstractmethod

import numpy as np

from pypolymlp.core.dataset import DatasetList
from pypolymlp.core.params import PolymlpParams
from pypolymlp.mlp_dev.core.api_mlpdev import PolymlpDevCore
from pypolymlp.mlp_dev.core.dataclass import PolymlpDataMLP
from pypolymlp.mlp_dev.fit.solvers_standard import solver_ridge
from rsspolymlp.mlp_dev.block_LS.data_sequential import calc_xtx_xty


class PolymlpFitBase(ABC):
    """Base class for solving normal equations."""

    def __init__(
        self,
        params: PolymlpParams,
        train: DatasetList,
        verbose: bool = False,
    ):
        """Init method.

        Parameters
        ----------
        params: Parameters of polymlp.
        train: Training datasets.
        """
        self._params = params
        self._train = train
        self._verbose = verbose

        self._polymlp = PolymlpDevCore(params, verbose=verbose)

        self._best_model = None
        self._all_models = None

    @abstractmethod
    def fit(self):
        """Estimate polymlp coefficients."""
        pass

    @property
    def best_model(self):
        """Return best model."""
        return self._best_model

    @property
    def all_models(self):
        """Return all models."""
        return self._all_models


class PolymlpFitBlock(PolymlpFitBase):

    def __init__(
        self,
        params: PolymlpParams,
        train: DatasetList,
        test: DatasetList,
        coeff_batch: int = 5000,
        data_batch_ratio: float = 0.1,
        max_iteration: int = 10,
        verbose: bool = False,
    ):
        """Init method.

        Parameters
        ----------
        params: Parameters of polymlp.
        train: Training datasets.
        test: Test datasets.
        """
        super().__init__(params, train, verbose=verbose)

        self._coeff_batch = coeff_batch
        self._data_batch_ratio = data_batch_ratio
        self._max_iteration = max_iteration
        self._test = test
        self._verbose = verbose

    def fit(self):
        """Estimate MLP coefficients."""
        n_features = self._polymlp.n_features
        coefs = np.zeros(n_features)
        random_indices = np.random.permutation(n_features)
        n_batches = (n_features + self._coeff_batch - 1) // self._coeff_batch
        for i in range(self._max_iteration):
            batch_idx = i % n_batches
            start = batch_idx * self._coeff_batch
            end = min(start + self._coeff_batch, n_features)

            selected_coefs_idxs = sorted(random_indices[start:end])

            train_xy = calc_xtx_xty(
                self._polymlp.params,
                self._train,
                coefs,
                selected_coefs_idxs,
                self._data_batch_ratio,
                verbose=self._verbose,
            )
            coefs_sec = solver_ridge(
                xtx=train_xy.xtx,
                xty=train_xy.xty,
                alphas=self._params.solver_alphas,
                verbose=self._verbose,
            )

            rmse_train = self._polymlp.compute_rmse(
                coefs_sec, train_xy, check_singular=True
            )
            train_xy.clear_data()

            test_xy = calc_xtx_xty(
                self._polymlp.params,
                self._test,
                coefs,
                selected_coefs_idxs,
                self._data_batch_ratio,
                scales=train_xy.scales,
                min_energy=train_xy.min_energy,
                verbose=self._verbose,
            )
            rmse_test = self._polymlp.compute_rmse(coefs_sec, test_xy)
            test_xy.clear_data()

            if self._verbose:
                self._polymlp.print_model_selection_log(rmse_train, rmse_test)

            self._best_model = self._polymlp.get_best_model(
                coefs_sec,
                train_xy.scales,
                rmse_train,
                rmse_test,
                train_xy.cumulative_n_features,
            )
            self._all_models = self._polymlp.get_all_models(
                coefs_sec,
                train_xy.scales,
                rmse_train,
                rmse_test,
                train_xy.cumulative_n_features,
            )

            coefs[selected_coefs_idxs] = (
                self._best_model.coeffs / self._best_model.scales
            )

        self._best_model = PolymlpDataMLP(
            coeffs=coefs,
            scales=np.ones(len(coefs)),
            rmse_train=None,
            rmse_test=None,
            alpha=None,
            params=self._polymlp.params,
        )
        return self
