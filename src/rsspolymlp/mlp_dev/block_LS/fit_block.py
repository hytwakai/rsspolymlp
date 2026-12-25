"""Base class for solving normal equations."""

from abc import ABC, abstractmethod

import numpy as np

from pypolymlp.core.dataset import DatasetList
from pypolymlp.core.params import PolymlpParams
from pypolymlp.mlp_dev.core.api_mlpdev import PolymlpDevCore
from pypolymlp.mlp_dev.core.dataclass import PolymlpDataMLP
from pypolymlp.mlp_dev.core.features import compute_features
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
        coefs: np.ndarray,
        selected_coefs_idxs: np.ndarray,
        data_batch_ratio: float = 0.1,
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

        self._coefs = coefs
        self._selected_coefs_idxs = selected_coefs_idxs
        self._data_batch_ratio = data_batch_ratio
        self._test = test
        self._selected_train_data = None
        self._selected_test_data = None
        self._verbose = verbose

    def fit(self):
        """Estimate MLP coefficients."""
        train_xy, self._selected_train_data = calc_xtx_xty(
            self._polymlp.params,
            self._train,
            self._coefs,
            self._selected_coefs_idxs,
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

        test_xy, self._selected_test_data = calc_xtx_xty(
            self._polymlp.params,
            self._test,
            self._coefs,
            self._selected_coefs_idxs,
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

        self._coefs[self._selected_coefs_idxs] = (
            self._best_model.coeffs / self._best_model.scales
        )

        features = compute_features(
            self._polymlp.params, datasets=self._train[0].slice_dft(0, 1)
        )
        self._mlp_model = PolymlpDataMLP(
            coeffs=self._coefs,
            scales=np.ones(len(self._coefs)),
            rmse_train=rmse_train,
            rmse_test=rmse_test,
            alpha=self._best_model.alpha,
            params=self._polymlp.params,
            cumulative_n_features=features.cumulative_n_features,
        )
        return self
