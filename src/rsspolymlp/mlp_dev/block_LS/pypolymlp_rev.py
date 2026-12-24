from typing import Optional

import numpy as np

from pypolymlp.mlp_dev.pypolymlp import Pypolymlp
from rsspolymlp.mlp_dev.block_LS.fit_block import PolymlpFitBlock


class PypolymlpRev(Pypolymlp):
    def __init__(self, verbose: bool = False):
        """Init method."""
        self._verbose = verbose
        self._params = None
        self._train = None
        self._test = None

        self._mlp_model = None
        self._mlp_all_models = None
        self._learning_log = None
        self._error_train = None
        self._error_test = None

        self._train_xy = None

        np.set_printoptions(legacy="1.21")

    def fit_block(
        self,
    ):
        """Estimate MLP coefficients without computing entire X.

        Parameters
        ----------
        use_full_x: Calculate the entire X matrix. Available only for use_cv = False.
        """
        self._is_params_none()
        self._is_data_none()
        fit = PolymlpFitBlock(
            params=self._params,
            train=self._train,
            test=self._test,
            verbose=self._verbose,
        )
        fit.fit()
        self._mlp_model = fit.best_model

        return self
