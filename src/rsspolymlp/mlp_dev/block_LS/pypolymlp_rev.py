import numpy as np

from pypolymlp.mlp_dev.errors.api_errors import compute_errors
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
        coefs: np.ndarray,
        selected_coefs_idxs: np.ndarray,
        data_batch_ratio: float = 0.1,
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
            coefs=coefs,
            selected_coefs_idxs=selected_coefs_idxs,
            data_batch_ratio=data_batch_ratio,
            verbose=self._verbose,
        )
        fit.fit()

        self._mlp_model = fit._mlp_model
        self._selected_train_data = fit._selected_train_data
        self._selected_test_data = fit._selected_test_data
        return self

    def estimate_error_block(
        self,
        file_path: str = "./",
    ):
        """Estimate prediction errors.

        Parameters
        ----------
        log_energy: Generate a log file containing DFT and MLP energy values.
        file_path: Path of output files.
        """
        train = []
        for data in self._train:
            sliced_datasets = []
            target_batches = sorted(
                self._selected_train_data[data.name],
                key=lambda x: x[0],
            )
            for begin, end in target_batches:
                sliced_data = data.slice_dft(begin, end)
                sliced_datasets.append(sliced_data)
            data = concatenate_datasets(sliced_datasets, data)
            train.append(data)

        test = []
        for data in self._test:
            sliced_datasets = []
            target_batches = sorted(
                self._selected_test_data[data.name],
                key=lambda x: x[0],
            )
            for begin, end in target_batches:
                sliced_data = data.slice_dft(begin, end)
                sliced_datasets.append(sliced_data)
            data = concatenate_datasets(sliced_datasets, data)
            test.append(data)

        if self._mlp_model is None:
            raise RuntimeError("Regression must be performed before estimating errors.")

        self._error_train, self._error_test = compute_errors(
            mlp=self._mlp_model,
            train=train,
            test=test,
            path_output=file_path,
            verbose=self._verbose,
        )
        self._mlp_model.error_train = self._error_train.errors
        self._mlp_model.error_test = self._error_test.errors
        return self


def concatenate_datasets(datasets, original_data):
    """Concatenate sliced Dataset objects."""

    if len(datasets) == 0:
        raise ValueError("No datasets to concatenate.")

    # Concatenate DatasetDFT objects
    dfts = [d.dft for d in datasets]
    first = dfts[0]

    structures = [st for d in dfts for st in d._structures]
    energies = np.concatenate([d._energies for d in dfts])
    forces = np.concatenate([d._forces for d in dfts])
    stresses = np.concatenate([d._stresses for d in dfts])
    volumes = np.concatenate([d._volumes for d in dfts])
    total_n_atoms = np.concatenate([d._total_n_atoms for d in dfts])
    files = [f for d in dfts for f in d._files]

    merged_dft = type(first)().assign(
        structures,
        energies,
        forces,
        stresses,
        volumes,
        total_n_atoms,
        first._elements,
        files,
        first._exist_force,
        first._exist_stress,
    )

    name = original_data._name
    merged_data = type(original_data)(
        dataset_type=original_data._dataset_type,
        files=name,
        include_force=original_data._include_force,
        include_stress=original_data._include_stress,
        weight=original_data._weight,
        name=name,
        dft=merged_dft,
        verbose=original_data._verbose,
    )

    return merged_data
