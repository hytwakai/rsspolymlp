import argparse
import glob
import shutil
import signal
import time
from typing import Optional, Union

import numpy as np

from pypolymlp.api.pypolymlp_calc import PypolymlpCalc
from pypolymlp.calculator.properties import Properties
from pypolymlp.core.data_format import PolymlpStructure
from pypolymlp.core.params import PolymlpParams
from pypolymlp.core.parser_polymlp_params import ParamsParser
from pypolymlp.postproc.count_time import PolymlpCost


class PolymlpCostRev(PolymlpCost):
    """Class for estimating computational cost of polymlp."""

    def __init__(
        self,
        pot: Optional[Union[str, list[str]]] = None,
        params: Optional[PolymlpParams] = None,
        coeffs: Optional[list[np.ndarray]] = None,
        path_pot: Optional[Union[list, tuple, np.ndarray]] = None,
        poscar: Optional[str] = None,
        supercell_matrix: np.ndarray = np.array([4, 4, 4]),
        verbose: bool = False,
    ):
        """Init method."""
        self._pot = pot
        self._params = params
        self._coeffs = coeffs

        if path_pot is not None:
            if not isinstance(path_pot, (list, tuple, np.ndarray)):
                raise RuntimeError("Array-type paths required for path_pot.")
        self._path_pot = path_pot

        self._poscar = poscar
        self._supercell_matrix = supercell_matrix
        self._verbose = verbose

        if self._params is not None:
            self._elements = params.elements
            self._system = "-".join(self._elements)
        else:
            self._elements = self._parse_elements_from_pot()
        self._supercell = self._set_structure()

    def _run_single(self, pot: Union[str, list[str]], n_calc: int = 20):
        """Estimate computational cost for a single polymlp."""
        if self._verbose:
            print("Calculations have been started (openmp).")

        prop = Properties(pot=pot, params=self._params, coeffs=self._coeffs)

        n_atoms_sum = sum(self._supercell.n_atoms)
        n_calc2 = n_calc * 10
        structures = [self._supercell for i in range(n_calc2)]
        t3 = time.time()
        _, _, _ = prop.eval_multiple(structures)
        t4 = time.time()
        cost2 = (t4 - t3) * 1000 / n_atoms_sum / n_calc2

        if self._verbose:
            print("Total time (sec):", t4 - t3)
            print("Number of atoms:", n_atoms_sum)
            print("Number of steps:", n_calc2)
            print("Computational cost (msec/atom/step):", cost2)

        if self._verbose:
            print("Calculations have been started.")

        t1 = time.time()
        _ = [prop.eval(self._supercell, use_openmp=False) for i in range(n_calc)]
        t2 = time.time()
        cost1 = (t2 - t1) * 1000 / n_atoms_sum / n_calc

        if self._verbose:
            print("Total time (sec):", t2 - t1)
            print("Number of atoms:", n_atoms_sum)
            print("Number of steps:", n_calc)
            print("Computational cost (msec/atom/step):", cost1)

        return cost1, cost2


def make_polymlp_yaml(n_elements, input_path=None):
    # TODO: Hybrid models
    if input_path is None:
        param_path = glob.glob("./polymlp*.in")[0]
    else:
        param_path = input_path

    count = 1
    shutil.copy(param_path, "polymlp.input")
    with open("polymlp.input", "a") as f:
        print(f"n_type {n_elements}", file=f)
        if n_elements == 1:
            print("elements Al", file=f)
        elif n_elements == 2:
            print("elements Al Cu", file=f)
        elif n_elements == 3:
            print("elements Al Cu Ag", file=f)
        elif n_elements == 4:
            print("elements Al Cu Ag Au", file=f)

    polymlp = PypolymlpCalc(require_mlp=False)

    axis = np.array([[4, 0, 0], [0, 4, 0], [0, 0, 4]])
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ]
    ).T
    if n_elements == 1:
        n_atoms = np.array([4])
        types = np.array([0, 0, 0, 0])
        elements = ["Al", "Al", "Al", "Al"]
    elif n_elements == 2:
        n_atoms = np.array([2, 2])
        types = np.array([0, 0, 1, 1])
        elements = ["Al", "Al", "Cu", "Cu"]
    elif n_elements == 3:
        n_atoms = np.array([1, 1, 2])
        types = np.array([0, 1, 2, 2])
        elements = ["Al", "Cu", "Ag", "Ag"]
    elif n_elements == 4:
        n_atoms = np.array([1, 1, 1, 1])
        types = np.array([0, 1, 2, 3])
        elements = ["Al", "Cu", "Ag", "Au"]
    volume = np.linalg.det(axis)

    unitcell = PolymlpStructure(
        axis,
        positions,
        n_atoms,
        elements,
        types,
        volume,
    )
    polymlp.structures = unitcell

    polymlp.run_features(
        develop_infile="./polymlp.input",
        features_force=False,
        features_stress=False,
    )
    polymlp.save_features()

    feature = np.load("features.npy")

    parser = ParamsParser(
        "polymlp.input",
    )
    count += 1

    return parser, feature


if __name__ == "__main__":

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n_elements",
        type=int,
        default=1,
        help="",
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=None,
        help="Input file name",
    )
    args = parser.parse_args()

    parser, feature = make_polymlp_yaml(args.n_elements, args.input_path)
    print("Number of features:", feature.shape[1])
    PolymlpCostRev(
        params=parser._params,
        coeffs=np.random.rand(feature.shape[1]),
        verbose=True,
    ).run(n_calc=10)
