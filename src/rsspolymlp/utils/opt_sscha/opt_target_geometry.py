from typing import Optional

import numpy as np

from pypolymlp.calculator.properties import Properties
from pypolymlp.core.data_format import PolymlpStructure
from rsspolymlp.common.opt_geometry import GeometryOptimization
from rsspolymlp.common.opt_geometry_utils import ProjectionMatrixGO


class TargetGeometryOptimization(GeometryOptimization):

    def __init__(
        self,
        cell: PolymlpStructure,
        properties: Properties,
        target_forces: np.ndarray,
        target_stress: np.ndarray,
        selective_dynamics_cell: Optional[np.ndarray] = None,
        selective_dynamics_positions: Optional[np.ndarray] = None,
        fd_step: float = 1e-5,
        verbose: bool = False,
    ):
        """Init method.

        Parameters
        ----------
        cell: Initial structure.
        properties: Properties instance.
        target_forces: Target atomic forces in eV/angstrom.
                       shape=(3, n_atom).
        target_stress: Target virial stress tensor in eV/unitcell.
                       shape=(6) for xx, yy, zz, xy, yz, zx.
        selective_dynamics_cell: Selective dynamics for cell.
                                (3, 3) array with bool elements.
        selective_dynamics_positions: Selective dynamics for positions.
                                (3, N) array with bool elements.
        """
        self._prop = properties
        self._verbose = verbose
        self._structure = None
        self._target_forces = np.array(target_forces, dtype=float)
        self._target_stress = np.array(target_stress, dtype=float)

        self._proj = ProjectionMatrixGO(
            cell=cell,
            elements=self._prop.elements,
            relax_cell=True,
            relax_positions=True,
            with_sym=True,
            selective_dynamics_cell=selective_dynamics_cell,
            selective_dynamics_positions=selective_dynamics_positions,
            verbose=verbose,
        )
        self._proj_f = self._proj.proj_f
        self._proj_a = self._proj.proj_a
        self.structure = self._proj.init_structure

        self._n_atom = len(self._structure.elements)
        self._x0 = self._proj.init_coeffs
        self._proj_size = self._proj.proj_size
        self._proj_size_f = self._proj.proj_size_f

        self._energy = None
        self._force = None
        self._stress = None
        self._res = None
        self._fd_step = fd_step
        self._x = self._x0.copy()
        self._n_function = 0

        if verbose:
            e0, _, _ = self._prop.eval(self._structure)
            print("---------------------------", flush=True)
            print("Initial structure", flush=True)
            self.print_structure()
            print("Energy (Initial structure):", e0, flush=True)
            print("---------------------------", flush=True)

    def _function(self, x: np.ndarray, args=None):
        """Target function when performing cell optimization."""
        self.structure = self._proj.structure(x)
        self._energy, self._force, self._stress = self._prop.eval(self._structure)
        self._n_function += 1

        self._residual = np.concatenate(
            [
                (self._force - self._target_forces).ravel(),
                (self._stress - self._target_stress).ravel(),
            ]
        )
        self._objective = 0.5 * np.dot(self._residual, self._residual)

        if (
            self._energy < -1e3 * self._n_atom
            or abs(self._structure.volume) / self._n_atom > 1000
        ):
            print("Energy =", self._energy, flush=True)
            print("Axis :", flush=True)
            print(self._structure.axis.T, flush=True)
            raise RuntimeError("Failed: Huge negative energy value or huge volume.")

        return self._objective

    def _jac_fix_cell(self, x=None):
        """Gradient when cell is fixed."""
        return self._numerical_gradient(x)

    def _jac_relax_cell(self, x=None):
        """Gradient when cell is relaxed."""
        return self._numerical_gradient(x)

    def _numerical_gradient(self, x=None):
        """Calculate gradient using numerical residual Jacobian.

        gradient = J.T @ residual
        """

        x0 = self._x.copy() if x is None else np.asarray(x, dtype=float).copy()

        # Ensure that residual corresponds to x0.
        if not np.array_equal(x0, self._x):
            self._function(x0)

        residual0 = self._residual.copy()
        gradient = np.zeros_like(x0)

        # Numerical differentiation of residual vector.
        try:
            for i in range(x0.size):
                dx = np.zeros_like(x0)

                h = self._fd_step * max(1.0, abs(x0[i]))
                dx[i] = h

                # Positive displacement
                self._function(x0 + dx)
                residual_plus = self._residual.copy()

                # Negative displacement
                self._function(x0 - dx)
                residual_minus = self._residual.copy()

                # i-th column of residual Jacobian
                jacobian_column = (residual_plus - residual_minus) / (2.0 * h)

                # J.T @ residual
                gradient[i] = np.dot(jacobian_column, residual0)

        finally:
            # Restore the original structure and properties.
            self._function(x0)

        # Apply symmetry and selective-dynamics projectors.
        partition1 = self._proj_size_f

        if self._proj_f is not None:
            gradient[:partition1] = self._proj_f @ gradient[:partition1]

        if self._proj_a is not None:
            gradient[partition1:] = self._proj_a @ gradient[partition1:]

        return gradient
