"""
Class for geometry optimization with symmetric constraint.
Copyright (c) 2026, pypolymlp, Atsuto Seko
Copyright (c) 2026, rsspolymlp, Hayato Wakai
"""

from typing import Optional

import numpy as np

from pypolymlp.calculator.properties import Properties
from pypolymlp.calculator.utils.opt_geometry_utils import BasisSetGO
from pypolymlp.core.data_format import PolymlpStructure
from pypolymlp.core.units import EVtoGPa
from pypolymlp.utils.structure_core_utils import refine_positions
from pypolymlp.utils.vasp_utils import write_poscar_file
from rsspolymlp.common.minimize.bfgs import minimize_bfgs


class ModifiedBasisSetGO(BasisSetGO):

    def positions(self, x: np.ndarray):
        """Convert coeffs. to fractional coordinates."""
        if self._basis_f is None:
            return self._f0

        df = (self._basis_f @ x).reshape(-1, 3).T
        df = np.linalg.inv(self._a0) @ df
        return refine_positions(positions=self._f0 + df)


class GeometryOptimization:
    """Class for geometry optimization."""

    def __init__(
        self,
        cell: PolymlpStructure,
        properties: Properties,
        relax_cell: bool = False,
        relax_volume: bool = False,
        relax_positions: bool = True,
        with_sym: bool = True,
        selective_dynamics_cell: Optional[np.ndarray] = None,
        selective_dynamics_positions: Optional[np.ndarray] = None,
        pressure: float = 0.0,
        use_sscha: bool = False,
        verbose: bool = False,
    ):
        """Init method.

        Parameters
        ----------
        cell: Initial structure.
        properties: Properties instance.
        relax_cell: Optimize cell shape.
        relax_volume: Optimize volume.
        relax_positions: Optimize atomic positions.
        with_sym: Consider symmetric properties.
        selective_dynamics_cell: Selective dynamics for cell.
                                (3, 3) array with bool elements.
        selective_dynamics_positions: Selective dynamics for positions.
                                (3, N) array with bool elements.
        pressure: Pressure in GPa.
        """
        self._prop = properties
        self._use_sscha = use_sscha
        self._verbose = verbose
        self._structure = None
        self._pressure = pressure

        self._basis = ModifiedBasisSetGO(
            cell=cell,
            elements=self._prop.elements,
            relax_cell=relax_cell,
            relax_volume=relax_volume,
            relax_positions=relax_positions,
            with_sym=with_sym,
            selective_dynamics_cell=selective_dynamics_cell,
            selective_dynamics_positions=selective_dynamics_positions,
            verbose=verbose,
        )
        self._basis_f = self._basis.basis_f
        self._basis_a = self._basis.basis_a
        self.structure = self._basis.init_structure

        self._n_atom = len(self._structure.elements)
        self._x0 = self._basis.init_coeffs
        self._basis_size = self._basis.basis_size
        self._basis_size_f = self._basis.basis_size_f
        self._v0 = self._basis._v0

        self._energy = None
        self._force = None
        self._stress = None
        self._res = None

        if verbose:
            e0, _, _ = self._prop.eval(self._structure)
            h0 = e0 + self._pressure * self._structure.volume / EVtoGPa
            print("---------------------------", flush=True)
            print("Initial structure", flush=True)
            self.print_structure()
            print("Energy (Initial structure):", e0, flush=True)
            print("E + PV (Initial structure):", h0, flush=True)
            print("---------------------------", flush=True)

    def _function(self, x: np.ndarray, args=None):
        """Target function when performing cell optimization."""
        self.structure = self._basis.structure(x)
        self._energy, self._force, self._stress = self._prop.eval(self._structure)

        volume = self._structure.volume
        if self._energy < -1e3 * self._n_atom or abs(volume) / self._n_atom > 1000:
            print("Energy =", self._energy, flush=True)
            print("Axis :", flush=True)
            print(self._structure.axis.T, flush=True)
            raise RuntimeError("Failed: Huge negative energy value or huge volume.")

        self._energy += self._pressure * volume / EVtoGPa

        if self._use_sscha:
            _, res_f = self._derivatives_by_cart()
            if self._basis_a is not None:
                _, res_s = self._derivatives_by_axis()

            if res_f.size > 0:
                print("Residuals (force):", res_f, flush=True)
                self.max_residual = np.max(np.abs(np.concatenate([res_f, res_s])))
            else:
                self.max_residual = np.max(np.abs(res_s))
            print("Residuals (stress):", res_s, flush=True)
            if self.max_residual < self._gtol:
                print(
                    "< Convergence of geometry optimization is achieved >", flush=True
                )
                print(
                    "-------- geometry optimization runs finished --------", flush=True
                )
                print("Current function value (True):", self._energy)
                print(
                    "WARNING: Energy value is reduced by 10 to finish the optimization."
                )
                self._energy -= 10

        return self._energy

    def _jac_fix_cell(self, args=None):
        """Target Jacobian function when performing no cell optimization."""
        derivatives, _ = self._derivatives_by_cart()
        return derivatives

    def _jac_relax_cell(self, args=None):
        """Target Jacobian function when performing cell optimization."""
        derivatives = np.zeros(self._basis_size)
        partition1 = self._basis_size_f
        if self._basis_f is not None:
            derivatives[:partition1], _ = self._derivatives_by_cart()
        derivatives[partition1:], _ = self._derivatives_by_axis()
        return derivatives

    def _derivatives_by_cart(self):
        """Compute derivatives with respect to cartesian coordinates."""
        derivatives_f = -self._force.T
        sym_derivatives_f = self._basis_f.T @ derivatives_f.reshape(-1)
        return sym_derivatives_f, derivatives_f

    def _derivatives_by_axis(self):
        """Compute derivatives with respect to axis elements.

        PV @ axis_inv.T is exactly the same as the derivatives of PV term
        with respect to axis components.

        Under the constraint of a fixed cell shape, the mean normal stress
        serves as an approximation to the derivative of the enthalpy
        with respect to volume.

        The order of derivatives_s: ax, bx, cx, ay, by, cy, az, bz, cz.
        """
        pv = self._pressure * self._structure.volume / EVtoGPa
        sigma = [
            [self._stress[0] - pv, self._stress[3], self._stress[5]],
            [self._stress[3], self._stress[1] - pv, self._stress[4]],
            [self._stress[5], self._stress[4], self._stress[2] - pv],
        ]
        derivatives_s = -np.array(sigma) @ self._structure.axis_inv.T
        sym_derivatives_s = self._basis_a.T @ derivatives_s.reshape(-1)
        return sym_derivatives_s, derivatives_s

    def _fun_volume(self, x: np.ndarray):
        """Function to return volume."""
        self.structure = self._basis.structure(x)
        return self._structure.volume

    def run(
        self,
        gtol: float = 1e-4,
        maxiter: int = 1000,
        c1: float = 0.1,
        amax: float = 0.1,
    ):
        """Run geometry optimization.

        Parameters
        ----------
        gtol: Tolerance for gradients.
        maxiter: Maximum iteration in scipy optimization.
        c1: c1 parameter in scipy optimization.
        c2: c2 parameter in scipy optimization.
        """
        if self._basis._relax_cell and not self._basis._relax_volume:
            raise ValueError(
                "Cell relaxation requires volume relaxation to be enabled."
            )

        fun = self._function
        if self._basis_a is None:
            jac = self._jac_fix_cell
        else:
            jac = self._jac_relax_cell

        self._gtol = gtol
        self._res = minimize_bfgs(
            fun,
            self._x0,
            jac=jac,
            gtol=self._gtol,
            maxiter=maxiter,
            c1=c1,
            amax=amax,
            disp=self._verbose,
        )

        self._x0 = self._res.x
        return self

    @property
    def structure(self):
        """Return structure."""
        return self._structure

    @structure.setter
    def structure(self, st: PolymlpStructure):
        """Setter of structure."""
        self._structure = st
        self._structure.axis_inv = np.linalg.inv(self._structure.axis)
        self._structure.volume = np.linalg.det(self._structure.axis)

    @property
    def energy(self):
        """Return energy (enthalpy) at final iteration."""
        return self._res.fun

    @property
    def enthalpy(self):
        """Return enthalpy (energy) at final iteration."""
        return self._res.fun

    @property
    def n_iter(self):
        """Return number of iterations."""
        return self._res.nit

    @property
    def success(self):
        """Return whether optimization is successful or not."""
        if self._res is None:
            return False
        return self._res.success

    @property
    def residual_forces(self):
        """Return residual forces and stresses represented in basis sets."""
        if self._basis_a is None:
            return -self._res.jac

        partition1 = self._basis_size_f
        residual_f = -self._res.jac[:partition1]
        residual_s = -self._res.jac[partition1:]
        return residual_f, residual_s

    def print_residuals(self):
        """Print force and stress residuals."""
        print("Residuals (force, eV/ang):", flush=True)
        print(self._force.T, flush=True)
        if self._basis_a is None:
            print("Gradients (force):", flush=True)
            print(self.residual_forces.T, flush=True)
            return self

        print("Residuals (stress, eV/cell):", flush=True)
        print(self._stress)
        res_f, res_s = self.residual_forces
        print("Gradients (force):", flush=True)
        print(res_f.T, flush=True)
        print("Gradients (stress):", flush=True)
        print(res_s, flush=True)
        return self

    def print_structure(self):
        """Print structure."""
        structure = self.structure
        np.set_printoptions(suppress=True)
        print("Axis basis vectors:", flush=True)
        for a in structure.axis.T:
            print("-", list(a), flush=True)
        print("Fractional coordinates:", flush=True)
        for p, e in zip(structure.positions.T, structure.elements):
            print("-", e, list(p), flush=True)
        return self

    def write_poscar(self, filename: str = "POSCAR_eqm"):
        """Save structure to a POSCAR file."""
        write_poscar_file(self._structure, filename=filename)
