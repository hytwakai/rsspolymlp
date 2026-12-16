from typing import Optional

import numpy as np

from pypolymlp.calculator.properties import Properties
from pypolymlp.calculator.sscha.api_properties import PropertiesSSCHA
from pypolymlp.calculator.sscha.sscha_core import SSCHACore
from pypolymlp.calculator.sscha.sscha_params import SSCHAParams
from pypolymlp.core.data_format import PolymlpStructure
from pypolymlp.core.units import EVtoKJmol


class SimpleSSCHACore(SSCHACore):

    def __init__(
        self,
        sscha_params: SSCHAParams,
        verbose: bool = False,
    ):
        """Init method.

        Parameters
        ----------
        sscha_params: Parameters for SSCHA and structures in SSCHAParams.
        verbose: Verbose mode.
        """
        self.__dict__.update(sscha_params.__dict__)
        self._prop = Properties(sscha_params._pot)
        self._verbose = verbose
        self._sscha_params = sscha_params

        self._n_coeffs = None
        self._fc2 = None
        self._data_current = None
        self._sscha_log = []

        if self._verbose:
            self._sscha_params.print_unitcell()
            self._sscha_params.print_params()

        self._null_space_basis_sup = None
        self._penalty = None

        self._supercell, self._phonopy = self._set_supercell_and_phonopy()
        self._symfc = self._set_symfc()
        self._set_num_samples()
        self._ph_real, self._ph_recip = self._set_harmonic_calculators()

    def fc2_optimization(
        self,
        n_samples: Optional[int] = None,
        init_fc2: Optional[np.ndarray] = None,
        initialize_history: bool = True,
        final_run: bool = False,
        max_sample_attempts: int = 5,
        max_n_samples: int = 10**6,
    ):
        """Run SSCHA iterations with an adaptive number of sample structures.

        If the SSCHA calculation does not converge, the number of sample
        structures is doubled and the calculation is repeated.

        Parameters
        ----------
        temp : float
            Temperature (K).
        n_samples : int
            Initial number of sample structures.
        max_iter : int
            Maximum number of SSCHA iterations for each attempt.
        initialize_history : bool
            Whether to initialize the history logs.
        final_run : bool
            Whether to perform the final SSCHA run after convergence.
        max_sample_attempts : int
            Maximum number of attempts with increasing sample sizes.
        max_n_samples : int
            Maximum allowed number of sample structures.

        Returns
        -------
        self
            SSCHA optimization object. Convergence status is stored in
            self._data_current.converge.
        """
        if init_fc2 is not None:
            self.set_initial_force_constants(fc2=init_fc2)
        elif self._fc2 is None:
            self.set_initial_force_constants()

        if n_samples is None:
            n_samples, _ = self._sscha_params.set_n_samples()

        if initialize_history:
            self._sscha_log = []

        # Retry the SSCHA calculation with an increasing number of samples.
        for sample_attempt in range(max_sample_attempts):

            n_iter, delta = 1, 1e10
            count_many_imaginary = 0

            # Perform SSCHA iterations until convergence or the iteration limit.
            while n_iter <= self._sscha_params.max_iter and delta > self._tol:
                if self._verbose:
                    self._print_separator(n_iter)
                    if n_samples > 10000:
                        print("Number of samples:", n_samples, flush=True)

                self._fc2 = self._single_iter(
                    temp=self._sscha_params.temp,
                    n_samples=n_samples,
                )
                delta = self._data_current.delta
                n_iter += 1

                if self._verbose:
                    self._print_progress()

                if self._ph_real.exist_many_imaginary_modes(tol_ratio=0.2):
                    if self._null_space_basis is not None:
                        break
                    count_many_imaginary += 1

                if count_many_imaginary >= 5:
                    if self._verbose:
                        print(
                            "Stop SSCHA iteration due to the existence",
                            " of many imaginary modes.",
                            flush=True,
                        )
                    break

            converge = delta < self._tol

            self._data_current.converge = converge
            self._data_current.delta = delta
            self._data_current.imaginary = self._ph_recip.is_imaginary

            if converge:
                if final_run:
                    self._fc2 = self._single_iter(
                        temp=self._sscha_params.temp,
                        n_samples=n_samples * 2,
                    )
                    if self._verbose:
                        self._print_progress()
                self.save_results()
                return self

            if sample_attempt == max_sample_attempts - 1:
                if self._verbose:
                    print(
                        "Error: SSCHA calculation did not converge.",
                        flush=True,
                    )
                return self

            # Increase the number of sample structures and retry.
            n_samples *= 2
            if n_samples > max_n_samples:
                print("Number of sample structures:", n_samples, flush=True)
                raise RuntimeError("Too many sample structures required.")

    def get_sscha_properties(
        self, n_samples: int = 100, fc2: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Run the core part of a standard single sscha iteration."""
        if fc2 is None:
            self._ph_real.force_constants = self._fc2
        else:
            self._ph_real.force_constants = fc2
        self._ph_real.run(
            temp=self._sscha_params.temp, n_samples=n_samples, eliminate_outliers=True
        )
        self._data_current = self._compute_sscha_properties(
            temp=self._sscha_params.temp,
        )
        return self


class PropertiesOptSSCHA(PropertiesSSCHA):
    """Class for calculating SSCHA properties."""

    def __init__(
        self,
        sscha_params: SSCHAParams,
        init_fc2: Optional[np.ndarray] = None,
        n_samples_fc2: Optional[int] = None,
        n_samples_prop: int = 1000,
        verbose: bool = False,
    ):
        """Init method.

        Parameters
        ----------
        sscha_params: SSCHA parameters in SSCHAParams class.
        """
        self._sscha_params = sscha_params
        self._prop = Properties(sscha_params._pot)
        self._verbose = verbose
        self._temperature = self._sscha_params.temperatures[0]

        self._init_fc2 = init_fc2
        self._n_samples_fc2 = n_samples_fc2
        self._n_samples_prop = n_samples_prop

        self._proj_force = None
        self._proj_stress = None
        self._sscha = None

    def eval(
        self,
        structure: PolymlpStructure,
    ):
        """Evaluate free energy, forces, and virial stress tensor.

        Properties are composed of SSCHA and static contributions.

        Return
        ------
        free_energy: SSCHA free energy in eV/unitcell.
        force: Forces including static forces in eV/angstrom, shape=(3, n_atom).
        stress: Virial stress tensor in eV/unitcell,
                shape=(6) for xx, yy, zz, xy, yz, zx.
        """
        self._sscha_params.unitcell = structure
        self._proj_force = self._get_projector_force()
        self._proj_stress = self._get_projector_stress()

        sscha = SimpleSSCHACore(self._sscha_params, verbose=self._verbose)
        if self._verbose:
            freq = sscha.run_frequencies()
            print("Frequency (min):      ", np.round(np.min(freq), 5), flush=True)
            print("Frequency (max):      ", np.round(np.max(freq), 5), flush=True)

        if self._verbose:
            print("Size of FC2 basis-set:", sscha.n_fc_basis, flush=True)

        self._sscha = sscha.fc2_optimization(
            n_samples=self._n_samples_fc2,
            init_fc2=self._init_fc2,
        )
        if not self._sscha._data_current.converge:
            return None, None, None

        self._sscha = sscha.get_sscha_properties(
            self._n_samples_prop,
            fc2=self._sscha.force_constants,
        )

        static_energy = self._sscha.properties.static_potential
        sscha_free_energy = self._sscha.properties.free_energy
        free_energy = (static_energy + sscha_free_energy) / EVtoKJmol

        static_forces = self._sscha.properties.static_forces
        average_forces = self._sscha.properties.average_forces
        forces = static_forces + average_forces

        static_stress = self._sscha.properties.static_stress_tensor
        average_stress = self._sscha.properties.average_stress_tensor
        stress = static_stress + average_stress

        forces, stress = self._symmetrize_properties(forces, stress)
        """
        print("free_energy:")
        print(free_energy)
        print("forces:")
        print(forces)
        print("stress")
        print(stress)
        """
        return free_energy, forces, stress

    def estimate_derivatives_standard_deviation(
        self,
        structure: PolymlpStructure,
        fc2,
        n_samples_prop: int = 2000,
    ):
        from pypolymlp.core.units import EVtoKJmol
        from pypolymlp.utils.symfc_utils import construct_basis_fractional_coordinates

        self._sscha_params.unitcell = structure
        self._proj_force = self._get_projector_force()
        self._proj_stress = self._get_projector_stress()

        sscha_core = SimpleSSCHACore(self._sscha_params, verbose=self._verbose)
        sscha_core.set_initial_force_constants(fc2=fc2)

        self._sscha = sscha_core.get_sscha_properties(
            n_samples_prop,
            fc2=sscha_core.force_constants,
        )

        e = self._sscha._ph_real.full_potentials / (EVtoKJmol * sum(structure.n_atoms))
        f = self._sscha._ph_real.forces  # (N_samples, 3, N_atom)
        s = self._sscha._ph_real.stress_tensors  # (N_samples, 6)

        f_sym = []
        s_sym = []
        n_atom_supercell = f[0].shape[1]
        n_unitcells = (self._sscha_params.n_unitcells,)
        for i in range(len(f)):
            forces_sym = (self._proj_force @ f[i].T.reshape(-1)).reshape((-1, 3)).T
            unitcell_reps = np.arange(n_atom_supercell) % n_unitcells == 0
            forces_sym = forces_sym[:, unitcell_reps]
            f_sym.append(forces_sym)
        for i in range(len(s)):
            order = [0, 3, 5, 3, 1, 4, 5, 4, 2]
            stress_sym = self._proj_stress @ s[i][order]
            order = [0, 4, 8, 1, 5, 6]
            stress_sym = stress_sym[order]
            s_sym.append(stress_sym)

        f = np.array(f_sym)
        s = np.array(s_sym)

        sd_e = np.sqrt(np.var(e))
        sd_f = np.sqrt(np.var(f, axis=0))
        sd_s = np.sqrt(np.var(s, axis=0))

        basis_f = construct_basis_fractional_coordinates(structure)
        if basis_f is not None:
            derivatives_f = -f.transpose(0, 2, 1)  # (N_samples, N_atom, 3)
        else:
            derivatives_f = None

        sigma = np.zeros((s.shape[0], 3, 3), dtype=s.dtype)
        sigma[:, 0, 0] = s[:, 0]  # xx
        sigma[:, 1, 1] = s[:, 1]  # yy
        sigma[:, 2, 2] = s[:, 2]  # zz
        sigma[:, 0, 1] = sigma[:, 1, 0] = s[:, 3]  # xy
        sigma[:, 1, 2] = sigma[:, 2, 1] = s[:, 4]  # yz
        sigma[:, 0, 2] = sigma[:, 2, 0] = s[:, 5]  # zx

        structure.axis_inv = np.linalg.inv(structure.axis)
        derivatives_s = -sigma @ structure.axis_inv.T

        if derivatives_f is None:
            sd_derivatives_f = None
        else:
            sd_derivatives_f = np.sqrt(np.var(derivatives_f, axis=0))
        sd_derivatives_s = np.sqrt(np.var(derivatives_s, axis=0))

        return sd_e, sd_f, sd_s, sd_derivatives_f, sd_derivatives_s
