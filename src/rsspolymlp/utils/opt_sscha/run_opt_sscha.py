import argparse
import glob
import os
import shutil
from typing import Optional

import numpy as np

from pypolymlp.calculator.properties import Properties
from pypolymlp.calculator.sscha.sscha_params import SSCHAParams
from pypolymlp.calculator.sscha.sscha_utils import symmetrize_properties
from pypolymlp.core.data_format import PolymlpStructure
from pypolymlp.utils.symfc_utils import compute_projector_cartesian
from pypolymlp.utils.tensor_utils_O2 import compute_projector_O2
from rsspolymlp.common.interface_spglib import SymCell
from rsspolymlp.common.interface_vasp import Poscar, write_poscar
from rsspolymlp.common.opt_geometry import GeometryOptimization
from rsspolymlp.utils.opt_sscha.opt_target_geometry import TargetGeometryOptimization
from rsspolymlp.utils.opt_sscha.sscha_properties import (
    OptSSCHACore,
    PropertiesOptSSCHA,
)


def estimate_n_samples(
    cell: PolymlpStructure,
    sscha_params: SSCHAParams,
    fc2: np.ndarray,
    gtol: float,
    se_ratio: float = 0.1,
    n_samples: int = 2000,
    relax_positions: bool = False,
):
    prp_sscha = PropertiesOptSSCHA(
        sscha_params=sscha_params,
    )
    sd_e, sd_f, sd_s, sd_derivatives_f, sd_derivatives_s = (
        prp_sscha.estimate_derivatives_standard_deviation(
            structure=cell, fc2=fc2, n_samples_prop=n_samples
        )
    )
    if relax_positions is False or sd_derivatives_f is None:
        max_dirivative = np.max(sd_derivatives_s)
    else:
        max_dirivative = np.max((np.max(sd_derivatives_f), np.max(sd_derivatives_s)))

    target_n_samples = int((max_dirivative / (gtol * se_ratio)) ** 2)
    max_sd_f = np.max(sd_f)
    max_sd_s = np.max(sd_s)
    se_e_average = sd_e / (target_n_samples**0.5)
    se_f_average = max_sd_f / (target_n_samples**0.5)
    se_s_average = max_sd_s / (target_n_samples**0.5)
    n_atoms = cell.n_atoms[0]

    with open("estimate_n_samples.yaml", "w") as f:
        print("inputs:", file=f)
        print("  gtol:", gtol, file=f)
        print("  se_ratio:", se_ratio, file=f)
        print("  n_samples:", n_samples, file=f)
        print("units:", file=f)
        print("  sd_derivatives_f: meV/Ang.", file=f)
        print("  sd_derivatives_s: meV/Ang.", file=f)
        print("  sd_e: meV/atom", file=f)
        print("  max_sd_f: meV/Ang.", file=f)
        print("  max_sd_s: meV/atom", file=f)
        print("  se_e_average: meV/atom", file=f)
        print("  se_f_average: meV/Ang.", file=f)
        print("  se_s_average: meV/atom", file=f)
        print("properties:", file=f)
        print("  target_n_samples:", target_n_samples, file=f)
        if sd_derivatives_f is not None:
            print("  sd_derivatives_f:", (sd_derivatives_f * 1000).tolist(), file=f)
        print("  sd_derivatives_s:", (sd_derivatives_s * 1000).tolist(), file=f)
        print("  sd_e:", sd_e * 1000 / n_atoms, file=f)
        print("  max_sd_f:", max_sd_f * 1000, file=f)
        print("  max_sd_s:", max_sd_s * 1000 / n_atoms, file=f)
        print("  se_e_average:", se_e_average * 1000 / n_atoms, file=f)
        print("  se_f_average:", se_f_average * 1000, file=f)
        print("  se_s_average:", se_s_average * 1000 / n_atoms, file=f)

    return target_n_samples


def run_opt_sscha(
    poscar: str,
    supercell_matrix: list = [2, 2, 2],
    pot: str = "polymlp.yaml",
    pressure: float = 0,
    temperature: float = 300,
    init_fc_algorithm: str = "harmonic",
    tol_fc: float = 0.01,
    tol_go: float = 0.05,
    se_ratio: float = 0.1,
    max_iter: int = 4,
    mixing: float = 0.5,
    mesh: list = [10, 10, 10],
    relax_cell: bool = True,
    relax_positions: bool = True,
    selective_dynamics_cell: Optional[np.ndarray] = None,
    selective_dynamics_positions: Optional[np.ndarray] = None,
    est_opt_struct: bool = False,
    verbose: bool = True,
):
    cell = Poscar(poscar).structure
    pots = pot if isinstance(pot, list) else [pot]
    _pot = [os.path.abspath(p) for p in pots]

    max_iter_go = 10
    n_samples_prop = 100
    init_fc2 = None
    success = False
    for iter_n in range(max_iter_go):
        sscha_params = SSCHAParams(
            unitcell=cell,
            supercell_matrix=supercell_matrix,
            pot=_pot,
            temp=temperature,
            tol=tol_fc,
            max_iter=max_iter,
            mixing=mixing,
            mesh=mesh,
            init_fc_algorithm=init_fc_algorithm,
            enable_precondition=False,
        )
        sscha_core = OptSSCHACore(sscha_params=sscha_params, verbose=verbose)
        sscha_core = sscha_core.fc2_optimization(init_fc2=init_fc2)

        sscha_dir = glob.glob("./sscha/*")[0]
        os.makedirs(f"iteration_{iter_n}", exist_ok=True)
        for name in ["fc2.hdf5", "sscha_results.yaml", "total_dos.dat"]:
            shutil.copy(os.path.join(sscha_dir, name), f"iteration_{iter_n}")
        write_poscar(
            cell.axis, cell.positions, cell.elements, f"iteration_{iter_n}/POSCAR"
        )

        if iter_n == 0 and est_opt_struct:
            proj_f = compute_projector_cartesian(sscha_params.supercell)
            proj_s = compute_projector_O2(sscha_params.unitcell)
            forces_sym, stress_sym = symmetrize_properties(
                sscha_core.properties.average_forces,
                sscha_core.properties.average_stress_tensor,
                proj_f,
                proj_s,
                sscha_params.n_unitcells,
            )
            target_stress = sscha_core.properties.static_stress_tensor - stress_sym

            properties = Properties(pot=_pot)
            minobj = TargetGeometryOptimization(
                cell,
                properties=properties,
                target_forces=-forces_sym,
                target_stress=target_stress,
                selective_dynamics_cell=selective_dynamics_cell,
                selective_dynamics_positions=selective_dynamics_positions,
                verbose=True,
            )
            minobj.run(
                gtol=1e-5,
                maxiter=1000,
            )

        else:
            init_fc2 = sscha_core.force_constants
            _tol_go = tol_go

            print("-------- geometry optimization runs start --------", flush=True)
            _n_samples_prop = estimate_n_samples(
                cell=cell,
                sscha_params=sscha_params,
                fc2=init_fc2,
                gtol=_tol_go,
                se_ratio=se_ratio,
                relax_positions=relax_positions,
            )
            if _n_samples_prop > n_samples_prop:
                print(
                    f"Updating number of samples: {n_samples_prop} -> {_n_samples_prop}"
                )
                n_samples_prop = _n_samples_prop

            reliable_gtol = _tol_go * (1 - 1.96 * se_ratio)

            properties = PropertiesOptSSCHA(
                sscha_params=sscha_params,
                init_fc2=init_fc2,
                n_samples_prop=n_samples_prop,
            )
            minobj = GeometryOptimization(
                cell=cell,
                properties=properties,
                relax_cell=relax_cell,
                relax_positions=relax_positions,
                selective_dynamics_cell=selective_dynamics_cell,
                selective_dynamics_positions=selective_dynamics_positions,
                pressure=pressure,
                use_sscha=True,
                verbose=True,
            )
            minobj.run(
                gtol=reliable_gtol,
                maxiter=10,
                amax=0.1,
            )

            if minobj.max_residual < reliable_gtol:
                success = True

        print("Final structure")
        minobj.print_structure()
        minobj.write_poscar()

        st = minobj.structure
        sym = SymCell(st.axis.T, st.positions.T, st.elements, symprec=1e-4)
        refine_st = sym.refine_cell()
        minobj.structure.axis = refine_st[0].T
        minobj.structure.positions = refine_st[1].T
        minobj.structure.elements = refine_st[2]
        minobj.write_poscar(filename="POSCAR_eqm.refine")

        spg_sets = []
        for tol in [10**-5, 10**-4, 10**-3, 10**-2]:
            sym = SymCell(refine_st[0], refine_st[1], refine_st[2], symprec=tol)
            spg = sym.get_spacegroup()
            spg_sets.append(spg)
            print(f"Space group ({tol}):", spg, flush=True)
        print("Space group set:", flush=True)
        print(spg_sets, flush=True)

        cell = Poscar("POSCAR_eqm.refine").structure

        if success:
            print("<< Convergence of geometry optimization is achieved >>")
            break
        if iter_n == max_iter_go - 1:
            print("<< Maximum number of GO iterations has been exceeded >>")

        if iter_n == 4:
            print("---- increasing the number of sample structures ----", flush=True)
            n_samples_prop = n_samples_prop * 2

    print("------ Final sscha calculation ------", flush=True)
    sscha_params = SSCHAParams(
        unitcell=cell,
        supercell_matrix=supercell_matrix,
        pot=_pot,
        temp=temperature,
        tol=tol_fc,
        max_iter=max_iter,
        mixing=mixing,
        mesh=mesh,
        init_fc_algorithm=init_fc_algorithm,
        enable_precondition=False,
    )
    sscha_core = OptSSCHACore(sscha_params=sscha_params, verbose=verbose)
    sscha_core = sscha_core.fc2_optimization(init_fc2=init_fc2, final_run=True)

    for name in ["fc2.hdf5", "sscha_results.yaml", "total_dos.dat"]:
        shutil.copy(os.path.join(sscha_dir, name), "./")
    with open("optimization_status.dat", "a") as f:
        print("success", file=f)
    print("<< Finished >>")


if __name__ == "__main__":

    np.set_printoptions(legacy="1.21")
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate_n_samp", action="store_true")
    parser.add_argument("-p", "--poscar", type=str, default=None, help="poscar file")
    parser.add_argument(
        "--supercell", nargs=3, type=int, default=None, help="Supercell size"
    )
    parser.add_argument(
        "--pot",
        nargs="*",
        type=str,
        default="polymlp.lammps",
        help="polymlp file",
    )
    parser.add_argument("--pressure", type=float, default=0, help="Pressure (GPa)")
    parser.add_argument("--temperature", type=float, default=0, help="Temperature (K)")
    parser.add_argument(
        "--tol_fc",
        type=float,
        default=0.01,
        help="Tolerance parameter for FC optimization",
    )
    parser.add_argument(
        "--tol_go",
        type=float,
        default=0.05,
        help="Tolerance parameter for geometry optimization",
    )

    # Parameters for SSCHA calculation
    parser.add_argument(
        "--init",
        choices=["harmonic", "const", "random", "file"],
        default="harmonic",
        help="Initial FCs",
    )
    parser.add_argument(
        "--yamlfile", type=str, default=None, help="force constants file"
    )
    parser.add_argument(
        "--fc2file", type=str, default=None, help="force constants file"
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=4,
        help="Maximum number of SSCHA iterations",
    )
    parser.add_argument("--mixing", type=float, default=0.5, help="Mixing parameter")
    parser.add_argument(
        "--mesh",
        type=int,
        nargs=3,
        default=[10, 10, 10],
        help="q-mesh for phonon calculation",
    )
    # Parameters for geometry optimization
    parser.add_argument("--se_ratio", type=float, default=0.1, help="")
    parser.add_argument("--fix_cell", action="store_true", help="Fix cell parameters")
    parser.add_argument(
        "--fix_positions",
        action="store_true",
        help="Fix atomic positions during the geometry optimization",
    )
    parser.add_argument(
        "--est_opt_struct",
        action="store_true",
        help="Relax atomic positions during the geometry optimization",
    )

    args = parser.parse_args()

    if args.estimate_n_samp:
        poscar = args.poscar
        cell = Poscar(poscar).structure
        sscha_params = SSCHAParams(
            unitcell=cell,
            supercell_matrix=args.supercell,
            pot=args.pot,
            temp=args.temperature,
            tol=args.tol_fc,
            max_iter=args.max_iter,
            mixing=args.mixing,
            mesh=args.mesh,
            init_fc_algorithm=args.init,
            init_fc_file=args.fc2file,
            enable_precondition=False,
        )
        sscha_core = OptSSCHACore(sscha_params=sscha_params)
        sscha_core = sscha_core.fc2_optimization()
        estimate_n_samples(
            cell=cell,
            sscha_params=sscha_params,
            fc2=sscha_core.force_constants,
            gtol=args.gtol,
            relax_positions=not args.fix_positions,
        )
    else:
        run_opt_sscha(
            poscar=args.poscar,
            supercell_matrix=args.supercell,
            pot=args.pot,
            pressure=args.pressure,
            temperature=args.temperature,
            init_fc_algorithm=args.init,
            tol_fc=args.tol_fc,
            tol_go=args.tol_go,
            se_ratio=args.se_ratio,
            max_iter=args.max_iter,
            mixing=args.mixing,
            mesh=args.mesh,
            relax_cell=not args.fix_cell,
            relax_positions=not args.fix_positions,
            est_opt_struct=args.est_opt_struct,
        )
