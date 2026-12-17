import os

import numpy as np

from pypolymlp.calculator.properties import Properties
from rsspolymlp.common.interface_vasp import Poscar
from rsspolymlp.common.opt_geometry import GeometryOptimization

test_dir = os.path.dirname(os.path.abspath(__file__))
potential = [
    os.path.join(
        test_dir,
        "../files/silicon/potentials/polymlp.lammps.1",
    ),
    os.path.join(
        test_dir,
        "../files/silicon/potentials/polymlp.lammps.2",
    ),
]


def test_go_symmetry():
    unitcell = Poscar(f"{test_dir}/../files/silicon/poscars/Cmce.35GPa").structure
    properties = Properties(pot=potential)
    minobj = GeometryOptimization(
        unitcell,
        properties=properties,
        relax_cell=True,
        relax_positions=True,
        with_sym=True,
        pressure=0,
        verbose=False,
    )
    minobj.run(
        gtol=1e-8,
        maxiter=1000,
    )
    unitcell = minobj.structure

    expected_axis = np.array([
        [9.00690242, 0.0, 0.0],
        [0.0, 5.11688492, 0.0],
        [0.0, 0.0, 5.09343023],
    ])

    expected_positions = np.array([
        [0.5, 0.66582691, 0.66952614],
        [0.5, 0.83417309, 0.16952614],
        [0.5, 0.16582691, 0.83047386],
        [0.79817102, 0.0, 0.0],
        [0.70182898, 0.0, 0.5],
        [0.29817102, 0.0, 0.5],
        [0.5, 0.33417309, 0.33047386],
        [0.20182898, 0.0, 0.0],
        [0.0, 0.16582691, 0.66952614],
        [0.0, 0.33417309, 0.16952614],
        [0.0, 0.66582691, 0.83047386],
        [0.29817102, 0.5, 0.0],
        [0.20182898, 0.5, 0.5],
        [0.79817102, 0.5, 0.5],
        [0.0, 0.83417309, 0.33047386],
        [0.70182898, 0.5, 0.0],
    ])

    np.testing.assert_allclose(
        minobj.structure.axis.T,
        expected_axis,
        rtol=1e-5,
        atol=1e-7,
    )

    np.testing.assert_allclose(
        minobj.structure.positions.T,
        expected_positions,
        rtol=1e-5,
        atol=1e-7,
    )
