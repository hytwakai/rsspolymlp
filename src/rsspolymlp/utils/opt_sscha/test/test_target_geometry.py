import numpy as np

from pypolymlp.calculator.properties import Properties
from rsspolymlp.common.interface_vasp import Poscar
from rsspolymlp.utils.opt_sscha.opt_target_geometry import TargetGeometryOptimization

unitcell = Poscar("POSCAR").structure
properties = Properties(pot=["polymlp.lammps"])
minobj = TargetGeometryOptimization(
    unitcell,
    properties=properties,
    target_forces=np.zeros((3, 16)),
    target_stress=[5, 3, 1, 0, 0, 0],
    verbose=True,
)
minobj.run(
    gtol=1e-8,
    maxiter=1000,
)
unitcell = minobj.structure
_energy, _force, _stress = properties.eval(unitcell)

print(_energy)
print(_force)
print(_stress)
print(minobj._n_function)
