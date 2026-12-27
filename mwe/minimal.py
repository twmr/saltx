import logging
import sys
import time
from logging import getLogger
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.DEBUG)

import dolfinx
import dolfinx.fem.petsc
import petsc4py
import ufl
from dolfinx import fem
from dolfinx.io import XDMFFile
from mpi4py import MPI
from petsc4py import PETSc
from ufl import curl, dx, elem_mult, inner

cur_dir = Path(__file__).parent
log = getLogger(__name__)
epsilon = sys.float_info.epsilon


class Timer:
    __slots__ = (
        "elapsed",
        "msg",
        "start",
        "stream",
    )

    def __init__(self, stream, msg=None):
        self.msg = msg
        self.stream = stream

    def __enter__(self):
        self.start = time.monotonic()
        return self

    def __exit__(self, *args):
        end = time.monotonic()
        self.elapsed = end - self.start
        if self.msg:
            self.stream(self.msg + f" - took {self.elapsed * 1e3:.1f} ms")
        else:
            self.stream(f"elapsed time: {self.elapsed * 1e3:.1f} ms")


def assemble_form(form, bcs, diag=1.0, mat=None, name=""):
    if isinstance(form, fem.forms.Form):
        log.debug(f"fem.form {name} already created")
        fform = form
    else:
        with Timer(log.info, f"assemble_form {name}"):
            fform = fem.form(form)

    suffix = ", new matrix" if mat is None else ", existing matrix"
    with Timer(log.info, f"assemble_matrix {name}{suffix}"):
        new_dolfinx = not dolfinx.__version__.startswith("0.7")
        kwargs = {"diag" if new_dolfinx else "diagonal": diag}

        if mat is None:
            mat = fem.petsc.assemble_matrix(fform, bcs=bcs, **kwargs)
        else:
            mat.zeroEntries()
            fem.petsc.assemble_matrix(mat, fform, bcs=bcs, **kwargs)
        mat.assemble()
    return mat


class RectPML:
    def __init__(
        self,
        pml_start: float,
        pml_end: float,
        alpha: complex = 2j,
    ):
        self.pml_start = pml_start
        self.pml_end = pml_end
        self.alpha = alpha

    def invperm_eval(self, x: np.ndarray):
        # x is a gdim x N matrix
        gdim = 2
        retval = np.ones((gdim, x.shape[1]), dtype=PETSc.ScalarType)

        cond_pml = (abs(x[0]) >= self.pml_start - epsilon) | (
            abs(x[1]) >= self.pml_start - epsilon
        )

        sz = 1
        sx = 1 + self.alpha * np.where(
            abs(x[0, cond_pml]) >= self.pml_start - epsilon, 1, 0
        )
        sy = 1 + self.alpha * np.where(
            abs(x[1, cond_pml]) >= self.pml_start - epsilon, 1, 0
        )

        retval[0, cond_pml] = sx / (sy * sz)
        retval[1, cond_pml] = sy / (sx * sz)
        return retval

    def dielec_eval(self, x: np.ndarray) -> np.ndarray:
        # x is a 3 x N matrix
        retval = np.ones(x.shape[1], dtype=PETSc.ScalarType)

        cond_pml = (abs(x[0]) >= self.pml_start - epsilon) | (
            abs(x[1]) >= self.pml_start - epsilon
        )

        sx = np.where(
            abs(x[0, cond_pml]) >= self.pml_start - epsilon, 1.0 + self.alpha, 1.0
        )
        sy = np.where(
            abs(x[1, cond_pml]) >= self.pml_start - epsilon, 1 + self.alpha, 1
        )
        sz = 1
        retval[cond_pml] = (sx * sy) / sz
        return retval


def main():
    D0 = 0.17
    epsc = (1.2) ** 2

    mshxdmf = "quarter_circle_with_pml0.xdmf"
    pxdmf = (cur_dir / mshxdmf).resolve()

    with XDMFFile(MPI.COMM_WORLD, pxdmf, "r") as fh:
        msh = fh.read_mesh(name="mcav")
    del fh

    V = fem.functionspace(msh, ("Lagrange", 4))

    pml_start = 1.2
    pml_end = 1.8

    rectpml = RectPML(pml_start=pml_start, pml_end=pml_end)

    invperm = fem.Function(fem.functionspace(msh, ("DG", 0, (msh.geometry.dim,))))
    invperm.interpolate(rectpml.invperm_eval)
    invperm = ufl.as_vector((invperm[0], invperm[1]))

    Qfs = fem.functionspace(msh, ("DG", 0))
    cav_dofs = fem.locate_dofs_geometrical(Qfs, lambda x: abs(x[0] + 1j * x[1]) <= 1.0)

    pump_profile = fem.Function(Qfs)
    pump_profile.x.array[:] = 0j
    pump_profile.x.array[cav_dofs] = np.full_like(
        cav_dofs,
        1.0,
        dtype=PETSc.ScalarType,
    )

    dielec = fem.Function(Qfs)
    dielec.interpolate(rectpml.dielec_eval)
    dielec.x.array[cav_dofs] = np.full_like(
        cav_dofs,
        epsc,
        dtype=PETSc.ScalarType,
    )

    # x=0 and y=0 are the boundaries at which we want to impose different BC
    def on_outer_boundary(x):
        return np.isclose(x[0], pml_end) | np.isclose(x[1], pml_end)

    bcs_dofs_dbc = fem.locate_dofs_geometrical(
        V,
        lambda x: np.isclose(x[0], 0) | np.isclose(x[1], 0) | on_outer_boundary(x),
    )
    bcs_dofs_nbc = fem.locate_dofs_geometrical(
        V,
        # at the outer pml we impose DBC but at the symmetry axes we impose NBC.
        on_outer_boundary,
    )
    bcs_dofs_mixed = fem.locate_dofs_geometrical(
        V,
        # DBC at x-axis, NBC at y-axis
        lambda x: np.isclose(x[1], 0) | on_outer_boundary(x),
    )

    bcs = {
        "full_dbc": [
            fem.dirichletbc(PETSc.ScalarType(0), bcs_dofs_dbc, V),
        ],
        "full_nbc": [
            fem.dirichletbc(PETSc.ScalarType(0), bcs_dofs_nbc, V),
        ],
        "mixed": [
            fem.dirichletbc(PETSc.ScalarType(0), bcs_dofs_mixed, V),
        ],
    }

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    for bcs_name, local_bcs in bcs.items():
        assert isinstance(local_bcs, list)
        log.info(f"------------> Now solving modes with bcs={bcs_name}")

        L = assemble_form(-inner(elem_mult(invperm, curl(u)), curl(v)) * dx, local_bcs)
        _M = assemble_form(dielec * inner(u, v) * dx, local_bcs, diag=0.0)
        _Q = assemble_form(D0 * pump_profile * inner(u, v) * dx, local_bcs, diag=0.0)

        log.info(
            f"{L.getSize()=},  DOF: {L.getInfo()['nz_used']}, MEM:"
            f" {L.getInfo()['memory']}"
        )


if __name__ == "__main__":
    log.info(f"Dolfinx: {dolfinx.__version__}")
    log.info(f"PETSc: {petsc4py.__version__}")
    main()
