"""
Point evaluation of the DG solution (sampling.py).

The snapshots and probes now evaluate each element's polynomial at the
requested points. For any polynomial of degree <= N the nodal interpolant
is exact, so sampling it must return the analytic value to round-off,
wherever the point sits inside its element.
"""
import numpy as np
import pytest

from dgtd import build_reference_full
from dgtd.sampling import locate_points, PointSampler
from dgtd.solver import build_nodes_highorder


def _cube_mesh(n=3, size=90.0):
    """n^3 cubes, each split into 6 tetrahedra (Kuhn triangulation)."""
    g = np.linspace(-size/2, size/2, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    VX = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = lambda i, j, k: (i*(n+1) + j)*(n+1) + k
    paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for p in paths:
                    c = [i, j, k]; vs = [idx(*c)]
                    for ax in p:
                        c[ax] += 1; vs.append(idx(*c))
                    tets.append(vs)
    return VX, np.array(tets)


@pytest.mark.parametrize("N", [2, 3, 4])
def test_polynomial_reproduced_exactly(N):
    VX, EToV = _cube_mesh()
    ref = build_reference_full(N)
    x, y, z = build_nodes_highorder(VX, EToV, ref)
    cubic = 1e-5 if N >= 3 else 0.0           # keep the degree <= N
    f = lambda a, b, c: 0.3 + a*b/900 - (c**N)/45.0**N + cubic*a**2*c
    u = f(x, y, z)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-44.9, 44.9, size=(2000, 3))
    s = PointSampler(VX, EToV, ref, N, pts)
    assert s.n_missing == 0
    np.testing.assert_allclose(s(u), f(*pts.T), rtol=0, atol=1e-11)


def test_points_on_faces_and_vertices_are_located():
    VX, EToV = _cube_mesh()
    pts = np.vstack([VX[:50], [[0.0, 0.0, 0.0], [15.0, -15.0, 0.0]]])
    elem, _ = locate_points(VX, EToV, pts)
    assert (elem >= 0).all()


def test_points_outside_the_mesh_are_flagged_and_read_zero():
    VX, EToV = _cube_mesh()
    ref = build_reference_full(3)
    x, y, z = build_nodes_highorder(VX, EToV, ref)
    pts = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    s = PointSampler(VX, EToV, ref, 3, pts)
    assert s.valid.tolist() == [True, False]
    assert s(np.ones_like(x))[1] == 0.0


def test_magnitude():
    VX, EToV = _cube_mesh()
    ref = build_reference_full(3)
    x, y, z = build_nodes_highorder(VX, EToV, ref)
    pts = np.array([[1.0, 2.0, 3.0]])
    s = PointSampler(VX, EToV, ref, 3, pts)
    m = s.magnitude(x, y, z)
    np.testing.assert_allclose(m, np.linalg.norm(pts, axis=1), atol=1e-11)
