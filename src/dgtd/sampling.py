"""
sampling.py — evaluate the DG solution at arbitrary points.

A nodal DG field is a polynomial of degree N inside every element. The
correct value at a point is that polynomial evaluated there:

    u(p) = sum_j  [ V(r_p) V^{-1} ]_j  u_j          (j = nodes of the element)

where r_p are the reference coordinates of p inside its element and V is the
orthonormal Vandermonde matrix. This module locates each point in its
element once, stores those Np weights, and then samples any nodal field
with one gather and one weighted sum per call (on the GPU if the arrays are
on the GPU).

It replaces two earlier shortcuts that distorted the results:
  * snapshots built from the mesh nodes lying near y = 0, filled in by
    linear interpolation; with ~200 nm vacuum elements those nodes are
    sparse and the interpolation draws polygons that are not in the field;
  * probes that read vertex 0 of the element whose centroid was nearest,
    which on this mesh lies a median 122 nm off the electron trajectory.
"""
import numpy as np
from scipy.spatial import cKDTree

from .dg_nodal3d import vandermonde3d


def locate_points(VX, EToV, pts, k=48, tol=1e-9, chunk=50000):
    """
    Find the tetrahedron containing each point.

    Returns (elem, lam): elem[i] is the element index (-1 if the point lies
    outside the mesh) and lam[i] the barycentric coordinates (l1, l2, l3)
    with respect to vertices 1, 2, 3 (vertex 0 carries 1 - l1 - l2 - l3).
    """
    pts = np.asarray(pts, float)
    v = VX[EToV]                                        # (K, 4, 3)
    V0 = v[:, 0]
    T = np.stack([v[:, 1] - V0, v[:, 2] - V0, v[:, 3] - V0], axis=-1)
    Tinv = np.linalg.inv(T)                             # (K, 3, 3)
    tree = cKDTree(v.mean(axis=1))

    n = len(pts)
    elem = np.full(n, -1, dtype=np.int64)
    lam = np.zeros((n, 3))

    def search(idx, kk):
        kk = min(kk, len(EToV))
        for s in range(0, len(idx), chunk):
            sub = idx[s:s + chunk]
            p = pts[sub]
            try:
                _, cand = tree.query(p, k=kk, workers=-1)
            except TypeError:
                _, cand = tree.query(p, k=kk)
            cand = np.atleast_2d(cand)
            for j in range(cand.shape[1]):
                todo = elem[sub] < 0
                if not todo.any():
                    break
                e = cand[todo, j]
                l = np.einsum('nij,nj->ni', Tinv[e], p[todo] - V0[e])
                inside = (l.min(axis=1) >= -tol) & (l.sum(axis=1) <= 1 + tol)
                rows = sub[todo][inside]
                elem[rows] = e[inside]
                lam[rows] = l[inside]

    search(np.arange(n), k)
    miss = np.where(elem < 0)[0]
    if miss.size:                                       # large or odd elements
        search(miss, 8 * k)
    return elem, lam


def interpolation_weights(N, ref, lam):
    """Rows of V(r_p) V^{-1} for points with barycentric coordinates lam."""
    rst = 2.0 * np.asarray(lam) - 1.0
    Vp = vandermonde3d(N, rst[:, 0], rst[:, 1], rst[:, 2])
    Vinv = np.linalg.inv(vandermonde3d(N, ref['r'], ref['s'], ref['t']))
    return Vp @ Vinv                                    # (npts, Np)


class PointSampler:
    """
    Samples nodal fields (K, Np) at fixed points.

    Points outside the mesh return 0 and are flagged in `self.valid`.
    `xp` is the array module (numpy or cupy) holding the fields.
    """

    def __init__(self, VX, EToV, ref, N, pts, xp=np, dtype=None):
        elem, lam = locate_points(VX, EToV, pts)
        self.valid = elem >= 0
        self.n_missing = int((~self.valid).sum())
        W = interpolation_weights(N, ref, lam)
        W[~self.valid] = 0.0
        elem = np.where(self.valid, elem, 0)
        self.xp = xp
        dt = dtype or np.float64
        self.elem = xp.asarray(elem)
        self.W = xp.asarray(W.astype(dt))

    def __call__(self, u):
        """u: (K, Np) array -> values at the points, shape (npts,)."""
        return (self.W * u[self.elem]).sum(axis=1)

    def magnitude(self, ux, uy, uz):
        a, b, c = self(ux), self(uy), self(uz)
        return self.xp.sqrt(a * a + b * b + c * c)
