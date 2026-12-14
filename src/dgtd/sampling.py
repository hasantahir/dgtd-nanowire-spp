"""
sampling.py — evaluate the DG solution at arbitrary points (straight or curved
order-2 isoparametric Tet10 elements).

A nodal DG field is a polynomial of degree N inside every element. The
correct value at a point is that polynomial evaluated there:

    u(p) = sum_j  [ V(r_p) V^{-1} ]_j  u_j          (j = nodes of the element)

where r_p are the reference coordinates of p inside its element and V is the
orthonormal Vandermonde matrix. For straight tetrahedra r_p comes from the
exact affine inverse; for curved Tet10 elements r_p is refined via 3D Newton
iteration on the quadratic isoparametric map x_k(r, s, t) = p.
"""
import numpy as np
from scipy.spatial import cKDTree

from .curved import tet10_basis_grad
from .dg_nodal3d import vandermonde3d


def _newton_tet10(X10, pts, rst_init, n_iter=6):
    """
    Vectorised 3D Newton-Raphson solving x_k(r, s, t) = pts for M point/Tet10
    pairs: X10 (M, 10, 3), pts (M, 3), rst_init (M, 3).
    """
    rst = np.array(rst_init, dtype=float, copy=True)
    for _ in range(n_iter):
        phi, dphi = tet10_basis_grad(rst[:, 0], rst[:, 1], rst[:, 2])
        x_cur = np.einsum('mi,mij->mj', phi, X10)
        res = pts - x_cur
        if np.max(np.abs(res)) < 1e-13:
            break
        F = np.einsum('mia,mij->mja', dphi, X10)        # (M, 3, 3)
        delta = np.linalg.solve(F, res[..., None])[..., 0]
        rst += delta
    return rst


def _rst_inside(rst, tol=1e-7):
    l1 = 0.5 * (1.0 + rst[:, 0])
    l2 = 0.5 * (1.0 + rst[:, 1])
    l3 = 0.5 * (1.0 + rst[:, 2])
    l0 = 1.0 - l1 - l2 - l3
    return (np.minimum(np.minimum(l0, l1), np.minimum(l2, l3)) >= -tol)


def locate_points(VX, EToV, pts, k=48, tol=1e-9, chunk=50000,
                  EToV10=None, is_curved=None):
    """
    Find the tetrahedron containing each point.

    Returns (elem, lam): elem[i] is the element index (-1 if the point lies
    outside the mesh) and lam[i] the reference coordinates mapped to
    (l1, l2, l3) = (1 + (r, s, t)) / 2.
    """
    pts = np.asarray(pts, float)
    EToV4 = EToV[:, :4]
    v = VX[EToV4]                                       # (K, 4, 3)
    V0 = v[:, 0]
    T = np.stack([v[:, 1] - V0, v[:, 2] - V0, v[:, 3] - V0], axis=-1)
    Tinv = np.linalg.inv(T)                             # (K, 3, 3)
    tree = cKDTree(v.mean(axis=1))

    n = len(pts)
    elem = np.full(n, -1, dtype=np.int64)
    lam = np.zeros((n, 3))

    def search_affine(idx, kk):
        kk = min(kk, len(EToV4))
        for s in range(0, len(idx), chunk):
            sub = idx[s:s + chunk]
            p = pts[sub]
            try:
                _, cand = tree.query(p, k=kk, workers=-1)
            except TypeError:
                _, cand = tree.query(p, k=kk)
            cand = np.atleast_2d(cand)
            if cand.shape[0] != len(sub):
                cand = cand.T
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

    search_affine(np.arange(n), k)
    miss = np.where(elem < 0)[0]
    if miss.size:
        search_affine(miss, 8 * k)

    # Exact Newton refinement for points located in or near curved Tet10 elements
    if EToV10 is not None and is_curved is not None and np.any(is_curved):
        is_curved = np.asarray(is_curved, dtype=bool)
        need_refine = np.where((elem < 0) | ((elem >= 0) & is_curved[np.maximum(elem, 0)]))[0]
        if need_refine.size:
            # First refine points already placed inside a curved element
            in_c = need_refine[elem[need_refine] >= 0]
            recheck = []
            if in_c.size:
                e_c = elem[in_c]
                rst_0 = 2.0 * lam[in_c] - 1.0
                rst_n = _newton_tet10(VX[EToV10[e_c]], pts[in_c], rst_0)
                ok = _rst_inside(rst_n, tol=1e-7)
                lam[in_c[ok]] = 0.5 * (rst_n[ok] + 1.0)
                if not np.all(ok):
                    bad = in_c[~ok]
                    elem[bad] = -1
                    recheck.append(bad)
            miss_c = need_refine[elem[need_refine] < 0]
            if miss_c.size:
                recheck.append(miss_c)
            if recheck:
                todo_pts = np.unique(np.concatenate(recheck))
                kk = min(24, len(EToV4))
                try:
                    _, cand = tree.query(pts[todo_pts], k=kk, workers=-1)
                except TypeError:
                    _, cand = tree.query(pts[todo_pts], k=kk)
                cand = np.atleast_2d(cand)
                if cand.shape[0] != len(todo_pts):
                    cand = cand.T
                for j in range(cand.shape[1]):
                    still = elem[todo_pts] < 0
                    if not still.any():
                        break
                    e = cand[still, j]
                    sub_i = todo_pts[still]
                    l_aff = np.einsum('nij,nj->ni', Tinv[e], pts[sub_i] - V0[e])
                    c_mask = is_curved[e]
                    # Curved candidates: Newton refine
                    if np.any(c_mask):
                        ec = e[c_mask]
                        sc = sub_i[c_mask]
                        rst_n = _newton_tet10(VX[EToV10[ec]], pts[sc], 2.0 * l_aff[c_mask] - 1.0)
                        ok = _rst_inside(rst_n, tol=1e-7)
                        elem[sc[ok]] = ec[ok]
                        lam[sc[ok]] = 0.5 * (rst_n[ok] + 1.0)
                    # Straight candidates: affine test
                    if np.any(~c_mask):
                        es = e[~c_mask]
                        ss = sub_i[~c_mask]
                        ls = l_aff[~c_mask]
                        ok = (ls.min(axis=1) >= -tol) & (ls.sum(axis=1) <= 1 + tol)
                        elem[ss[ok]] = es[ok]
                        lam[ss[ok]] = ls[ok]

    return elem, lam


def interpolation_weights(N, ref, lam):
    """Rows of V(r_p) V^{-1} for points with reference coords (1+rst)/2 = lam."""
    rst = 2.0 * np.asarray(lam) - 1.0
    Vp = vandermonde3d(N, rst[:, 0], rst[:, 1], rst[:, 2])
    Vinv = ref['Vinv'] if 'Vinv' in ref else np.linalg.inv(
        vandermonde3d(N, ref['r'], ref['s'], ref['t']))
    return Vp @ Vinv                                    # (npts, Np)


class PointSampler:
    """
    Samples nodal fields (K, Np) at fixed points (supports both straight Tet4
    and curved order-2 Tet10 meshes).

    Points outside the mesh return 0 and are flagged in `self.valid`.
    `xp` is the array module (numpy or cupy) holding the fields.
    """

    def __init__(self, VX, EToV, ref, N, pts, xp=np, dtype=None,
                 EToV10=None, is_curved=None):
        elem, lam = locate_points(VX, EToV, pts, EToV10=EToV10, is_curved=is_curved)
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
