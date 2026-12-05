"""
dg_geom.py — Stage 1: geometric factors for straight-sided tetrahedra.
Maps reference operators (Dr,Ds,Dt) to physical space and computes face
normals + surface Jacobians. Validated in tests/test_operators.py.
"""
import numpy as np


def orient_tets(VX, EToV):
    """
    Ensure every tetrahedron has strictly positive signed volume (J > 0).

    Negatively oriented tetrahedra would silently invert outward normals in
    normals_surface(), flipping the upwind flux sign and destabilising the
    solver. Swapping vertices 2 and 3 restores positive orientation in place
    (returning a copy if any swap was needed).
    """
    v = VX[EToV]
    vol6 = np.einsum('ij,ij->i', np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]),
                     v[:, 3] - v[:, 0])
    if np.any(vol6 == 0.0):
        raise ValueError(f"mesh contains {(vol6 == 0.0).sum()} degenerate (zero-volume) tetrahedra")
    neg = vol6 < 0.0
    if np.any(neg):
        EToV = np.array(EToV, copy=True)
        EToV[neg, 2], EToV[neg, 3] = EToV[neg, 3].copy(), EToV[neg, 2].copy()
    return EToV, int(neg.sum())


def geometric_factors(x, y, z, Dr, Ds, Dt):
    """
    x,y,z: (K, Np) physical node coords per element.
    Returns rx,ry,rz, sx,sy,sz, tx,ty,tz, J  each (K, Np).
    For straight-sided tets these are constant per element, but we keep the
    nodal shape for generality.
    """
    xr = x @ Dr.T; xs = x @ Ds.T; xt = x @ Dt.T
    yr = y @ Dr.T; ys = y @ Ds.T; yt = y @ Dt.T
    zr = z @ Dr.T; zs = z @ Ds.T; zt = z @ Dt.T

    J = xr*(ys*zt - zs*yt) - yr*(xs*zt - zs*xt) + zr*(xs*yt - ys*xt)

    rx =  (ys*zt - zs*yt)/J
    ry = -(xs*zt - zs*xt)/J
    rz =  (xs*yt - ys*xt)/J
    sx = -(yr*zt - zr*yt)/J
    sy =  (xr*zt - zr*xt)/J
    sz = -(xr*yt - yr*xt)/J
    tx =  (yr*zs - zr*ys)/J
    ty = -(xr*zs - zr*xs)/J
    tz =  (xr*ys - yr*xs)/J
    return rx,ry,rz, sx,sy,sz, tx,ty,tz, J


def normals_surface(x, y, z, Dr, Ds, Dt, fmask, Nfp):
    """
    Outward unit normals (nx,ny,nz) and surface scaling Fscale = sJ/J(face)
    for each of the 4 faces. Returns arrays shaped (K, 4*Nfp).

    Uses UNIT reference face normals (including (1,1,1)/sqrt(3) on slanted
    face 2) so that sJ = dS_phys / dS_ref matches dg_nodal3d.build_reference_full,
    whose Emat integrates over each reference face with its true reference area
    (2 on faces 0,1,3 and 2*sqrt(3) on face 2).
    """
    rx,ry,rz, sx,sy,sz, tx,ty,tz, J = geometric_factors(x,y,z,Dr,Ds,Dt)
    if np.any(J <= 0.0):
        raise ValueError(
            f"non-positive Jacobian J detected (min J = {J.min():.3e}); "
            "call orient_tets(VX, EToV) before building nodes"
        )
    K = x.shape[0]
    # UNIT outward reference face normals in (r,s,t) space:
    # f0 t=-1: (0,0,-1); f1 s=-1: (0,-1,0); f2 r+s+t=-1: (1,1,1)/sqrt(3); f3 r=-1: (-1,0,0)
    inv_s3 = 1.0 / np.sqrt(3.0)
    ref_normals = [
        (0.0, 0.0, -1.0),
        (0.0, -1.0, 0.0),
        (inv_s3, inv_s3, inv_s3),
        (-1.0, 0.0, 0.0),
    ]
    nx = np.zeros((K, 4*Nfp)); ny = np.zeros((K, 4*Nfp)); nz = np.zeros((K, 4*Nfp))
    sJ = np.zeros((K, 4*Nfp))
    def face_slice(f): return slice(f*Nfp,(f+1)*Nfp)
    for f, (cr,cs,ct) in enumerate(ref_normals):
        idx = fmask[f]
        nxf = cr*rx[:,idx] + cs*sx[:,idx] + ct*tx[:,idx]
        nyf = cr*ry[:,idx] + cs*sy[:,idx] + ct*ty[:,idx]
        nzf = cr*rz[:,idx] + cs*sz[:,idx] + ct*tz[:,idx]
        mag = np.sqrt(nxf**2+nyf**2+nzf**2)
        nx[:,face_slice(f)] = nxf/mag
        ny[:,face_slice(f)] = nyf/mag
        nz[:,face_slice(f)] = nzf/mag
        sJ[:,face_slice(f)] = mag*J[:,idx]
    # Fscale = sJ / J at the face nodes
    Jf = np.concatenate([J[:,fmask[f]] for f in range(4)], axis=1)
    Fscale = sJ/Jf
    return nx,ny,nz, sJ, Fscale, J
