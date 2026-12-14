"""
make_mesh.py — silver nanowire mesh for the DGTD SPP simulation.
Zhao et al., Phys. Rev. B 113, 085425 (2026), Fig. 2 & SI Sec. S7.C geometry.

  R = 15 nm (or --R 30 for Fig. S4), total tip-to-tip length L = 1.2 um,
  hemispherical caps built via a clean 2D-profile revolution around the x-axis
  (avoids OpenCASCADE sphere-pole / cylinder-seam sliver triangles),
  physical domain 1.8 x 0.6 x 1.2 um, PML margin 0.3 um per side,
  written in micrometres (the solver scales x1000 -> nm).

Run:
  python scripts/make_mesh.py [--R 15] [--L 1200] [--vacuum-size 50] [--out paper_mesh.msh]
"""
import argparse
import math
import sys
import gmsh

_ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--R", type=float, default=15.0,
                 help="nanowire radius in nm (15 for Fig. 2-3, 30 for Fig. S4)")
_ap.add_argument("--L", type=float, default=1200.0,
                 help="nanowire total tip-to-tip length in nm (caps at +-L/2)")
_ap.add_argument("--d-phyd-x", type=float, default=1800.0,
                 help="physical domain extent along x in nm")
_ap.add_argument("--d-phyd-y", type=float, default=600.0,
                 help="physical domain extent along y in nm (SI Sec. S7.C uses 600)")
_ap.add_argument("--d-phyd-z", type=float, default=1200.0,
                 help="physical domain extent along z in nm")
_ap.add_argument("--d-pml", type=float, default=300.0,
                 help="PML thickness per side in nm")
_ap.add_argument("--vacuum-size", type=float, default=50.0,
                 help="target element size (nm) in the physical vacuum; 0 disables")
_ap.add_argument("--pml-size", type=float, default=80.0,
                 help="target element size (nm) in the PML (avoid overly coarse grading)")
_ap.add_argument("--threads", type=int, default=0,
                 help="Gmsh OpenMP threads (0 = all available CPU cores)")
_ap.add_argument("--mesh-order", type=int, choices=[1, 2], default=2,
                 help="geometric element order: 2 = curved Tet10 on nanowire surface (default), 1 = straight Tet4")
_ap.add_argument("--out", default="paper_mesh.msh")
ARGS, _gmsh_argv = _ap.parse_known_args()

gmsh.initialize([sys.argv[0]] + _gmsh_argv)
gmsh.option.setNumber("General.NumThreads", ARGS.threads)
gmsh.model.add(f"Ag_Nanowire_R{int(ARGS.R)}")

gmsh.option.setNumber("Geometry.OCCFixDegenerated", 1)
gmsh.option.setNumber("Geometry.OCCFixSmallEdges", 1)
gmsh.option.setNumber("Geometry.OCCFixSmallFaces", 1)

# ---------------------------------------------------------------- parameters
L_wire   = ARGS.L
R_wire   = ARGS.R
L_cyl    = L_wire - 2.0 * R_wire
if L_cyl <= 0:
    raise ValueError(f"wire length L={L_wire} must exceed 2*R={2*R_wire}")

d_PhyD_x = ARGS.d_phyd_x
d_PhyD_y = ARGS.d_phyd_y
d_PhyD_z = ARGS.d_phyd_z
d_PML    = ARGS.d_pml

# Resolution: 5 nm near the wire resolves the 15 nm radius and sigma_e = 5 nm
# electron charge (SI Sec. S7.C).
SIZE_MIN = 5.0
SIZE_MAX = ARGS.pml_size
DIST_MIN = 20.0
DIST_MAX = 250.0
VACUUM_SIZE = ARGS.vacuum_size

# ---------------------------------------------------------------- geometry
# Build the hemispherically capped capsule by revolving a clean 2D half-stadium
# profile in the xy-plane around the x-axis. Compared with fusing a cylinder
# and two spheres, this eliminates pinched OpenCASCADE pole/seam edges at the
# cylinder-cap junctions and keeps total tip-to-tip length EXACTLY L_wire.
hc = 0.5 * L_cyl
p_left_tip  = gmsh.model.occ.addPoint(-hc - R_wire, 0.0,    0.0)
p_left_top  = gmsh.model.occ.addPoint(-hc,          R_wire, 0.0)
p_right_top = gmsh.model.occ.addPoint( hc,          R_wire, 0.0)
p_right_tip = gmsh.model.occ.addPoint( hc + R_wire, 0.0,    0.0)
c_left      = gmsh.model.occ.addPoint(-hc,          0.0,    0.0)
c_right     = gmsh.model.occ.addPoint( hc,          0.0,    0.0)

arc_left  = gmsh.model.occ.addCircleArc(p_left_tip,  c_left,  p_left_top)
top_line  = gmsh.model.occ.addLine(p_left_top,  p_right_top)
arc_right = gmsh.model.occ.addCircleArc(p_right_top, c_right, p_right_tip)
axis_line = gmsh.model.occ.addLine(p_right_tip, p_left_tip)

profile_loop = gmsh.model.occ.addCurveLoop([arc_left, top_line, arc_right, axis_line])
profile_surf = gmsh.model.occ.addPlaneSurface([profile_loop])
rev = gmsh.model.occ.revolve([(2, profile_surf)], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0 * math.pi)
wire_vols_init = [tag for dim, tag in rev if dim == 3]
if len(wire_vols_init) != 1:
    raise RuntimeError(f"expected 1 revolved wire volume, got {wire_vols_init}")
wire_init = wire_vols_init[0]

# Remove the temporary 2D profile surface and arc-center points so no stray
# internal surface is meshed inside the wire.
gmsh.model.occ.remove([(2, profile_surf), (1, axis_line), (0, c_left), (0, c_right)],
                      recursive=False)
gmsh.model.occ.synchronize()
try:
    gmsh.model.occ.healShapes()
    gmsh.model.occ.synchronize()
except Exception:
    pass

phy_box = gmsh.model.occ.addBox(-d_PhyD_x / 2, -d_PhyD_y / 2, -d_PhyD_z / 2,
                                d_PhyD_x, d_PhyD_y, d_PhyD_z)
tot_x = d_PhyD_x + 2 * d_PML
tot_y = d_PhyD_y + 2 * d_PML
tot_z = d_PhyD_z + 2 * d_PML
total_box = gmsh.model.occ.addBox(-tot_x / 2, -tot_y / 2, -tot_z / 2,
                                  tot_x, tot_y, tot_z)

gmsh.model.occ.fragment([(3, total_box)], [(3, phy_box), (3, wire_init)])
gmsh.model.occ.synchronize()

# ------------------------------------------- find the wire volume AFTER fragment
wire_vol = None
all_vols = gmsh.model.getEntities(3)
for (dim, tag) in all_vols:
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
    if (ymax - ymin) < 4 * R_wire and (zmax - zmin) < 4 * R_wire:
        wire_vol = tag
        break
if wire_vol is None:
    raise RuntimeError("could not locate the wire volume after fragment()")

other = [t for (d, t) in all_vols if t != wire_vol]
gmsh.model.addPhysicalGroup(3, [wire_vol], tag=1, name="silver")
gmsh.model.addPhysicalGroup(3, other,      tag=2, name="vacuum_pml")

# ---------------------------------------------------------------- size field
wire_surfaces = [t for (d, t) in
                 gmsh.model.getBoundary([(3, wire_vol)], oriented=False)]
print("wire surfaces found:", wire_surfaces)
if not wire_surfaces:
    raise RuntimeError("wire surface list empty — revolution/fragment failed")

gmsh.model.mesh.field.add("Distance", 1)
try:
    gmsh.model.mesh.field.setNumbers(1, "SurfacesList", wire_surfaces)
except Exception:
    gmsh.model.mesh.field.setNumbers(1, "FacesList", wire_surfaces)

gmsh.model.mesh.field.add("Threshold", 2)
gmsh.model.mesh.field.setNumber(2, "InField", 1)
gmsh.model.mesh.field.setNumber(2, "SizeMin", SIZE_MIN)
gmsh.model.mesh.field.setNumber(2, "SizeMax", SIZE_MAX)
gmsh.model.mesh.field.setNumber(2, "DistMin", DIST_MIN)
gmsh.model.mesh.field.setNumber(2, "DistMax", DIST_MAX)
if VACUUM_SIZE > 0:
    gmsh.model.mesh.field.add("Box", 3)
    for _k, _val in dict(VIn=VACUUM_SIZE, VOut=SIZE_MAX,
                         XMin=-d_PhyD_x / 2, XMax=d_PhyD_x / 2,
                         YMin=-d_PhyD_y / 2, YMax=d_PhyD_y / 2,
                         ZMin=-d_PhyD_z / 2, ZMax=d_PhyD_z / 2,
                         Thickness=d_PML / 2).items():
        gmsh.model.mesh.field.setNumber(3, _k, _val)
    gmsh.model.mesh.field.add("Min", 4)
    gmsh.model.mesh.field.setNumbers(4, "FieldsList", [2, 3])
    gmsh.model.mesh.field.setAsBackgroundMesh(4)
else:
    gmsh.model.mesh.field.setAsBackgroundMesh(2)

gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
gmsh.option.setNumber("Mesh.MeshSizeMax", SIZE_MAX)
gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

# Frontal-Delaunay 2D gives uniform, near-equilateral triangles on curved caps;
# HXT (10) is Gmsh's parallel 3D Delaunay mesher (uses all CPU threads).
gmsh.option.setNumber("Mesh.Algorithm", 6)
gmsh.option.setNumber("Mesh.Algorithm3D", 10)
gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.5)

# Generate and smooth 2D surface mesh BEFORE 3D meshing, then combine Gmsh's
# built-in optimizer, Netgen, and Relocate3D to eliminate worst-case slivers.
gmsh.model.mesh.generate(2)
gmsh.model.mesh.optimize("Laplace2D")
gmsh.model.mesh.generate(3)
gmsh.model.mesh.optimize("Gmsh")
for _ in range(2):
    gmsh.model.mesh.optimize("Netgen")
    gmsh.model.mesh.optimize("Relocate3D")
gmsh.model.mesh.optimize("Gmsh")

if ARGS.mesh_order == 2:
    # Upgrade to order-2 isoparametric Tet10: mid-edge nodes on the silver
    # nanowire surface snap onto the exact CAD cylinder and hemispherical caps.
    gmsh.model.mesh.setOrder(2)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)
    gmsh.model.mesh.optimize("HighOrder")

gmsh.option.setNumber("Mesh.ScalingFactor", 0.001)   # nm -> um on write
gmsh.write(ARGS.out)

# report insphere statistics: min insphere sets the strict explicit timestep
import numpy as _np
_nt, _nc, _ = gmsh.model.mesh.getNodes()
_pts = _np.array(_nc).reshape(-1, 3)
_t2i = {int(t): i for i, t in enumerate(_nt)}
_et, _etag, _en = gmsh.model.mesh.getElements(dim=3)
_etype = 11 if (11 in list(_et)) else 4
_nnod = 10 if _etype == 11 else 4
_ti = list(_et).index(_etype)
_conn_full = _np.vectorize(_t2i.get)(_np.array(_en[_ti]).reshape(-1, _nnod))
_conn = _conn_full[:, :4]
_v = _pts[_conn]
_a, _b, _c, _d = _v[:, 0], _v[:, 1], _v[:, 2], _v[:, 3]
_vol = _np.abs(_np.einsum('ij,ij->i', _np.cross(_b - _a, _c - _a), _d - _a)) / 6.0
_ar = lambda p, q, r: 0.5 * _np.linalg.norm(_np.cross(q - p, r - p), axis=1)
_A = _ar(_a, _b, _c) + _ar(_a, _b, _d) + _ar(_b, _c, _d) + _ar(_a, _c, _d)
_rin = 3.0 * _vol / _A
_rin_eq = SIZE_MIN / (2.0 * math.sqrt(6.0))
print(f"insphere radius: min {_rin.min():.3f}, 0.1st pct {_np.percentile(_rin, 0.1):.3f}, "
      f"1st pct {_np.percentile(_rin, 1):.3f}, median {_np.median(_rin):.3f} nm")
print(f"  (equilateral {SIZE_MIN:.0f} nm tet has r_in = {_rin_eq:.2f} nm; "
      f"aim for min > {0.65 * _rin_eq:.2f} nm)")
if _etype == 11:
    _X10 = _pts[_conn_full]
    _dev = _np.zeros(len(_X10))
    for _k, (_ia, _ib) in enumerate([(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)], start=4):
        _dev = _np.maximum(_dev, _np.linalg.norm(_X10[:, _k] - 0.5 * (_X10[:, _ia] + _X10[:, _ib]), axis=1))
    _ncurv = int((_dev > 1e-6).sum())
    print(f"order-2 curved Tet10: {_ncurv} curved surface tets ({100*_ncurv/len(_X10):.1f}%), "
          f"max mid-edge curvature {_dev.max():.3f} nm")
_edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
_hmax = _np.max([_np.linalg.norm(_v[:, i] - _v[:, j], axis=1) for i, j in _edges], axis=0)
_cen = _v.mean(axis=1)
_far = ((_np.abs(_cen[:, 0]) < d_PhyD_x / 2) & (_np.abs(_cen[:, 1]) < d_PhyD_y / 2)
        & (_np.abs(_cen[:, 2]) < d_PhyD_z / 2)
        & (_np.hypot(_cen[:, 1], _cen[:, 2]) > 200.0))
if _far.any():
    _h = _np.median(_hmax[_far])
    print(f"vacuum >200 nm from the wire: median longest edge {_h:.0f} nm "
          f"-> {208.0/_h:.1f} elements per 208 nm wavelength (want >= 2)")

ntet = len(_conn)
print(f"{ARGS.out}: R={R_wire} nm, total L={L_wire} nm (cyl {L_cyl} nm + 2 caps), "
      f"{ntet} {'Tet10' if _etype == 11 else 'Tet4'} elements, near-wire size ~{SIZE_MIN} nm")
gmsh.finalize()
