"""
make_dimer_mesh.py — Build a curved order-2 Tet10 mesh of an end-to-end
silver nanowire dimer separated by a tight nanogap (default 5 nm).

Demonstrates the extreme multiscale element-size ratio (r_max / r_min ~ 80-120)
typical of plasmonic nanogap antennas where 4-5 tier Multirate AB3 Local Time
Stepping (LTS) provides major speedups over global time stepping.

Usage:
    python scripts/make_dimer_mesh.py dimer_5nm.msh --gap 5.0
"""
import argparse
import math
import numpy as np


def build_dimer_mesh(out_path="dimer_5nm.msh", R=15.0, L_each=600.0, gap=5.0,
                     hx=1200.0, hy=600.0, hz=900.0,
                     h_gap=1.8, h_wire=5.0, h_far=75.0, mesh_order=2):
    """Build dimer mesh in micrometers (matching make_mesh.py / solver.read_tets)."""
    import gmsh

    # Convert all nm dimensions to um (solver.read_tets scales um -> nm by 1000x)
    S = 1e-3
    R_u = R * S; L_u = L_each * S; gap_u = gap * S
    hx_u = hx * S; hy_u = hy * S; hz_u = hz * S
    hg_u = h_gap * S; hw_u = h_wire * S; hf_u = h_far * S

    gmsh.initialize()
    gmsh.option.setNumber("General.NumThreads", 0)
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("ag_nanowire_dimer")

    def add_revolved_capsule(x_left, x_right):
        """Revolve a half-stadium profile around the x-axis for a seam-free capsule."""
        xc_l = x_left + R_u
        xc_r = x_right - R_u
        p0 = gmsh.model.occ.addPoint(x_left, 0.0, 0.0)
        p1 = gmsh.model.occ.addPoint(xc_l, R_u, 0.0)
        p2 = gmsh.model.occ.addPoint(xc_r, R_u, 0.0)
        p3 = gmsh.model.occ.addPoint(x_right, 0.0, 0.0)
        pc_l = gmsh.model.occ.addPoint(xc_l, 0.0, 0.0)
        pc_r = gmsh.model.occ.addPoint(xc_r, 0.0, 0.0)

        a1 = gmsh.model.occ.addCircleArc(p0, pc_l, p1)
        l1 = gmsh.model.occ.addLine(p1, p2)
        a2 = gmsh.model.occ.addCircleArc(p2, pc_r, p3)
        l2 = gmsh.model.occ.addLine(p3, p0)
        loop = gmsh.model.occ.addCurveLoop([a1, l1, a2, l2])
        surf = gmsh.model.occ.addPlaneSurface([loop])
        rev = gmsh.model.occ.revolve([(2, surf)], 0, 0, 0, 1, 0, 0, 2.0 * math.pi)
        vols = [t for (d, t) in rev if d == 3]
        return vols[0]

    half_gap = 0.5 * gap_u
    w_left = add_revolved_capsule(-(half_gap + L_u), -half_gap)
    w_right = add_revolved_capsule(half_gap, half_gap + L_u)
    box = gmsh.model.occ.addBox(-hx_u, -hy_u, -hz_u, 2.0 * hx_u, 2.0 * hy_u, 2.0 * hz_u)

    out_vols, _ = gmsh.model.occ.fragment([(3, box)], [(3, w_left), (3, w_right)])
    gmsh.model.occ.synchronize()

    # Classify metal vs vacuum volumes by bounding box (in um)
    metal_vols = []
    vac_vols = []
    for d, tag in out_vols:
        if d != 3:
            continue
        bb = gmsh.model.getBoundingBox(3, tag)
        if (bb[3] - bb[0]) < 1.2 * L_u and (bb[4] - bb[1]) < 4.0 * R_u:
            metal_vols.append(tag)
        else:
            vac_vols.append(tag)

    gmsh.model.addPhysicalGroup(3, metal_vols, 1, name="silver")
    gmsh.model.addPhysicalGroup(3, vac_vols, 2, name="vacuum")

    # Surface tags on the two nanowires for smooth size grading + tight nanogap field
    wire_surfs = set()
    for mv in metal_vols:
        for _, st in gmsh.model.getBoundary([(3, mv)], oriented=False):
            wire_surfs.add(abs(st))

    f_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", sorted(wire_surfs))
    gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 80)

    f_wire = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f_wire, "InField", f_dist)
    gmsh.model.mesh.field.setNumber(f_wire, "SizeMin", hw_u)
    gmsh.model.mesh.field.setNumber(f_wire, "SizeMax", hf_u)
    gmsh.model.mesh.field.setNumber(f_wire, "DistMin", 15.0 * S)
    gmsh.model.mesh.field.setNumber(f_wire, "DistMax", 280.0 * S)

    # Extra refinement inside and immediately around the 5 nm nanogap at the origin
    f_gap = gmsh.model.mesh.field.add("Ball")
    gmsh.model.mesh.field.setNumber(f_gap, "VIn", hg_u)
    gmsh.model.mesh.field.setNumber(f_gap, "VOut", hf_u)
    gmsh.model.mesh.field.setNumber(f_gap, "Radius", 28.0 * S)
    gmsh.model.mesh.field.setNumber(f_gap, "Thickness", 60.0 * S)
    gmsh.model.mesh.field.setNumber(f_gap, "XCenter", 0.0)
    gmsh.model.mesh.field.setNumber(f_gap, "YCenter", 0.0)
    gmsh.model.mesh.field.setNumber(f_gap, "ZCenter", 0.0)

    f_min = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_wire, f_gap])
    gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

    gmsh.option.setNumber("Mesh.Algorithm", 6)          # Frontal-Delaunay 2D
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)       # Parallel HXT 3D
    gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
    gmsh.option.setNumber("Mesh.ElementOrder", int(mesh_order))
    if mesh_order >= 2:
        gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)

    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.optimize("Gmsh")
    gmsh.model.mesh.optimize("Netgen")
    gmsh.model.mesh.optimize("Relocate3D")
    if mesh_order >= 2:
        gmsh.model.mesh.setOrder(int(mesh_order))
        gmsh.model.mesh.optimize("HighOrder")

    # Report element counts & insphere ratio
    etype = 11 if mesh_order == 2 else 4
    _, _, nt = gmsh.model.mesh.getElementsByType(etype)
    nc = 10 if mesh_order == 2 else 4
    n_tets = len(nt) // nc
    print(f"dimer mesh '{out_path}': R={R} nm, 2 x L={L_each} nm, gap={gap} nm, "
          f"{n_tets} {'Tet10' if mesh_order == 2 else 'Tet4'}s", flush=True)

    gmsh.write(out_path)
    gmsh.finalize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", nargs="?", default="dimer_5nm.msh")
    ap.add_argument("--R", type=float, default=15.0)
    ap.add_argument("--L-each", type=float, default=600.0)
    ap.add_argument("--gap", type=float, default=5.0)
    ap.add_argument("--h-gap", type=float, default=1.8)
    ap.add_argument("--h-wire", type=float, default=5.0)
    ap.add_argument("--h-far", type=float, default=75.0)
    ap.add_argument("--mesh-order", type=int, default=2)
    a = ap.parse_args()
    build_dimer_mesh(a.out, R=a.R, L_each=a.L_each, gap=a.gap,
                     h_gap=a.h_gap, h_wire=a.h_wire, h_far=a.h_far,
                     mesh_order=a.mesh_order)
