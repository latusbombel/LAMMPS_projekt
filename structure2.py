#!/usr/bin/env python3
"""
Exact Du et al. (2025) Core & X14Y13 Icosahedral Motif Analyzer (structure2.py)
- Uses your exact read_lammps_data() and compute_smoothed_rdf_cutoff() from structure.py
- Isolates fully coordinated core atoms (CN = 4) vs. surface atoms
- Constructs the 2nd-neighbor (same-species) sublattice graph to detect exact 13-atom Y_13
  icosahedral cores (1 center + 12 shell vertices with 30 edges / 5-regular connectivity)
  and reconstructs the full X_n Y_13 distorted icosahedral motif
- Evaluates core-only bond angles, dihedral torsion angles, Structure Metric (S),
  and chordless 5- vs. 6-membered rings
- Supports --export-motif to write unwrapped Y13 and X_nY13 .xyz files around the center atom for OVITO
- Parallelized across input files via ProcessPoolExecutor (--workers / -j)
- CLI usage: python3 structure2.py N*/rep*/final_config.data --export-motif
"""

import argparse
import os
import sys
from pathlib import Path
from itertools import combinations
import concurrent.futures
import numpy as np
import pandas as pd
import freud
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import networkx as nx
import matplotlib.pyplot as plt


def read_lammps_data(filepath: Path):
    """Exact LAMMPS data reader from structure.py (preserves box bounds & ID sorting)."""
    with open(filepath, "r") as f:
        lines = f.readlines()

    n_atoms = 0
    xlo = xhi = ylo = yhi = zlo = zhi = 0.0
    atoms_start = None

    for idx, line in enumerate(lines):
        clean = line.split("#")[0].strip()
        if not clean:
            continue
        if clean.endswith("atoms"):
            n_atoms = int(clean.split()[0])
        elif clean.endswith("xlo xhi"):
            xlo, xhi = map(float, clean.split()[:2])
        elif clean.endswith("ylo yhi"):
            ylo, yhi = map(float, clean.split()[:2])
        elif clean.endswith("zlo zhi"):
            zlo, zhi = map(float, clean.split()[:2])
        elif clean.startswith("Atoms"):
            atoms_start = idx + 1
            break

    if atoms_start is None or n_atoms == 0:
        raise ValueError(f"Could not parse Atoms section in {filepath}")

    ids = np.zeros(n_atoms, dtype=int)
    types = np.zeros(n_atoms, dtype=int)
    positions = np.zeros((n_atoms, 3), dtype=float)

    count = 0
    for line in lines[atoms_start:]:
        clean = line.split("#")[0].strip()
        if not clean:
            if count > 0:
                break
            continue
        parts = clean.split()
        if len(parts) < 5:
            if count > 0:
                break
            continue
        ids[count] = int(parts[0])
        types[count] = int(parts[1])
        positions[count, 0] = float(parts[2])
        positions[count, 1] = float(parts[3])
        positions[count, 2] = float(parts[4])
        count += 1
        if count == n_atoms:
            break

    order = np.argsort(ids)
    Lx, Ly, Lz = xhi - xlo, yhi - ylo, zhi - zlo
    box = freud.box.Box(Lx=Lx, Ly=Ly, Lz=Lz)

    center_shift = np.array([0.5 * (xlo + xhi), 0.5 * (ylo + yhi), 0.5 * (zlo + zhi)])
    positions_centered = box.wrap(positions[order] - center_shift)

    return box, ids[order], types[order], positions_centered


def compute_smoothed_rdf_cutoff(box, positions, r_max=6.0, bins=300, sigma_bins=4.0, fallback_rcut=3.0):
    """Exact Du et al. SI p. 3: Gaussian-smoothed RDF 1st minimum between 1st and 2nd shells."""
    rdf = freud.density.RDF(bins=bins, r_max=r_max)
    rdf.compute(system=(box, positions))
    r = rdf.bin_centers
    g_smooth = gaussian_filter1d(rdf.rdf, sigma=sigma_bins)
    peaks, _ = find_peaks(g_smooth, distance=15, prominence=0.05 * np.max(g_smooth))

    if len(peaks) >= 2:
        p1, p2 = peaks[0], peaks[1]
        min_idx = p1 + np.argmin(g_smooth[p1 : p2 + 1])
        r_cut = float(r[min_idx])
    elif len(peaks) == 1:
        p1 = peaks[0]
        mask = (r > r[p1]) & (r <= 4.0)
        r_cut = float(r[mask][np.argmin(g_smooth[mask])]) if np.any(mask) else fallback_rcut
    else:
        r_cut = fallback_rcut

    return float(np.clip(r_cut, 2.4, 3.5))


def build_neighbor_graphs(box, positions, types, r_cut):
    """
    Builds:
      1) G1: 1st-nearest-neighbor (A-B tetrahedral bond) graph
      2) G2: 2nd-nearest-neighbor (same-species sublattice) graph via shared 1st neighbors
    """
    n_atoms = len(positions)
    aq = freud.locality.AABBQuery(box, positions)
    nlist = aq.query(positions, dict(r_max=r_cut, exclude_ii=True)).toNeighborList()

    G1 = nx.Graph()
    G1.add_nodes_from(range(n_atoms))
    for i, j in zip(nlist.query_point_indices, nlist.point_indices):
        if int(i) < int(j):
            G1.add_edge(int(i), int(j))

    G2 = nx.Graph()
    G2.add_nodes_from(range(n_atoms))
    for mid in range(n_atoms):
        nbrs = list(G1.neighbors(mid))
        for u, v in combinations(nbrs, 2):
            if types[u] == types[v]:
                G2.add_edge(u, v)

    return G1, G2


def find_x14y13_icosahedra(G1, G2, types):
    """
    Finds exact 13-atom Y_13 icosahedra in the same-species 2nd-neighbor sublattice G2
    and reconstructs the X_n Y_13 distorted icosahedral motif (Du et al., 2025).
    """
    exact_motifs = []
    near_centers = 0

    for c in G2.nodes():
        nbrs = set(G2.neighbors(c))
        deg = len(nbrs)
        if deg < 12:
            continue

        found_shell = None
        if deg == 12:
            sub_edges = sum(1 for u, v in combinations(nbrs, 2) if G2.has_edge(u, v))
            if sub_edges == 30 and all(len(set(G2.neighbors(u)) & nbrs) == 5 for u in nbrs):
                found_shell = sorted(nbrs)
            elif sub_edges >= 27:
                near_centers += 1
        elif deg <= 15:
            for sub in combinations(nbrs, 12):
                sub_set = set(sub)
                sub_edges = sum(1 for u, v in combinations(sub, 2) if G2.has_edge(u, v))
                if sub_edges == 30 and all(len(set(G2.neighbors(u)) & sub_set) == 5 for u in sub):
                    found_shell = sorted(sub)
                    break

        if found_shell is not None:
            y_atoms = set(found_shell) | {c}
            x_atoms = sorted([
                x for x in G1.nodes()
                if types[x] != types[c] and len(set(G1.neighbors(x)) & y_atoms) >= 2
            ])
            x_inner_tetra = [x for x in x_atoms if len(set(G1.neighbors(x)) & y_atoms) == 4]
            exact_motifs.append({
                "center_atom": int(c),
                "center_type": int(types[c]),
                "Y13_atoms": sorted(y_atoms),
                "X_bridging_atoms": x_atoms,
                "n_X": len(x_atoms),
                "n_X_inner_CN4": len(x_inner_tetra),
                "total_motif_atoms": len(y_atoms) + len(x_atoms),
            })

    return exact_motifs, near_centers


def export_motif_xyz(filepath: Path, box, ids, types, positions, motif: dict, motif_idx: int, out_dir: Path):
    """
    Unwraps Y13 and X_nY13 atoms relative to the icosahedral center atom using minimum-image
    box wrapping and writes two .xyz files for clean visualization in OVITO.
    """
    c = motif["center_atom"]
    center_pos = positions[c]
    y_indices = motif["Y13_atoms"]
    x_indices = motif["X_bridging_atoms"]

    type_symbols = {1: "Ga", 2: "As"}

    def write_xyz(indices, suffix, role_tag):
        rel_coords = box.wrap(positions[indices] - center_pos)
        out_path = out_dir / f"{filepath.parent.parent.name}_{filepath.parent.name}_motif{motif_idx}_c{ids[c]}_{suffix}.xyz"
        with open(out_path, "w") as f:
            f.write(f"{len(indices)}\n")
            f.write(
                f"Unwrapped {role_tag} from {filepath} | center_id={ids[c]} (0-idx={c}) | "
                f"Y13_ids={[int(ids[i]) for i in y_indices]} | X_ids={[int(ids[i]) for i in x_indices]}\n"
            )
            for idx, xyz in zip(indices, rel_coords):
                t = int(types[idx])
                sym = type_symbols.get(t, f"T{t}")
                role = "CENTER" if idx == c else ("Y_SHELL" if idx in y_indices else "X_BRIDGE")
                f.write(f"{sym:3s} {xyz[0]:14.6f} {xyz[1]:14.6f} {xyz[2]:14.6f}  # type={t} id={ids[idx]} {role}\n")
        return out_path

    out_dir.mkdir(parents=True, exist_ok=True)
    y13_path = write_xyz(y_indices, "Y13", "Y13_icosahedron")
    full_path = write_xyz(sorted(set(y_indices) | set(x_indices)), f"X{motif['n_X']}Y13", f"X{motif['n_X']}Y13_cage")
    return y13_path, full_path


def compute_angles_and_torsions(box, positions, G1, atom_subset=None):
    """
    Computes bond angles (weighted & flat) and dihedral torsion angles + S metric
    either globally or strictly restricted to an atom_subset (e.g., CN=4 core or X14Y13 motif).
    """
    if atom_subset is None:
        target_nodes = set(G1.nodes())
    else:
        target_nodes = set(atom_subset)

    all_bond_angles = []
    particle_mean_angles = []
    particle_weights = []

    for i in target_nodes:
        nbrs = list(G1.neighbors(i))
        k = len(nbrs)
        if k < 2:
            continue
        vecs = box.wrap(positions[nbrs] - positions[i])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        unit_vecs = vecs / np.clip(norms, 1e-12, None)

        angles_i = []
        for idx1, idx2 in combinations(range(k), 2):
            cos_theta = float(np.clip(np.dot(unit_vecs[idx1], unit_vecs[idx2]), -1.0, 1.0))
            angles_i.append(np.degrees(np.arccos(cos_theta)))

        particle_mean_angles.append(np.mean(angles_i))
        particle_weights.append(len(angles_i))
        all_bond_angles.extend(angles_i)

    weighted_angle = (
        float(np.average(particle_mean_angles, weights=particle_weights))
        if particle_weights else np.nan
    )

    torsions = []
    for j in target_nodes:
        for k in G1.neighbors(j):
            if k not in target_nodes or j >= k:
                continue
            N_j = [i for i in G1.neighbors(j) if i != k and i in target_nodes]
            N_k = [l for l in G1.neighbors(k) if l != j and l in target_nodes]
            if not N_j or not N_k:
                continue

            b1 = box.wrap(positions[k] - positions[j])
            b1_norm = np.linalg.norm(b1)
            if b1_norm < 1e-8:
                continue
            b1_hat = b1 / b1_norm

            for i in N_j:
                for l in N_k:
                    if i == l:
                        continue
                    b0 = box.wrap(positions[i] - positions[j])
                    b2 = box.wrap(positions[l] - positions[k])
                    v = b0 - np.dot(b0, b1_hat) * b1_hat
                    w = b2 - np.dot(b2, b1_hat) * b1_hat
                    y = np.dot(np.cross(b1_hat, v), w)
                    x = np.dot(v, w)
                    torsions.append(np.degrees(np.arctan2(y, x)))

    torsions = np.array(torsions, dtype=float)
    if len(torsions) > 0:
        in_zb = (
            ((torsions >= 50.0) & (torsions <= 70.0)) |
            ((torsions >= -70.0) & (torsions <= -50.0)) |
            (torsions >= 170.0) | (torsions <= -170.0)
        )
        S_metric = float(np.mean(in_zb))
    else:
        S_metric = np.nan

    return np.array(all_bond_angles), weighted_angle, torsions, S_metric


def count_core_rings(G1, core_atoms):
    """Counts chordless 5-membered and 6-membered rings on the CN=4 core subgraph."""
    G_core = G1.subgraph(core_atoms)
    cycles = nx.cycle_basis(G_core)
    r5 = sum(1 for c in cycles if len(c) == 5)
    r6 = sum(1 for c in cycles if len(c) == 6)
    return r5, r6


def system_name(path: Path):
    parent = path.resolve().parent
    return parent.parent.name


def analyze_file_worker(task_args):
    """Worker function for parallel per-file analysis; returns formatted report lines and record."""
    fstr, custom_cutoff, export_motif, motif_idx, export_dir = task_args
    filepath = Path(fstr)
    sys_lbl = system_name(filepath)
    lines = []

    try:
        box, ids, types, positions = read_lammps_data(filepath)
        n_atoms = len(positions)
        r_cut = float(custom_cutoff) if custom_cutoff is not None else compute_smoothed_rdf_cutoff(box, positions)

        G1, G2 = build_neighbor_graphs(box, positions, types, r_cut)
        cn_array = np.array([G1.degree(i) for i in range(n_atoms)])
        core_atoms = {i for i in range(n_atoms) if cn_array[i] == 4}

        _, global_angle, _, global_S = compute_angles_and_torsions(box, positions, G1, atom_subset=None)
        core_angles, core_angle, _, core_S = compute_angles_and_torsions(box, positions, G1, atom_subset=core_atoms)
        r5, r6 = count_core_rings(G1, core_atoms)

        motifs, near_centers = find_x14y13_icosahedra(G1, G2, types)

        motif_angle = np.nan
        motif_S = np.nan
        if motifs:
            m0 = motifs[0]
            m_atoms = set(m0["Y13_atoms"]) | set(m0["X_bridging_atoms"])
            _, motif_angle, _, motif_S = compute_angles_and_torsions(box, positions, G1, atom_subset=m_atoms)

        if global_S >= 0.85:
            phase = "Zincblende (bulk-like)"
        elif global_S <= 0.35:
            phase = "Distorted Icosahedral (non-bulk-like)"
        else:
            phase = "Intermediate"

        lines.append(f"--- {filepath} ---")
        lines.append(f"  Phase: {phase} | r_cut (RDF 1st min): {r_cut:.3f} A | CN=4 core: {len(core_atoms)}/{n_atoms} ({100*len(core_atoms)/n_atoms:.1f}%)")
        lines.append(
            f"  Structure Metric S -> Global: {global_S:.4f} | Core (CN=4): {core_S:.4f}"
            + (f" | Inside X14Y13 motif: {motif_S:.4f}" if motifs else "")
        )
        lines.append(
            f"  Mean Bond Angle    -> Global: {global_angle:.2f} deg | Core (CN=4): {core_angle:.2f} deg (std {np.std(core_angles):.2f})"
            + (f" | X14Y13 motif: {motif_angle:.2f} deg" if motifs else "")
        )
        lines.append(f"  Core Rings (CN=4)  -> 5-rings: {r5} | 6-rings: {r6}")
        lines.append(f"  Icosahedral Motifs -> Exact Y13 cores found: {len(motifs)} (near-icosahedral centers: {near_centers})")
        for idx, m in enumerate(motifs[:3]):
            lines.append(
                f"    * Motif #{idx+1}: Center atom {m['center_atom']} (LAMMPS ID {ids[m['center_atom']]}, type {m['center_type']}) "
                f"+ 12 shell Y + {m['n_X']} bridging X ({m['n_X_inner_CN4']} inner CN=4) = X_{m['n_X']}Y_13"
            )

        if export_motif and motifs:
            if 0 <= motif_idx < len(motifs):
                chosen = motifs[motif_idx]
                y13_xyz, full_xyz = export_motif_xyz(filepath, box, ids, types, positions, chosen, motif_idx, export_dir)
                lines.append(f"    [Exported] Y13 core -> {y13_xyz}")
                lines.append(f"    [Exported] Full cage -> {full_xyz}")
            else:
                lines.append(f"    [Warning] --motif-index {motif_idx} out of range (0..{len(motifs)-1}); skipping export.")

        record = {
            "file": str(filepath),
            "N": n_atoms,
            "r_cut": round(r_cut, 4),
            "frac_CN4": round(len(core_atoms) / n_atoms, 4),
            "global_S": round(global_S, 4),
            "core_S": round(core_S, 4) if not np.isnan(core_S) else np.nan,
            "global_angle": round(global_angle, 3),
            "core_angle": round(core_angle, 3) if not np.isnan(core_angle) else np.nan,
            "core_angle_std": round(float(np.std(core_angles)), 3) if len(core_angles) > 0 else np.nan,
            "core_5rings": r5,
            "core_6rings": r6,
            "exact_Y13_icosahedra": len(motifs),
            "near_icosahedra": near_centers,
            "phase": phase,
        }
        return sys_lbl, lines, record, None

    except Exception as e:
        return sys_lbl, [], None, f"ERROR processing {filepath}: {e}"


def plot_icosahedra_histogram(records, output_path="results/icosahedra_histogram.svg"):
    df = pd.DataFrame(records)
    # Filter only systems where motifs were found
    df_motifs = df[(df['exact_Y13_icosahedra'] > 0) | (df['near_icosahedra'] > 0)].copy()
    
    if df_motifs.empty:
        print("No icosahedral motifs found to plot.")
        return

    # Extract numeric size and group by System
    df_motifs['Size'] = df_motifs['file'].str.extract(r'N(\d+)').astype(int)
    df_motifs['System'] = 'N' + df_motifs['Size'].astype(str)
    
    summary = df_motifs.groupby('System').agg({
        'Size': 'first',
        'exact_Y13_icosahedra': 'sum',
        'near_icosahedra': 'sum'
    }).sort_values('Size')
    
    # FIX: Reset the index so 'System' becomes a regular column again
    summary = summary.reset_index()

    plt.figure(figsize=(10, 6))
    bar_width = 0.6
    x_pos = range(len(summary))

    plt.bar(x_pos, summary['near_icosahedra'], width=bar_width, color='royalblue', alpha=0.3, 
            label='Near-icosahedral centers')
    plt.bar(x_pos, summary['exact_Y13_icosahedra'], width=bar_width, color='royalblue', alpha=1.0, 
            label='Exact Y13 cores')

    plt.xticks(x_pos, summary['System'])
    plt.xlabel('System Size', fontsize=12)
    plt.ylabel('Total Motifs Found', fontsize=12)
    plt.title('Occurrence of icosahedral motifs', fontsize=14)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved histogram to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Parallel Core & X14Y13 Icosahedral Motif Analyzer based on structure.py")
    parser.add_argument("data_files", nargs="+", help="One or more LAMMPS data files (e.g. N*/rep*/final_config.data)")
    parser.add_argument("--cutoff", type=float, default=None, help="Optional fixed cutoff (default: auto RDF 1st minimum)")
    parser.add_argument("--csv", type=str, default=None, help="Optional output CSV path (e.g. results/core_icosahedra_summary.csv)")
    parser.add_argument("--export-motif", action="store_true", help="Export unwrapped Y13 and X_nY13 .xyz files for OVITO")
    parser.add_argument("--motif-index", type=int, default=0, help="Which detected motif index to export (default: 0)")
    parser.add_argument("--motif-dir", type=str, default="results/motifs", help="Directory for exported motif .xyz files")
    parser.add_argument(
        "-j", "--workers", type=int, default=min(12, os.cpu_count() or 1),
        help="Number of parallel worker processes (default: min(12, cpu_count))"
    )
    args = parser.parse_args()

    export_dir = Path(args.motif_dir)
    if args.export_motif:
        export_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (fstr, args.cutoff, args.export_motif, args.motif_index, export_dir)
        for fstr in args.data_files
    ]

    workers = max(1, min(args.workers, len(tasks)))
    records = []

    if workers == 1:
        ordered_results = [analyze_file_worker(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            ordered_results = list(executor.map(analyze_file_worker, tasks))

    prev_sys = None
    for sys_lbl, lines, rec, err in ordered_results:
        if prev_sys is None:
            print(f"==== System: {sys_lbl} ====")
        elif sys_lbl != prev_sys:
            print("\n" + "=" * 60)
            print(f"==== System: {sys_lbl} ====")
        else:
            print("-" * 60)
        prev_sys = sys_lbl

        if err:
            print(err, file=sys.stderr)
            print(err)
        else:
            for line in lines:
                print(line)
            if rec is not None:
                records.append(rec)

    print("=" * 60)

    plot_icosahedra_histogram(records)

    if args.csv and records:
        out_csv = Path(args.csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(out_csv, index=False)
        print(f"Saved summary CSV to {out_csv}")


if __name__ == "__main__":
    main()