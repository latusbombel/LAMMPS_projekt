#!/usr/bin/env python3
"""
Multithreaded Structural Post-Processing Suite for MSCs
Utilizes ProcessPoolExecutor for parallel processing and tqdm for progress tracking.
"""

import os
import re
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import freud
import networkx as nx
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import concurrent.futures
from tqdm import tqdm


def read_lammps_data(filepath: Path):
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
            parts = clean.split()
            xlo, xhi = float(parts[0]), float(parts[1])
        elif clean.endswith("ylo yhi"):
            parts = clean.split()
            ylo, yhi = float(parts[0]), float(parts[1])
        elif clean.endswith("zlo zhi"):
            parts = clean.split()
            zlo, zhi = float(parts[0]), float(parts[1])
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
            if count > 0: break
            continue
        parts = clean.split()
        if len(parts) < 5:
            if count > 0: break
            continue
        ids[count] = int(parts[0])
        types[count] = int(parts[1])
        positions[count, 0] = float(parts[2])
        positions[count, 1] = float(parts[3])
        positions[count, 2] = float(parts[4])
        count += 1
        if count == n_atoms: break

    order = np.argsort(ids)
    Lx, Ly, Lz = xhi - xlo, yhi - ylo, zhi - zlo
    box = freud.box.Box(Lx=Lx, Ly=Ly, Lz=Lz)

    center_shift = np.array([0.5 * (xlo + xhi), 0.5 * (ylo + yhi), 0.5 * (zlo + zhi)])
    positions_centered = box.wrap(positions[order] - center_shift)

    return box, ids[order], types[order], positions_centered


def parse_final_pe_from_log(logpath: Path, n_atoms: int) -> float:
    if not logpath.exists():
        return np.nan

    with open(logpath, "r", errors="ignore") as f:
        lines = f.readlines()

    pe_col = None
    last_pe = np.nan
    in_thermo = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Step"):
            headers = stripped.split()
            for col_idx, h in enumerate(headers):
                if h.lower() in ("pe", "poteng"):
                    pe_col = col_idx
                    in_thermo = True
                    break
            continue

        if in_thermo:
            if stripped.startswith("Loop time") or not stripped:
                in_thermo = False
                continue
            parts = stripped.split()
            if pe_col is not None and len(parts) > pe_col:
                try:
                    int(parts[0])
                    last_pe = float(parts[pe_col])
                except ValueError:
                    in_thermo = False

    if np.isnan(last_pe):
        return np.nan

    if abs(last_pe) > 50.0 and n_atoms > 1:
        return last_pe / n_atoms
    return last_pe


def compute_smoothed_rdf_cutoff(box, positions, r_max=6.0, bins=300, sigma_bins=4.0, fallback_rcut=3.2):
    rdf = freud.density.RDF(bins=bins, r_max=r_max)
    rdf.compute(system=(box, positions))
    r = rdf.bin_centers
    g_raw = rdf.rdf
    g_smooth = gaussian_filter1d(g_raw, sigma=sigma_bins)
    peaks, _ = find_peaks(g_smooth, distance=15, prominence=0.05 * np.max(g_smooth))

    if len(peaks) >= 2:
        p1, p2 = peaks[0], peaks[1]
        min_idx = p1 + np.argmin(g_smooth[p1 : p2 + 1])
        r_cut = float(r[min_idx])
    elif len(peaks) == 1:
        p1 = peaks[0]
        mask = (r > r[p1]) & (r <= 4.0)
        if np.any(mask):
            r_cut = float(r[mask][np.argmin(g_smooth[mask])])
        else:
            r_cut = fallback_rcut
    else:
        r_cut = fallback_rcut

    return r_cut

def compute_cn_and_bond_angles(box, positions, types, r_cut):
    n_atoms = len(positions)
    aq = freud.locality.AABBQuery(box, positions)
    nlist = aq.query(positions, dict(r_max=r_cut, exclude_ii=True)).toNeighborList()

    neighbors = {i: [] for i in range(n_atoms)}
    for i, j in zip(nlist.query_point_indices, nlist.point_indices):
        neighbors[int(i)].append(int(j))

    cn_array = np.array([len(neighbors[i]) for i in range(n_atoms)], dtype=int)
    avg_cn = float(np.mean(cn_array)) if n_atoms > 0 else 0.0
    frac_cn4 = float(np.mean(cn_array == 4)) if n_atoms > 0 else 0.0

    all_bond_angles = []
    particle_mean_angles = []
    particle_weights = []
    tetrahedral_q = []

    # 1. Compute Bond Angles and q4
    for i in range(n_atoms):
        nbrs = neighbors[i]
        k = len(nbrs)
        if k < 2:
            continue

        vecs = box.wrap(positions[nbrs] - positions[i])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        unit_vecs = vecs / np.clip(norms, 1e-12, None)

        angles_i = []
        cosines_i = []
        for idx1, idx2 in combinations(range(k), 2):
            cos_theta = float(np.clip(np.dot(unit_vecs[idx1], unit_vecs[idx2]), -1.0, 1.0))
            cosines_i.append(cos_theta)
            angles_i.append(np.degrees(np.arccos(cos_theta)))

        w_i = len(angles_i)
        particle_mean_angles.append(np.mean(angles_i))
        particle_weights.append(w_i)
        all_bond_angles.extend(angles_i)

        if k == 4:
            q_i = 1.0 - (3.0 / 8.0) * sum((c + 1.0 / 3.0) ** 2 for c in cosines_i)
            tetrahedral_q.append(q_i)

    weighted_avg_angle = float(np.average(particle_mean_angles, weights=particle_weights)) if particle_weights else np.nan
    mean_q4 = float(np.mean(tetrahedral_q)) if len(tetrahedral_q) > 0 else 0.0

    # 2. Compute the Paper's Torsion Structure Metric (S)
    torsions = []
    for j in range(n_atoms):
        for k in neighbors[j]:
            if j >= k: continue  # Evaluate each bond only once
            
            N_j = [i for i in neighbors[j] if i != k]
            N_k = [l for l in neighbors[k] if l != j]
            if not N_j or not N_k: continue
            
            b1 = box.wrap(positions[k] - positions[j])
            b1_norm = np.linalg.norm(b1)
            if b1_norm < 1e-8: continue
            b1_hat = b1 / b1_norm
            
            for i in N_j:
                for l in N_k:
                    if i == l: continue
                    
                    b0 = box.wrap(positions[i] - positions[j])
                    b2 = box.wrap(positions[l] - positions[k])
                    
                    # Project onto plane perpendicular to central bond b1
                    v = b0 - np.dot(b0, b1_hat) * b1_hat
                    w = b2 - np.dot(b2, b1_hat) * b1_hat
                    
                    y = np.dot(np.cross(b1_hat, v), w)
                    x = np.dot(v, w)
                    torsions.append(np.degrees(np.arctan2(y, x)))

    if torsions:
        torsions = np.array(torsions)
        # S metric: Fraction of torsion angles within +/- 10 degrees of Zincblende peaks (60, -60, 180/-180)
        in_zb_window = (
            ((torsions >= 50) & (torsions <= 70)) |
            ((torsions >= -70) & (torsions <= -50)) |
            (torsions >= 170) | (torsions <= -170)
        )
        S_metric = np.mean(in_zb_window)
    else:
        S_metric = 0.0

    # 3. Structure Classification (S >= 0.85 is Zincblende, S < 0.35 is Icosahedral)
    if S_metric >= 0.85:
        structure_type = "Zincblende-type (bulk-like)"
    elif S_metric <= 0.35:
        structure_type = "Distorted Icosahedral (non-bulk-like)"
    else:
        structure_type = "Coexistence / Unresolved"

    return {
        "r_cut": r_cut,
        "cn_array": cn_array,
        "avg_cn": avg_cn,
        "frac_cn4": frac_cn4,
        "all_bond_angles": np.array(all_bond_angles, dtype=float),
        "weighted_avg_angle": weighted_avg_angle,
        "mean_q4": mean_q4,
        "n_rings_5": 0,          # Deprecated for performance
        "n_rings_6": 0,          # Deprecated for performance
        "ring6_ratio": S_metric, # Reusing column to export Torsion Metric (S)
        "structure_type": structure_type,
    }

def process_single_replica(args):
    """Worker function for multiprocessing pool."""
    N_folder, rdir_name, datafile, logfile = args
    try:
        box, ids, types, positions = read_lammps_data(datafile)
        n_atoms = len(positions)
        n_A = int(np.sum(types == 1))
        n_B = int(np.sum(types == 2))

        r_cut = compute_smoothed_rdf_cutoff(box, positions)
        res = compute_cn_and_bond_angles(box, positions, types, r_cut)
        pe_per_atom = parse_final_pe_from_log(logfile, n_atoms)

        record = {
            "N": N_folder,
            "replica": rdir_name,
            "N_A": n_A,
            "N_B": n_B,
            "r_cut_NN": round(res["r_cut"], 4),
            "avg_CN": round(res["avg_cn"], 4),
            "frac_CN4": round(res["frac_cn4"], 4),
            "avg_bond_angle_deg": round(res["weighted_avg_angle"], 3),
            "mean_q4": round(res["mean_q4"], 4),
            "n_rings_5": res["n_rings_5"],
            "n_rings_6": res["n_rings_6"],
            "ring6_ratio": round(res["ring6_ratio"], 4),
            "PE_per_particle": round(pe_per_atom, 5) if not np.isnan(pe_per_atom) else np.nan,
            "structure_type": res["structure_type"],
        }
        return record, N_folder, res["cn_array"], res["all_bond_angles"]
    except Exception as e:
        return None, N_folder, None, None


def analyze_project_directory(root_dir: Path = Path(".")):
    size_dirs = sorted([d for d in root_dir.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda d: int(d.name))
    tasks = []
    
    for sdir in size_dirs:
        N_folder = int(sdir.name)
        rep_dirs = sorted([r for r in sdir.iterdir() if r.is_dir() and r.name.startswith("rep_")], 
                          key=lambda r: int(re.sub(r"\D", "", r.name) or 0))
        for rdir in rep_dirs:
            datafile = rdir / "final_config.data"
            logfile = rdir / "log.lammps"
            if datafile.exists():
                tasks.append((N_folder, rdir.name, datafile, logfile))

    records = []
    detailed_by_size = {int(sdir.name): {"cn": [], "angles": []} for sdir in size_dirs}

    print(f"Submitting {len(tasks)} replica trajectories across parallel workers...")
    
    # Utilizing hardware threads for multiprocessing
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = list(tqdm(executor.map(process_single_replica, tasks), total=len(tasks)))

    for record, N, cn, ang in results:
        if record is not None:
            records.append(record)
            detailed_by_size[N]["cn"].append(cn)
            detailed_by_size[N]["angles"].append(ang)

    df = pd.DataFrame(records)
    if df.empty:
        print("No valid configurations processed.")
        return df

    df.to_csv(root_dir / "structural_summary_all_replicas.csv", index=False)
    print("\n=== Per-Size Averaged Structural Metrics ===")
    
    summary_by_size = df.groupby("N").agg(
        replicas=("replica", "count"),
        r_cut_mean=("r_cut_NN", "mean"),
        avg_CN=("avg_CN", "mean"),
        frac_CN4=("frac_CN4", "mean"),
        avg_bond_angle=("avg_bond_angle_deg", "mean"),
        mean_q4=("mean_q4", "mean"),
        ring6_ratio=("ring6_ratio", "mean"),
        PE_mean=("PE_per_particle", "mean"),
        zb_fraction=("structure_type", lambda s: np.mean(s == "Zincblende-type (bulk-like)")),
    ).reset_index()
    
    summary_by_size.to_csv(root_dir / "structural_summary_by_size.csv", index=False)
    print(summary_by_size.to_string(index=False))

    plot_structural_evolution(df, detailed_by_size, root_dir)
    return df


def plot_structural_evolution(df: pd.DataFrame, detailed_by_size: dict, out_dir: Path):
    sizes = sorted(df["N"].unique())
    n_sizes = len(sizes)
    if n_sizes == 0: return

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    x_indices = np.arange(n_sizes)

    cn_bins = np.arange(0, 7)
    cn_matrix = np.zeros((len(cn_bins) - 1, n_sizes))
    
    for idx, N in enumerate(sizes):
        if len(detailed_by_size[N]["cn"]) > 0:
            all_cn = np.concatenate(detailed_by_size[N]["cn"])
            counts, _ = np.histogram(all_cn, bins=cn_bins - 0.5, density=True)
            cn_matrix[:, idx] = counts

    im0 = axes[0].imshow(cn_matrix, aspect="auto", origin="lower", cmap="BuPu", vmin=0.0, vmax=0.85)
    axes[0].set_yticks(range(6))
    axes[0].set_yticklabels([str(c) for c in range(6)])
    axes[0].set_ylabel("CN")
    axes[0].set_title("Structural Evolution Across Cluster Sizes (Parallelized)")
    plt.colorbar(im0, ax=axes[0], label="Fraction of particles")

    angle_edges = np.linspace(80.0, 140.0, 61)
    angle_centers = 0.5 * (angle_edges[:-1] + angle_edges[1:])
    angle_matrix = np.zeros((len(angle_centers), n_sizes))
    mean_angles = []

    for idx, N in enumerate(sizes):
        if len(detailed_by_size[N]["angles"]) > 0:
            all_ang = np.concatenate(detailed_by_size[N]["angles"])
            hist, _ = np.histogram(all_ang, bins=angle_edges)
            angle_matrix[:, idx] = hist / np.maximum(np.sum(hist), 1)
            mean_angles.append(df[df["N"] == N]["avg_bond_angle_deg"].mean())
        else:
            mean_angles.append(np.nan)

    im1 = axes[1].imshow(angle_matrix, aspect="auto", origin="lower", extent=[-0.5, n_sizes - 0.5, 80.0, 140.0], cmap="GnBu", vmin=0.0, vmax=0.06)
    axes[1].axhline(109.4712, color="black", linestyle="--", linewidth=1.2, label="109.47° (Ideal ZB)")
    axes[1].plot(x_indices, mean_angles, color="darkorange", marker="o", linewidth=1.8, label="Avg Bond Angle")
    axes[1].set_ylabel("Bond angle (°)")
    axes[1].legend(loc="upper right", frameon=True)
    plt.colorbar(im1, ax=axes[1], label="Fraction of bond angles")

    for idx, N in enumerate(sizes):
        sub = df[df["N"] == N]
        jitter = np.random.default_rng(42 + idx).uniform(-0.12, 0.12, size=len(sub))
        is_zb = sub["structure_type"] == "Zincblende-type (bulk-like)"

        axes[2].scatter(idx + jitter[~is_zb], sub.loc[~is_zb, "PE_per_particle"], color="royalblue", edgecolor="k", alpha=0.8, s=45, label="Non-bulk-like (icosahedral)" if idx == 0 else "")
        axes[2].scatter(idx + jitter[is_zb], sub.loc[is_zb, "PE_per_particle"], color="crimson", edgecolor="k", alpha=0.85, s=45, label="Zincblende-type" if idx == 0 else "")

    axes[2].set_ylabel("Potential energy per particle")
    axes[2].set_xlabel("Total number of particles (N)")
    axes[2].set_xticks(x_indices)
    axes[2].set_xticklabels([str(N) for N in sizes])
    axes[2].grid(True, linestyle=":", alpha=0.4)
    axes[2].legend(loc="upper right")
    plt.colorbar(im1, ax=axes[2]).ax.set_visible(False)

    plt.tight_layout()
    out_fig = out_dir / "structural_transition_summary.png"
    plt.savefig(out_fig, dpi=300)
    print(f"\nSaved figure to: {out_fig}")


if __name__ == "__main__":
    analyze_project_directory(Path("."))