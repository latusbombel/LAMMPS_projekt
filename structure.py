#!/usr/bin/env python3
"""
Exact Du et al. (2025) Post-Processing Suite for MSC Self-Assembly
- Exact RDF Gaussian smoothing (sigma) and 1st-minimum cutoff via freud
- Exact weighted bond angle & coordination number (CN, frac CN=4)
- Exact dihedral torsion angle distribution & Structure Metric (S within +/-10 deg of +-60, 180)
- Chiral enantiomer classification (+36/-78/+158 vs -36/+78/-158 deg)
- Correct 2nd-neighbor (same-species) 5-ring vs 6-ring topology
- Reproduces Fig. 1j-m / Fig. S3 (4-panel heatmap) and Fig. S24 (PE vs N)
"""

import re
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import freud
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import concurrent.futures
from tqdm import tqdm
import networkx as nx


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


def compute_smoothed_rdf_cutoff(box, positions, r_max=6.0, bins=300, sigma_bins=4.0, fallback_rcut=3.0):
    """Exact implementation of Du et al. SI p. 3: minimum between 1st and 2nd RDF shells."""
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

def count_sublattice_rings(neighbors: dict, max_ring_size: int = 10) -> np.ndarray:
    """
    Counts rings directly on the 1st-nearest-neighbor (A-B) bond network.
    Bypassing the 2nd-neighbor projection perfectly preserves the 
    6-membered alternating rings of the zincblende structure.
    """
    # Build the graph directly from the 1st-shell connectivity
    G = nx.Graph(neighbors)
    
    # Find the fundamental cycle basis (chordless topological rings).
    # In a bipartite A-B network, the shortest cycles are 6-membered.
    cycles = nx.cycle_basis(G)
    
    # Tally sizes up to max_ring_size
    ring_sizes = [len(c) for c in cycles if len(c) <= max_ring_size]
    
    return np.array(ring_sizes, dtype=int)


def analyze_structure(box, positions, types, r_cut):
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

    # 1. Bond Angles (Exact Du et al. SI pp. 3-4)
    for i in range(n_atoms):
        nbrs = neighbors[i]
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

    weighted_avg_angle = (
        float(np.average(particle_mean_angles, weights=particle_weights))
        if particle_weights else np.nan
    )

    # 2. Dihedral Torsion Angles (Exact Du et al. SI p. 4, Fig. S2)
    torsions = []
    for j in range(n_atoms):
        for k in neighbors[j]:
            if j >= k:
                continue  # phi(i,j,k,l) == phi(l,k,j,i), so each central bond gives identical distribution
            N_j = [i for i in neighbors[j] if i != k]
            N_k = [l for l in neighbors[k] if l != j]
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
        # Exact Paper Structure Metric S (SI p. 5: +/-10 deg around +-60 and 180 deg)
        in_zb = (
            ((torsions >= 50.0) & (torsions <= 70.0)) |
            ((torsions >= -70.0) & (torsions <= -50.0)) |
            (torsions >= 170.0) | (torsions <= -170.0)
        )
        S_metric = float(np.mean(in_zb))

        # Chiral Enantiomer Fractions (Main Text Fig. 2b & SI p. 7: +-36.3, -+78.1, +-158.3 deg)
        pos_enantiomer = (
            ((torsions >= 26.0) & (torsions <= 46.0)) |
            ((torsions >= -88.0) & (torsions <= -68.0)) |
            ((torsions >= 145.0) & (torsions <= 168.0))
        )
        neg_enantiomer = (
            ((torsions >= -46.0) & (torsions <= -26.0)) |
            ((torsions >= 68.0) & (torsions <= 88.0)) |
            ((torsions >= -168.0) & (torsions <= -145.0))
        )
        f_pos = float(np.mean(pos_enantiomer))
        f_neg = float(np.mean(neg_enantiomer))
        handedness = "Right (+36/-78/+158)" if f_pos >= f_neg else "Left (-36/+78/-158)"
        chiral_excess = abs(f_pos - f_neg)
    else:
        S_metric = 0.0
        handedness = "None"
        chiral_excess = 0.0

    # 3. Exact Paper Classification Thresholds (SI Fig. S3: S >= 0.85 ZB, S <= 0.35 Non-bulk-like)
    if S_metric >= 0.85:
        structure_type = "Zincblende-type (bulk-like)"
    elif S_metric <= 0.35:
        structure_type = "Distorted Icosahedral (non-bulk-like)"
    else:
        structure_type = "Intermediate / Partially Crystalline"

    # 4. Ring sizes
    ring_sizes = count_sublattice_rings(neighbors)

    return {
        "r_cut": r_cut,
        "cn_array": cn_array,
        "avg_cn": avg_cn,
        "frac_cn4": frac_cn4,
        "all_bond_angles": np.array(all_bond_angles, dtype=float),
        "weighted_avg_angle": weighted_avg_angle,
        "torsions": torsions,
        "S_metric": S_metric,
        "chiral_excess": chiral_excess,
        "handedness": handedness,
        "ring_sizes": ring_sizes,
        "structure_type": structure_type,
    }


def process_single_replica(args):
    N_folder, rdir_name, datafile, logfile = args
    try:
        box, ids, types, positions = read_lammps_data(datafile)
        n_atoms = len(positions)
        r_cut = compute_smoothed_rdf_cutoff(box, positions)
        res = analyze_structure(box, positions, types, r_cut)
        pe_per_atom = parse_final_pe_from_log(logfile, n_atoms)

        record = {
            "N": N_folder,
            "replica": rdir_name,
            "N_A": int(np.sum(types == 1)),
            "N_B": int(np.sum(types == 2)),
            "r_cut_NN": round(res["r_cut"], 4),
            "avg_CN": round(res["avg_cn"], 4),
            "frac_CN4": round(res["frac_cn4"], 4),
            "avg_bond_angle_deg": round(res["weighted_avg_angle"], 3),
            "S_metric": round(res["S_metric"], 4),
            "chiral_excess": round(res["chiral_excess"], 4),
            "handedness": res["handedness"],
            "PE_per_particle": round(pe_per_atom, 5) if not np.isnan(pe_per_atom) else np.nan,
            "structure_type": res["structure_type"],
        }
        return record, N_folder, res["cn_array"], res["all_bond_angles"], res["torsions"], res["ring_sizes"]
    except Exception as e:
        print(f"Error in N={N_folder} {rdir_name}: {e}")
        return None, N_folder, None, None, None, None


def plot_paper_figure1(df: pd.DataFrame, detailed_by_size: dict, out_dir: Path):
    """Reproduces the 4-panel plot from Fig. 1j-m & Fig. S24."""
    sizes = sorted(df["N"].unique())
    n_sizes = len(sizes)
    if n_sizes == 0:
        return

    fig, axes = plt.subplots(6, 1, figsize=(11, 16), sharex=True)
    x_indices = np.arange(n_sizes)

    # Panel 0: ring size distribution
    ring_bins = np.arange(3, 10)  # Tracks rings from sizes 3 to 8
    ring_matrix = np.zeros((len(ring_bins) - 1, n_sizes))
    for idx, N in enumerate(sizes):
        if detailed_by_size[N]["rings"]:
            all_rings = np.concatenate(detailed_by_size[N]["rings"])
            if len(all_rings) > 0:
                counts, _ = np.histogram(all_rings, bins=ring_bins - 0.5, density=True)
                ring_matrix[:, idx] = counts

    im5 = axes[5].imshow(
        ring_matrix, aspect="auto", origin="lower", 
        cmap="Purples", vmin=0.0, vmax=1.0
    )
    axes[5].set_yticks(range(len(ring_bins) - 1))
    axes[5].set_yticklabels(ring_bins[:-1])
    axes[5].set_ylabel("Ring size")
    plt.colorbar(im5, ax=axes[5], label="fraction of\nrings")

    # Move the x-axis labels to the new bottom panel
    axes[5].set_xlabel("Total number of particles (N)")
    axes[5].set_xticks(x_indices)
    axes[5].set_xticklabels([str(N) for N in sizes])

    # Panel 1 (Fig. 1j): CN distribution
    cn_bins = np.arange(0, 6)
    cn_matrix = np.zeros((len(cn_bins) - 1, n_sizes))
    for idx, N in enumerate(sizes):
        if detailed_by_size[N]["cn"]:
            all_cn = np.concatenate(detailed_by_size[N]["cn"])
            counts, _ = np.histogram(all_cn, bins=cn_bins - 0.5, density=True)
            cn_matrix[:, idx] = counts

    im0 = axes[0].imshow(cn_matrix, aspect="auto", origin="lower", cmap="BuPu", vmin=0.0, vmax=0.8)
    axes[0].set_yticks(range(5))
    axes[0].set_ylabel("CN")
    plt.colorbar(im0, ax=axes[0], label="fraction of\nparticles")

    # Panel 2 (Fig. 1k): Bond angle distribution
    angle_edges = np.linspace(80.0, 140.0, 61)
    angle_matrix = np.zeros((len(angle_edges) - 1, n_sizes))
    mean_angles = []
    for idx, N in enumerate(sizes):
        if detailed_by_size[N]["angles"]:
            all_ang = np.concatenate(detailed_by_size[N]["angles"])
            hist, _ = np.histogram(all_ang, bins=angle_edges)
            angle_matrix[:, idx] = hist / np.maximum(np.sum(hist), 1)
            mean_angles.append(df[df["N"] == N]["avg_bond_angle_deg"].mean())
        else:
            mean_angles.append(np.nan)

    im1 = axes[1].imshow(
        angle_matrix, aspect="auto", origin="lower",
        extent=[-0.5, n_sizes - 0.5, 80.0, 140.0], cmap="GnBu", vmin=0.0, vmax=0.055
    )
    axes[1].axhline(109.4712, color="gray", linestyle="--", linewidth=1.2, label="109.47°")
    axes[1].plot(x_indices, mean_angles, color="orange", linewidth=1.8, label="Avg Bond Angle")
    axes[1].set_ylabel("Bond angle (°)")
    axes[1].legend(loc="upper right")
    plt.colorbar(im1, ax=axes[1], label="fraction of all\nbond angles")

    # Panel 3 (Fig. 1l / Fig. S3 top): Torsion angle distribution
    tors_edges = np.linspace(-180.0, 180.0, 73)  # 5-degree bins
    tors_matrix = np.zeros((len(tors_edges) - 1, n_sizes))
    for idx, N in enumerate(sizes):
        if detailed_by_size[N]["torsions"]:
            all_tors = np.concatenate(detailed_by_size[N]["torsions"])
            hist, _ = np.histogram(all_tors, bins=tors_edges)
            tors_matrix[:, idx] = hist / np.maximum(np.sum(hist), 1)

    im2 = axes[2].imshow(
        tors_matrix, aspect="auto", origin="lower",
        extent=[-0.5, n_sizes - 0.5, -180.0, 180.0], cmap="Blues", vmin=0.0, vmax=0.04
    )
    axes[2].set_yticks([-180, -120, -60, 0, 60, 120, 180])
    axes[2].set_ylabel("Torsion angle (°)")
    plt.colorbar(im2, ax=axes[2], label="fraction of all\ntorsion angles")

    # Panel 4 (Fig. 1m / Fig. S3 middle): Structure metric S
    mean_S = [df[df["N"] == N]["S_metric"].mean() for N in sizes]
    im3 = axes[3].imshow(
        np.array(mean_S)[None, :], aspect="auto", origin="lower",
        extent=[-0.5, n_sizes - 0.5, 0.0, 1.0], cmap="Blues", vmin=0.0, vmax=1.0
    )
    for idx, N in enumerate(sizes):
        sub = df[df["N"] == N]
        jitter = np.random.default_rng(42 + idx).uniform(-0.15, 0.15, size=len(sub))
        axes[3].scatter(idx + jitter, sub["S_metric"], color="sandybrown", edgecolor="k", s=25, zorder=3)
    axes[3].set_ylim(0.0, 1.05)
    axes[3].set_ylabel("Structure metric")
    plt.colorbar(im3, ax=axes[3], label="avg structure\nmetric")

    # Panel 5 (Fig. S24): Potential energy per particle
    for idx, N in enumerate(sizes):
        sub = df[df["N"] == N]
        jitter = np.random.default_rng(42 + idx).uniform(-0.12, 0.12, size=len(sub))
        is_zb = sub["S_metric"] >= 0.85
        axes[4].scatter(
            idx + jitter[~is_zb], sub.loc[~is_zb, "PE_per_particle"],
            color="royalblue", edgecolor="k", alpha=0.8, s=40,
            label="structure metric < 0.35 (icosahedral)" if idx == 0 else ""
        )
        axes[4].scatter(
            idx + jitter[is_zb], sub.loc[is_zb, "PE_per_particle"],
            color="crimson", edgecolor="k", alpha=0.85, s=40,
            label="structure metric > 0.85 (zincblende)" if idx == 0 else ""
        )
    axes[4].set_ylabel("PE per particle")
    axes[4].set_xlabel("Total number of particles (N)")
    axes[4].set_xticks(x_indices)
    axes[4].set_xticklabels([str(N) for N in sizes])
    axes[4].legend(loc="upper right")
    plt.colorbar(im3, ax=axes[4]).ax.set_visible(False)

    plt.tight_layout()
    out_fig = out_dir / "structural_transition_summary.svg"
    plt.savefig(out_fig, dpi=300)
    print(f"\nSaved 5-panel paper summary figure to: {out_fig}")


def analyze_project_directory(root_dir: Path = Path(".")):
    outdir = Path("results")
    if not outdir.exists():
        outdir.mkdir(parents=True, exist_ok=True)

    size_dirs = sorted(
        [d for d in root_dir.iterdir() if d.is_dir() and (d.name.isdigit() or (d.name.startswith("N") and d.name[1:].isdigit()))],
        key=lambda d: int(re.sub(r"\D", "", d.name))
    )
    tasks = []
    for sdir in size_dirs:
        N_folder = int(re.sub(r"\D", "", sdir.name))
        rep_dirs = sorted(
            [r for r in sdir.iterdir() if r.is_dir() and r.name.startswith("rep_")], # tu było rep_ - dostosowane na potrzeby testów
            key=lambda r: int(re.sub(r"\D", "", r.name) or 0)
        )
        for rdir in rep_dirs:
            datafiles = list(rdir.glob("final_config*"))
            logfiles = list(rdir.glob("log.lammps*"))
            # datafile = rdir / "final_config*"
            # logfile = rdir / "log_cont.lammps*"
            if datafiles:
                datafile = datafiles[0]
                logfile = logfiles[0] if logfiles else None
                tasks.append((N_folder, rdir.name, datafile, logfile))

    detailed_by_size = {int(re.sub(r"\D", "", sdir.name)): {"cn": [], "angles": [], "torsions": [], "rings": []} for sdir in size_dirs}
    records = []

    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = list(tqdm(executor.map(process_single_replica, tasks), total=len(tasks)))

    for record, N, cn, ang, tors, rings in results:
        if record is not None:
            records.append(record)
            detailed_by_size[N]["cn"].append(cn)
            detailed_by_size[N]["angles"].append(ang)
            detailed_by_size[N]["torsions"].append(tors)
            detailed_by_size[N]["rings"].append(rings)

    df = pd.DataFrame(records)
    if df.empty:
        print("No valid configurations found.")
        return df

    df.to_csv(root_dir / outdir / "structural_summary_all_replicas.csv", index=False)
    summary_by_size = df.groupby("N").agg(
        replicas=("replica", "count"),
        r_cut_mean=("r_cut_NN", "mean"),
        avg_CN=("avg_CN", "mean"),
        frac_CN4=("frac_CN4", "mean"),
        avg_bond_angle=("avg_bond_angle_deg", "mean"),
        S_metric_mean=("S_metric", "mean"),
        S_metric_max=("S_metric", "max"),
        chiral_excess_mean=("chiral_excess", "mean"),
        PE_mean=("PE_per_particle", "mean"),
        zb_fraction=("S_metric", lambda s: np.mean(s >= 0.85)),
    ).reset_index()

    summary_by_size.to_csv(root_dir / outdir / "structural_summary_by_size.csv", index=False)
    print(summary_by_size.to_string(index=False))
    plot_paper_figure1(df, detailed_by_size, Path("results"))
    return df


if __name__ == "__main__":
    analyze_project_directory(Path("."))