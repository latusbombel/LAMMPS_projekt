#!/usr/bin/env python3
"""
Topological & Geometric Isomorphism Matcher (Du et al. SI pp. 11-17)
  - Verifies species-preserving graph isomorphism (A_ref == A_sim) via NetworkX
  - Computes one-to-one mapped Bond-Angle MAE (deg)
  - Computes isotropically scaled Kabsch RMSD between atomic coordinates
"""

from itertools import combinations
import numpy as np
import networkx as nx
from networkx.algorithms import isomorphism


def check_topological_isomorphism(G_ref: nx.Graph, G_sim: nx.Graph, match_species: bool = True):
    """
    Tests whether G_ref and G_sim are topologically identical (isomorphic).
    Returns:
        is_iso (bool), mapping (dict: ref_node -> sim_node or None)
    """
    if match_species:
        node_match = isomorphism.categorical_node_match("species", 1)
        gm = isomorphism.GraphMatcher(G_ref, G_sim, node_match=node_match)
    else:
        gm = isomorphism.GraphMatcher(G_ref, G_sim)

    if gm.is_isomorphic():
        return True, gm.mapping
    return False, None


def compute_mapped_bond_angle_mae(
    G_ref: nx.Graph,
    pos_ref: np.ndarray,
    pos_sim: np.ndarray,
    mapping: dict,
) -> float:
    """
    Computes MAE_bond (in degrees) across all corresponding bond angle triplets
    (central atom i with nearest-neighbor pair j, k) using the bijection mapping.
    Exact implementation of the equation on page S12 of Du et al.
    """
    abs_diffs = []

    for i in G_ref.nodes():
        nbrs_ref = list(G_ref.neighbors(i))
        if len(nbrs_ref) < 2:
            continue

        i_sim = mapping[i]
        for j, k in combinations(nbrs_ref, 2):
            j_sim, k_sim = mapping[j], mapping[k]

            # Reference angle theta_ref(i; j, k)
            v1_ref = pos_ref[j] - pos_ref[i]
            v2_ref = pos_ref[k] - pos_ref[i]
            cos_ref = np.dot(v1_ref, v2_ref) / (np.linalg.norm(v1_ref) * np.linalg.norm(v2_ref))
            theta_ref = np.degrees(np.arccos(np.clip(cos_ref, -1.0, 1.0)))

            # Simulated mapped angle theta_sim(pi(i); pi(j), pi(k))
            v1_sim = pos_sim[j_sim] - pos_sim[i_sim]
            v2_sim = pos_sim[k_sim] - pos_sim[i_sim]
            cos_sim = np.dot(v1_sim, v2_sim) / (np.linalg.norm(v1_sim) * np.linalg.norm(v2_sim))
            theta_sim = np.degrees(np.arccos(np.clip(cos_sim, -1.0, 1.0)))

            abs_diffs.append(abs(theta_ref - theta_sim))

    return float(np.mean(abs_diffs)) if abs_diffs else np.nan


def compute_scaled_kabsch_rmsd(
    pos_ref: np.ndarray,
    pos_sim: np.ndarray,
    mapping: dict,
    allow_reflection: bool = True,
) -> float:
    """
    Aligns simulated coordinates to reference coordinates using the node bijection,
    applying optimal translation, uniform (isotropic) scaling, and Kabsch rotation
    (SI p. 15, Fig. S12).
    """
    ref_indices = sorted(mapping.keys())
    sim_indices = [mapping[i] for i in ref_indices]

    X = pos_ref[ref_indices].astype(float)
    Y = pos_sim[sim_indices].astype(float)

    # 1. Center both structures at origin
    X_c = X - np.mean(X, axis=0)
    Y_c = Y - np.mean(Y, axis=0)

    # 2. Isotropic scale normalization to account for unit-scale differences
    scale_X = np.sqrt(np.mean(np.sum(X_c ** 2, axis=1)))
    scale_Y = np.sqrt(np.mean(np.sum(Y_c ** 2, axis=1)))
    Y_scaled = Y_c * (scale_X / np.clip(scale_Y, 1e-12, None))

    # 3. Kabsch SVD rotation
    H = Y_scaled.T @ X_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.eye(3)
    if not allow_reflection and d < 0:
        S[2, 2] = -1.0
    R = Vt.T @ S @ U.T

    Y_aligned = Y_scaled @ R.T
    rmsd = np.sqrt(np.mean(np.sum((X_c - Y_aligned) ** 2, axis=1)))
    return float(rmsd)
