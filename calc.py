import os
import freud
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from ase.io import read
import itertools
import multiprocessing as mp

def load_system(filename, timestep=-1):
    # Parse the LAMMPS dump.
    atoms = read(filename, format='lammps-data', index=timestep)
    atoms.wrap()
    return atoms
# def load_system(filename, timestep=-1):
#     # 'lammps-dump' automatically reads the exact fluctuating box for that specific NPT timestep
#     atoms = read(filename, format='lammps-dump-text', index=timestep)
#     atoms.wrap()
#     return atoms

def analyze_angles(box, positions, types, r_max=2.8):
    """Calculates bond angles strictly on the 1x1x1 unit cell."""
    aq = freud.locality.AABBQuery(box, positions)
    nlist = aq.query(positions, dict(r_max=r_max, exclude_ii=True)).toNeighborList()
    
    angles = []
    center_types = []
    
    for i in range(len(positions)):
        neighbors = nlist.point_indices[nlist.query_point_indices == i]
        if len(neighbors) < 2:
            continue
            
        vecs = box.wrap(positions[neighbors] - positions[i])
        vecs /= np.linalg.norm(vecs, axis=-1)[:, np.newaxis]
        
        for v1, v2 in itertools.combinations(vecs, 2):
            cosine = np.clip(np.dot(v1, v2), -1.0, 1.0)
            angle_deg = np.arccos(cosine) * 180.0 / np.pi
            angles.append(angle_deg)
            center_types.append(types[i])
            
    return np.array(angles), np.array(center_types)

# --- Global initializer for multiprocessing to avoid Pickling overhead ---
def init_worker(shared_edges):
    global G_worker
    G_worker = nx.Graph()
    G_worker.add_edges_from(shared_edges)

def _find_cycles_worker(args):
    """
    Uses King's shortest-path ring definition with safety checks for isolated atoms.
    """
    node, max_len = args
    cycles = []
    
    # FIX 1: Safely ignore isolated atoms (0 bonds) that aren't in the graph
    if node not in G_worker:
        return cycles
        
    neighbors = list(G_worker.neighbors(node))
    if len(neighbors) < 2:
        return cycles
        
    # Isolate the central node's edges to restore them later
    edges_to_restore = [(node, neighbor) for neighbor in neighbors]
    
    # Temporarily remove the central node to force paths around the ring perimeter
    G_worker.remove_node(node)
    
    # FIX 2: try...finally guarantees the node is restored even if an error occurs,
    # preventing corrupted multiprocessing workers.
    try:
        for n1, n2 in itertools.combinations(neighbors, 2):
            try:
                # Find the length of the shortest path between the two neighbors
                length = nx.shortest_path_length(G_worker, source=n1, target=n2)
                
                # Total ring size = path length + 2
                if length + 2 <= max_len:
                    paths = list(nx.all_shortest_paths(G_worker, source=n1, target=n2))
                    for p in paths:
                        cycles.append([node] + p)
            except nx.NetworkXNoPath:
                continue
    finally:
        # Restore the node and its edges for the next worker task
        G_worker.add_node(node)
        G_worker.add_edges_from(edges_to_restore)
        
    return cycles

def analyze_rings_supercell(atoms, r_max=2.8, max_ring_size=8):
    """Creates a 3x3x3 supercell and finds unique primitive rings."""
    N_orig = len(atoms)
    
    # 1. Create 3x3x3 supercell
    super_atoms = atoms * (3, 3, 3)
    box_super = freud.box.Box.from_matrix(super_atoms.cell.array)
    pos_super = super_atoms.positions
    
    # Track original atom indices. ASE duplicates sequentially, so np.tile works perfectly.
    orig_indices = np.tile(np.arange(N_orig), 27)
    
    # The center cell in a 3x3x3 grid (0-26) is always index 13.
    center_offset = 13 * N_orig
    center_nodes = list(range(center_offset, center_offset + N_orig))
    
    # 2. Compute topology on the supercell
    aq = freud.locality.AABBQuery(box_super, pos_super)
    nlist = aq.query(pos_super, dict(r_max=r_max, exclude_ii=True)).toNeighborList()
    edges = list(zip(nlist.query_point_indices.tolist(), nlist.point_indices.tolist()))
    
    # 3. Parallelized execution of bounded DFS
    unique_original_rings = set()
    worker_args = [(node, max_ring_size) for node in center_nodes]
    
    # Using multiprocessing Pool to utilize all available CPU cores (OpenMP equivalent)
    with mp.Pool(processes=mp.cpu_count(), initializer=init_worker, initargs=(edges,)) as pool:
        results = pool.map(_find_cycles_worker, worker_args)
        
    # 4. Map supercell rings back to original unit cell to prevent double counting
    for node_cycles in results:
        for cycle in node_cycles:
            # Map supercell node IDs to the original 1x1x1 unit cell IDs
            orig_cycle = tuple(sorted([orig_indices[n] for n in cycle]))
            unique_original_rings.add(orig_cycle)
            
    ring_sizes = [len(r) for r in unique_original_rings]
    return np.array(ring_sizes)

# =====================================================================
# Execution & Plotting
# =====================================================================
if __name__ == '__main__':
    # normal data:
    # Load system
    filename = "final_config.data"
    # filename = "restart/final_1K_relaxed_cf8.data"
    # filename = "restart/swapped_system.data"
    # filename = "trj/swapped.lammpstrj"
    # filename = "data/final_1K_relaxed.data"
    atoms = load_system(filename)
    box_orig = freud.box.Box.from_matrix(atoms.cell.array)
    
    # Calculate angles on the 1x1x1 cell
    angles, center_types = analyze_angles(box_orig, atoms.positions, np.array(atoms.get_chemical_symbols()), r_max=2.5)
    
    # Calculate rings on the 3x3x3 supercell (optimized)
    # ring_sizes = analyze_rings_supercell(atoms, r_max=2.8, max_ring_size=10)
    
    # Print and Plot results
    output_dir = "results"
    # os.makedirs(output_dir, exist_ok=True)
    
    # print("--- Ring Ratios ---")
    # total_rings = len(ring_sizes)
    # if total_rings > 0:
    #     for i in range(1, 10):
    #         ring_ratio = np.sum(ring_sizes == i) / total_rings
    #         print(f"{i}-atom ring ratio = {ring_ratio:.4f}")
    # else:
    #     print("No rings found.")
        
    # Ring Size Plot
    # fig, ax = plt.subplots(figsize=(6, 4))
    # ax.set_title("Ring Size Distribution")
    # ax.set_xlabel("Ring size (atoms)")
    # ax.set_ylabel("Count")
    # ax.hist(ring_sizes, bins=np.arange(0.5, 10.5, 1), edgecolor='black', alpha=0.7)

    # img_filepath = os.path.join(output_dir, "ring_relaxed_cf136.svg")
    # # img_filepath = os.path.join(output_dir, "ring_relaxed_cf8.svg")
    # # img_filepath = os.path.join(output_dir, "ring.svg")
    # plt.savefig(img_filepath, format='svg', bbox_inches='tight')
    # print(f"Figure saved to {img_filepath}")
    # plt.close(fig)
    
    # Angle Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_title("Bond Angle Distribution")
    ax.set_xlabel("Angle (degrees)")
    ax.set_ylabel("Count")
    ax.hist(angles, bins=50, range=(0, 180), edgecolor='black', alpha=0.7)
    
    img_filepath = os.path.join(output_dir, "bond_relaxed_cf136.svg")
    # img_filepath = os.path.join(output_dir, "bond_relaxed_cf8.svg")
    # img_filepath = os.path.join(output_dir, "bond.svg")
    # plt.savefig(img_filepath, format='svg', bbox_inches='tight')
    print(f"Figure saved to {img_filepath}")
    plt.close(fig)

    # --- Additional Setting: Combined Plot ---
    fig_combined, ax_combined = plt.subplots(1, 2, figsize=(12, 4))
    
    # Left Plot: Ring Size
    # ax_combined[0].set_title("Ring Size Distribution")
    # ax_combined[0].set_xlabel("Ring size (atoms)")
    # ax_combined[0].set_ylabel("Count")
    # ax_combined[0].hist(ring_sizes, bins=np.arange(0.5, 10.5, 1), edgecolor='black', alpha=0.7)
    
    # Right Plot: Angle Distribution
    ax_combined[1].set_title("Bond Angle Distribution")
    ax_combined[1].set_xlabel("Angle (degrees)")
    ax_combined[1].set_ylabel("Count")
    ax_combined[1].hist(angles, bins=50, range=(0, 180), edgecolor='black', alpha=0.7)
    
    # Adjust spacing between plots
    plt.tight_layout()
    
    # Save the combined figure
    img_filepath_combined = os.path.join(output_dir, "combined_cf136.svg")
    # plt.savefig(img_filepath_combined, format='svg', bbox_inches='tight')
    print(f"Combined figure saved to {img_filepath_combined}")
    plt.show()
    plt.close(fig_combined)
    
    # temper data:
    # for j in range(0,8):
    #     # Load system
    #     filename = f"data/final_1K_relaxed_{j}.data"
    #     atoms = load_system(filename)
    #     box_orig = freud.box.Box.from_matrix(atoms.cell.array)
        
    #     # Calculate angles on the 1x1x1 cell
    #     angles, center_types = analyze_angles(box_orig, atoms.positions, np.array(atoms.get_chemical_symbols()), r_max=2.8)
        
    #     # Calculate rings on the 3x3x3 supercell (optimized)
    #     ring_sizes = analyze_rings_supercell(atoms, r_max=2.8, max_ring_size=10)
        
    #     # Print and Plot results
    #     output_dir = "results"
    #     os.makedirs(output_dir, exist_ok=True)
        
    #     print("--- Ring Ratios ---")
    #     total_rings = len(ring_sizes)
    #     if total_rings > 0:
    #         for i in range(1, 10):
    #             ring_ratio = np.sum(ring_sizes == i) / total_rings
    #             print(f"{i}-atom ring ratio = {ring_ratio:.4f}")
    #     else:
    #         print("No rings found.")
            
    #     # Ring Size Plot
    #     fig, ax = plt.subplots(figsize=(6, 4))
    #     ax.set_title("Ring Size Distribution")
    #     ax.set_xlabel("Ring size (atoms)")
    #     ax.set_ylabel("Count")
    #     ax.hist(ring_sizes, bins=np.arange(0.5, 10.5, 1), edgecolor='black', alpha=0.7)
        
    #     img_filepath = os.path.join(output_dir, f"ring_{j}.svg")
    #     plt.savefig(img_filepath, format='svg', bbox_inches='tight')
    #     print(f"Figure saved to {img_filepath}")
    #     plt.close(fig)
        
    #     # Angle Plot
    #     fig, ax = plt.subplots(figsize=(6, 4))
    #     ax.set_title("Bond Angle Distribution")
    #     ax.set_xlabel("Angle (degrees)")
    #     ax.set_ylabel("Count")
    #     ax.hist(angles, bins=50, range=(0, 180), edgecolor='black', alpha=0.7)
        
    #     img_filepath = os.path.join(output_dir, f"bond_{j}.svg")
    #     plt.savefig(img_filepath, format='svg', bbox_inches='tight')
    #     print(f"Figure saved to {img_filepath}")
    #     plt.close(fig)