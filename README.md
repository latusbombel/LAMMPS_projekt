# Molecular Dynamics Self-Assembly & Chirality in Magic-Size Semiconductor Nanoclusters (Engineering Thesis)

This repository contains the Molecular Dynamics (MD) simulation setups, cluster job and benchmarking scripts, structural analysis tools, multi-replica ensembles, and generated figures for my engineering thesis investigating **self-assembly and the structural origin of chirality in magic-size semiconductor nanoclusters (MSCs)** using **LAMMPS** with an isotropic **Oscillatory Pair Potential (OPP)** (`table.eopp`).

## Scientific & Methodological Overview

* **Interatomic Potential (OPP)**: Employs an isotropic Oscillatory Pair Potential (`table.eopp`) designed to capture tetrahedral zincblende/wurtzite formation in II–VI and III–V semiconductor systems via nearest-neighbor (A–B) and second-neighbor (A–A / B–B) interactions.
* **Self-Assembly Protocol**: Executed in LAMMPS (`master.in`) using a linear cooling ramp in the NVT ensemble (Nosé–Hoover thermostat) across independent replicas (`rep_XX`) and system sizes ($N$).
* **Size-Dependent Structural Regimes & Chirality**: Examines structural transitions from small clusters ($N \le 408$, non-bulk-like) through intermediate coexistence regimes ($428 \le N \le 4096$) to bulk-like achiral zincblende systems ($N = 8000$), evaluating topological metrics—coordination number ($\text{CN} = 4$), bond angles (ideal tetrahedral $109.47^\circ$), torsion angles (zincblende vs. chiral/frustrated motifs such as $\text{X}_{14}\text{Y}_{13}$), and structural order parameters—alongside experimentally resolved nanocluster benchmarks.

## Repository Structure & Workflow

* **LAMMPS Input & Potential**
  * `master.in`: Primary LAMMPS input script managing system setup, cooling/equilibration, thermodynamic logging, and final structure output.
  * `table.eopp`: Tabulated Oscillatory Pair Potential file used during MD runs.
* **Testing, Benchmarking & Job Submission**
  * `bench.sh`, `loc.sh`, `ppar.julia`: Benchmarking, local/test execution, and parallel/parameter helper scripts.
  * `submit.sh`, `small_submit.sh`, `submit2.sh`: Job submission scripts for smaller test/benchmark runs and larger multi-replica campaigns.
  * `ave.scpu`, `ave.time`, `scpu.ave`, `time.ave`: Aggregated timing and performance logs (`steps/CPU-s` and runtime averages) collected across test and production runs.
* **Analysis & Visualization**
  * `structure.py`: Structural post-processing script generating summary CSV files (`results/structural_summary_all_replicas.csv`, `results/structural_summary_by_size.csv`) and structural transition figures (`results/structural_transition_summary.svg`).
  * `plot_data.py`: Plotting script generating per-size thermodynamic and benchmark charts (`kinetic_energy.svg`, `potential_energy.svg`, `pressure.svg`, `temperature.svg`, `total_energy.svg`, and `steps_per_cpu_s.svg`) under `results/N*/`.
* **Simulation Ensembles (`N*/rep_XX/`)**
  * Replica directories across system sizes (`N100`, `N386`, `N408`, `N428`, `N512`, `N729`, `N1000`, `N1728`, `N2744`, `N4096`, `N8000`), each containing `log.lammps` and `final_config.data` across benchmark/test snapshots and ensemble runs.

## Testing & Verification Workflow

Before scaling up to full multi-replica production campaigns, a series of incremental tests and validation checks were performed:

1. **Setup & Sanity Tests**: Validated potential table loading (`table.eopp`), cooling/thermostat behavior in `master.in`, and output integrity (`log.lammps` and `final_config.data`) on smaller test cases and subsets (`small_submit.sh`, `loc.sh`).
2. **Performance & Scaling Tests**: Used benchmarking scripts (`bench.sh`, `ppar.julia`) and timing logs (`ave.scpu`, `ave.time`, `scpu.ave`, `time.ave`, `steps_per_cpu_s.svg`) to evaluate computational scaling and throughput from $N = 100$ up to $N = 8000$.
3. **Thermodynamic & Structural Validation**: Reviewed thermodynamic trajectories (`results/N*/*.svg`) and structural outputs (`structure.py`, `results/structural_summary_*.csv`) across multiple replicas (`rep_XX`) to check stability and consistency across size regimes.

## How to Reproduce

1. **Run LAMMPS Simulations**: Run `master.in` with `table.eopp` in LAMMPS (locally or via `bench.sh` / `loc.sh` for testing, and via `submit.sh` / `small_submit.sh` / `submit2.sh` on a compute cluster).
2. **Generate Thermodynamic & Benchmark Plots**: Execute `plot_data.py` to produce per-size `.svg` plots under `results/`.
3. **Compute Structural Metrics**: Execute `structure.py` to analyze replica configurations across sizes and export summary tables and transition plots to `results/`.

## Future Work

A key direction for future work is extending this self-assembly and chirality framework from binary (A–B) systems to **ternary semiconductor systems** to investigate whether analogous geometric frustration, symmetry breaking, chiral motifs, and size-dependent structural regimes emerge—and how compositional degrees of freedom influence structural order and chiral stability.
