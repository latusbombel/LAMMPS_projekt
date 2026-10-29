#!/bin/bash
#SBATCH --job-name=EOPP_bench
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid-testing   # 1 h, high priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48           # whole node -> clean, uncontended timings
#SBATCH --mem-per-cpu=512M
#SBATCH --time=00:50:00
#SBATCH --output=bench_%j.out

# Needs in the submit dir: table.eopp and CHK.restart
# CHK.restart = a *condensed* state (e.g. a checkpoint.*.stage_5.restart from a
# local run), because 85% of the real run is spent in the cluster/liquid phase.
set -uo pipefail
module purge
module load lammps/22jul2025_update1-intel-2021b

cat > bench.in <<'EOF'
units           metal
atom_style      atomic
boundary        p p p
atom_modify     sort 1000 2.0
read_restart    CHK.restart
pair_style      table linear 2000
pair_coeff      1 1 table.eopp EOPP_AsAs 9.00
pair_coeff      2 2 table.eopp EOPP_GaGa 9.00
pair_coeff      1 2 table.eopp EOPP_GaAs 9.00
neighbor        2.0 bin
neigh_modify    delay 10 every 2 check yes one 3000 page 100000
timestep        0.001
thermo          5000
fix             nvt all nvt temp 1800.0 1800.0 0.1
fix             mc  all atom/swap 500 10 12345 1800.0 ke yes types 1 2
run             2000
run             10000
EOF

export OMP_PROC_BIND=close
export OMP_PLACES=cores

for BT in 0 infinite; do
  export KMP_BLOCKTIME=${BT}
  for T in 4 6 8 12 16 24; do
    export OMP_NUM_THREADS=${T}
    srun --ntasks=1 --cpus-per-task=${T} --cpu-bind=cores --exact \
         lmp_plgrid -sf omp -pk omp ${T} neigh yes -in bench.in \
         -log bench_T${T}_BT${BT}.log -screen none
    printf "blocktime=%-8s threads=%-3s  " "${BT}" "${T}"
    grep "Loop time" bench_T${T}_BT${BT}.log | tail -1
  done
done
