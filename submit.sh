# --- System & Run Parameters ---
SIZES=(100 386 408 428 512 729 1000 1728 2744 4096 8000)
CORES=(1   3   4   4   5   8   10   12   24   40   48)
NUM_REPS=20
NSTEPS=100000000                        # For test 10^5 for prod 10^8

mkdir -p logs

for i in "${!SIZES[@]}"; do
    N=${SIZES[$i]}
    NP=${CORES[$i]}
    NA=$(( N / 2 ))
    NB=$(( N - NA ))

    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=msc_N${N}
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid
#SBATCH --output=logs/slurm_N${N}_%A_%a.out
#SBATCH --array=1-${NUM_REPS}
#SBATCH --nodes=1
#SBATCH --ntasks=${NP}
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00

set -euo pipefail

REP=${SLURM_ARRAY_TASK_ID}
REPDIR=$(printf "rep_%02d" "${REP}")

# Directory hierarchy: ${SCRATCH}/mc_swaps/N1728/rep_00 ... rep_19
OUTDIR="${SCRATCH}/mc_swaps/N${NTOT}"
mkdir -p "${OUTDIR}/${REPDIR}"

# Copy inputs into each replica's directory to prevent race conditions
cp -f "${SLURM_SUBMIT_DIR}/master.in" "${OUTDIR}/${REPDIR}/master.in"
cp -f "${SLURM_SUBMIT_DIR}/table.eopp" "${OUTDIR}/${REPDIR}/table.eopp"
cd "${OUTDIR}/${REPDIR}"

# --- Load LAMMPS & Configure Intel OpenMP Thread Pinning ---
module purge
module load lammps/22jul2025_update1-intel-2021b

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export KMP_BLOCKTIME=infinite

# --- Run LAMMPS with Intel MPI (-n 1) + OpenMP (-sf omp -pk omp) ---
mpiexec -n 1 lmp_plgrid \
    -sf omp -pk omp ${OMP_NUM_THREADS} neigh yes \
    -in "${OUTDIR}/${REPDIR}/master.in" \
    -log none \
    -screen none \
    -var rep ${REP} \
    -var repdir "${REPDIR}" \
    -var NA ${NA} \
    -var NB ${NB} \
    -var nsteps ${NSTEPS} \
    -var outdir "${OUTDIR}" \

EOF
done
