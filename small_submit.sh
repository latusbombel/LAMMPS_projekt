#!/bin/bash
#SBATCH --job-name=msc_N1728_small
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid
#SBATCH --output=/net/people/plgrid/plgklatusek/improv/logs/slurm_N1728_%A_%a.out
#SBATCH --error=/net/people/plgrid/plgklatusek/improv/logs/slurm_N1728_%A_%a.err
#SBATCH --array=0-19
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --sockets-per-node=1
#SBATCH --mem-per-cpu=512M
#SBATCH --time=24:00:00


set -euo pipefail

# --- System & Run Parameters ---
N=1728
NSTEPS=1000000
NA=$(( N / 2 ))
NB=$(( N - NA ))

REP=${SLURM_ARRAY_TASK_ID}
REPDIR=$(printf "rep_%02d" "${REP}")

# Same layout as submit.sh: ${SCRATCH}/mcswaps/N1728/rep_00 ... rep_19
OUTDIR="${SCRATCH}/mcswaps/N${N}"
mkdir -p "${OUTDIR}/${REPDIR}" "${HOME}/run"

# Copy inputs into each replica's directory to prevent race conditions
cp -f "${SLURM_SUBMIT_DIR}/master.in"   "${OUTDIR}/${REPDIR}/master.in"
cp -f "${SLURM_SUBMIT_DIR}/table.eopp"  "${OUTDIR}/${REPDIR}/table.eopp"
cd "${OUTDIR}/${REPDIR}"

# --- Load LAMMPS & Configure Intel OpenMP Thread Pinning ---
module purge
module load lammps/22jul2025_update1-intel-2021b

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export KMP_BLOCKTIME=infinite

# --- Run LAMMPS (1 MPI rank x OMP_NUM_THREADS OpenMP threads) ---
srun --ntasks=1 --cpus-per-task=${OMP_NUM_THREADS} --cpu-bind=cores \
    lmp_plgrid \
    -sf omp -pk omp ${OMP_NUM_THREADS} neigh yes \
    -in "${OUTDIR}/${REPDIR}/master.in" \
    -log "${HOME}/run/lammps_N${N}_${REPDIR}.log" \
    -screen none \
    -var rep ${REP} \
    -var repdir "${REPDIR}" \
    -var NA ${NA} \
    -var NB ${NB} \
    -var nsteps ${NSTEPS} \
    -var outdir "${OUTDIR}"
