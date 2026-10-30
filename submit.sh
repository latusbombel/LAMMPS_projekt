#!/bin/bash
#SBATCH --job-name=EOPP_MC_1728
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid
#SBATCH --array=0-19                  # For full production change to: 0-19
#SBATCH --nodes=1
#SBATCH --ntasks=1                   # 1 MPI process per replica
#SBATCH --cpus-per-task=12           # 12 OpenMP threads = 1 NUMA domain on Ares
#SBATCH --mem-per-cpu=512M
#SBATCH --time=48:00:00              # For full production change to: 72:00:00
#SBATCH --output=slurm_%A_rep%a.out
#SBATCH --error=slurm_%A_rep%a.err

set -euo pipefail

# --- System & Run Parameters ---
NSTEPS=100000000                        # For full production change to: 100000000
NA=864
NB=864
NTOT=$(( NA + NB ))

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

# --- Automatic Stage-Checkpoint Detection ---
READ_CHK=0
START_STAGE=0
CHK_FILE="none"

if [[ -f "${OUTDIR}/${REPDIR}/checkpoint.${REP}.final.restart" ]]; then
    echo "Replica ${REP} (${REPDIR}) already finished. Exiting."
    exit 0
fi

for stg in $(seq 14 -1 0); do
    CANDIDATE="${OUTDIR}/${REPDIR}/checkpoint.${REP}.stage_${stg}.restart"
    if [[ -f "${CANDIDATE}" ]]; then
        READ_CHK=1
        START_STAGE=$(( stg + 1 ))
        CHK_FILE="${CANDIDATE}"
        echo "Resuming ${REPDIR} from stage checkpoint: ${CHK_FILE} (starting stage ${START_STAGE})"
        break
    fi
done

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
    -var read_chk ${READ_CHK} \
    -var start_stage ${START_STAGE} \
    -var chk_file "${CHK_FILE}"
