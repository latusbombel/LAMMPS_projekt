#!/bin/bash
set -euo pipefail

# --- Toggle "test" (10^5 steps, 30 min) or "prod" (10^8 steps, 72h) ---
MODE="${1:-test}"

if [[ "${MODE}" == "test" ]]; then
    NSTEPS=100000
    WALLTIME="00:30:00"
elif [[ "${MODE}" == "prod" ]]; then
    NSTEPS=100000000
    WALLTIME="72:00:00"
else
    echo "Usage: $0 [test|prod]"
    exit 1
fi

# Exactly 5 replicas per system
NUM_REPS=5

# System sizes and optimized perfect-divisor thread counts
SIZES=(100 386 408 428 512 729 1000 1728 2744 4096 8000)
CORES=(2   4   4   4   4   4   8    8    8    12   12)

mkdir -p "${HOME}/prod/logs" "${HOME}/prod/run" "${SCRATCH}/prod"

for i in "${!SIZES[@]}"; do
    N=${SIZES[$i]}
    NP=${CORES[$i]}
    NA=$(( N / 2 ))
    NB=$(( N - NA ))

    # Generate and submit array batch script per system size
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=msc_N${N}_${MODE}
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid
#SBATCH --output=${HOME}/prod/logs/slurm_N${N}_%A_%a.out
#SBATCH --error=${HOME}/prod/logs/slurm_N${N}_%A_%a.err
#SBATCH --array=0-$(( NUM_REPS - 1 ))
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=${NP}
#SBATCH --hint=nomultithread
#SBATCH --mem-per-cpu=512M
#SBATCH --time=${WALLTIME}

set -euo pipefail

REP=\${SLURM_ARRAY_TASK_ID}
REPDIR=\$(printf "rep_%02d" "\${REP}")

OUTDIR="\${SCRATCH}/prod/N${N}"
mkdir -p "\${OUTDIR}/\${REPDIR}"

# Copy inputs to prevent array race conditions
cp -f "\${SLURM_SUBMIT_DIR}/master.in" "\${OUTDIR}/\${REPDIR}/master.in"
cp -f "\${SLURM_SUBMIT_DIR}/table.eopp" "\${OUTDIR}/\${REPDIR}/table.eopp"
cd "\${OUTDIR}/\${REPDIR}"

# --- Load LAMMPS & Configure Hardware Pinning ---
module purge
module load lammps/22jul2025_update1-intel-2021b

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OMP_DYNAMIC=false
export OMP_PROC_BIND=close
export OMP_PLACES=cores

# --- Run LAMMPS ---
# --exact ensures srun perfectly bounds to the array task's allocated CPU mask
srun --exact --ntasks=1 --cpus-per-task=\${OMP_NUM_THREADS} \\
	--cpu-bind=cores lmp_plgrid \\
    -sf omp -pk omp \${OMP_NUM_THREADS} neigh yes \\
    -in "\${OUTDIR}/\${REPDIR}/master.in" \\
    -log "${HOME}/prod/run/N${N}_\${REPDIR}.log" \\
    -screen none \\
    -var rep \${REP} -var repdir "\${REPDIR}" \\
    -var NA ${NA} -var NB ${NB} \\
    -var nsteps ${NSTEPS} \\
    -var outdir "\${OUTDIR}"
EOF
done

echo "All systems submitted! (5 replicas each)"
