#!/bin/bash
set -euo pipefail

# --- Toggle "test" (10^5 steps, 30 min) or "prod" (10^8 steps, 72h) ---
MODE="${1:-test}"   # Run as: ./submit.sh test   OR   ./submit.sh prod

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

SIZES=(100 386 408 428 512 729 1000 1728 2744 4096 8000)
CORES=(4   8   8   8   10  12  12   16   24   24   48)
NUM_REPS=20

mkdir -p "${HOME}/logs" "${HOME}/run"

for i in "${!SIZES[@]}"; do
    N=${SIZES[$i]}
    NP=${CORES[$i]}
    NA=$(( N / 2 ))
    NB=$(( N - NA ))

    if (( NP <= 24 )); then
        SOCKET_DIRECTIVE="#SBATCH --sockets-per-node=1"
    else
        SOCKET_DIRECTIVE="#SBATCH --exclusive"
    fi

    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=msc_N${N}_${MODE}
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid
#SBATCH --output=${HOME}/mcswaps/logs/slurm_N${N}_%A_%a.out
#SBATCH --error=${HOME}/mcswaps/logs/slurm_N${N}_%A_%a.err
#SBATCH --array=0-$(( NUM_REPS - 1 ))
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${NP}
#SBATCH --mem-per-cpu=512M
#SBATCH --time=${WALLTIME}

set -euo pipefail

REP=\${SLURM_ARRAY_TASK_ID}
REPDIR=\$(printf "rep_%02d" "\${REP}")

# Target: \$SCRATCH/N*/rep_*/{log.lammps,traj.lammpstrj,final_config.data}
OUTDIR="\${SCRATCH}/mcswaps/N${N}"
mkdir -p "\${OUTDIR}/\${REPDIR}"

# Copy inputs into each replica's directory to prevent race conditions
cp -f "\${SLURM_SUBMIT_DIR}/master.in" "\${OUTDIR}/\${REPDIR}/master.in"
cp -f "\${SLURM_SUBMIT_DIR}/table.eopp" "\${OUTDIR}/\${REPDIR}/table.eopp"
cd "\${OUTDIR}/\${REPDIR}"

# --- Load LAMMPS & Configure Intel OpenMP Thread Pinning ---
module purge
module load lammps/22jul2025_update1-intel-2021b

export OMP_NUM_THREADS=\${SLURM_CPUS_PER_TASK}
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export KMP_BLOCKTIME=infinite

# --- Run LAMMPS (1 MPI rank x OMP_NUM_THREADS OpenMP threads) ---
srun --ntasks=1 --cpus-per-task=\${OMP_NUM_THREADS} --cpu-bind=cores \
    lmp_plgrid \
    -sf omp -pk omp \${OMP_NUM_THREADS} neigh yes \
    -in "\${OUTDIR}/\${REPDIR}/master.in" \
    -log "${HOME}/run/lammps_N${N}_\${REPDIR}.log" \
    -screen none \
    -var rep \${REP} \
    -var repdir "\${REPDIR}" \
    -var NA ${NA} \
    -var NB ${NB} \
    -var nsteps ${NSTEPS} \
    -var outdir "\${OUTDIR}"
EOF
done
