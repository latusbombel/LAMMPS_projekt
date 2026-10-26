#!/bin/bash
#SBATCH --job-name=msc_opp
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --array=0-219               # 11 sizes * 20 replicas = 220 tasks
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00

# 1. Define the exact transition series from Du et al.
SIZES=(100 386 408 428 512 729 1000 1728 2744 4096 8000)
NUM_REPS=20

# 2. Decode 1D SLURM_ARRAY_TASK_ID into (size_idx, rep)
size_idx=$(( SLURM_ARRAY_TASK_ID / NUM_REPS ))
rep=$(( (SLURM_ARRAY_TASK_ID % NUM_REPS) + 1 ))

N=${SIZES[$size_idx]}
NA=$(( N / 2 ))
NB=$(( N - NA ))

# Set 10^7 steps for N <= 125, or 10^8 steps for larger systems
if [ "$N" -le 125 ]; then
    NSTEPS=10000000
else
    NSTEPS=100000000
fi

OUTDIR=$(printf "runs/N%d/rep_%02d" "$N" "$rep")
mkdir -p "$OUTDIR" logs

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 3. Execute LAMMPS with command-line variables
lmp -sf omp -pk omp $SLURM_CPUS_PER_TASK \
    -in in.msc_assembly \
    -var NA $NA \
    -var NB $NB \
    -var rep $rep \
    -var nsteps $NSTEPS \
    -var outdir "$OUTDIR"
