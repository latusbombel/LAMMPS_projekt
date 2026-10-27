#!/bin/bash
#SBATCH --job-name=test_N8000
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid-testing
#SBATCH --output=logs/test_N8000_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00

module purge
module load lammps/22jul2025_update1-intel-2021b

# Auto-detect whether the Ares module binary is 'lmp' or 'lmp_mpi'
LMP_BIN=$(which lmp 2>/dev/null || which lmp_mpi 2>/dev/null)
echo "Using LAMMPS binary: $LMP_BIN"

N=8000
NA=4000
NB=4000
rep=1
NSTEPS=100000000

OUTDIR="runs/test_N8000"
mkdir -p "$OUTDIR" logs

export OMP_NUM_THREADS=1

srun $LMP_BIN \
    -in master.in \
    -var NA $NA \
    -var NB $NB \
    -var rep $rep \
    -var nsteps $NSTEPS \
    -var outdir "$OUTDIR"
