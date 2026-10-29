#!/bin/bash
#SBATCH --job-name=EOPP_PT_1728_cont
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=20                  # 20 MPI tasks = 20 PT replicas
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=512M
#SBATCH --time=48:00:00              # ~10-13h needed for remaining 35M steps
#SBATCH --output=slurm_cont_%j.out
#SBATCH --error=slurm_cont_%j.err

NSTEPS=100000000        # Keep at 10^8 so stage_steps = 1,000,000

NA=864
NB=864
NTOT=$(( NA + NB ))
NREP=20

OUTDIR="${SCRATCH}/mc_swaps/N${NTOT}"

cp restart.in table.eopp "${OUTDIR}/"
cd "${OUTDIR}"

module purge
module load lammps/22jul2025_update1-intel-2021b

export OMP_NUM_THREADS=1

mpiexec -n ${NREP} lmp_plgrid -partition ${NREP}x1 \
    -in restart.in \
    -log "${OUTDIR}/log_cont.lammps" \
    -plog none \
    -pscreen none \
    -var NA ${NA} \
    -var NB ${NB} \
    -var nsteps ${NSTEPS} \
    -var outdir "${OUTDIR}"
