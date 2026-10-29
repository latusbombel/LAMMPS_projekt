#!/bin/bash
#SBATCH --job-name=EOPP_PT_1728
#SBATCH --account=plgmnsealter-cpu
#SBATCH --partition=plgrid   # TEST. For prod use: plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=20                  # 20 MPI tasks = 20 PT replicas
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=512M
#SBATCH --time=24:00:00              # TEST. For prod use e.g. 72:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err


NSTEPS=100000000        # 10^5

NA=864
NB=864
NTOT=$(( NA + NB ))
NREP=20

# Output: $SCRATCH/mc_swaps/<mode>/N1728/rep_00 ... rep_19
OUTDIR="${SCRATCH}/mc_swaps/N${NTOT}"
for r in $(seq 0 $(( NREP - 1 ))); do
    mkdir -p "$(printf "%s/rep_%02d" "${OUTDIR}" "${r}")"
done

cp master.in table.eopp "${OUTDIR}/"
cd "${OUTDIR}"

module purge
module load lammps/22jul2025_update1-intel-2021b

export OMP_NUM_THREADS=1

mpiexec -n ${NREP} lmp_plgrid -partition ${NREP}x1 \
    -in master.in \
    -log "${OUTDIR}/log.lammps" \
    -plog none \
    -pscreen none \
    -var NA ${NA} \
    -var NB ${NB} \
    -var nsteps ${NSTEPS} \
    -var outdir "${OUTDIR}"
