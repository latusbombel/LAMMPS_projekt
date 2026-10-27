#!/bin/bash

SIZES=(100 386 408 428 512 729 1000 1728 2744 4096 8000)
CORES=(1   4   4   4   5   8   10   16   24   40   48)
NUM_REPS=20
NSTEPS=100000000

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
#SBATCH --time=24:00:00

module purge
module load lammps/22jul2025_update1-intel-2021b

rep=\$SLURM_ARRAY_TASK_ID
OUTDIR=\$(printf "runs/N%d/rep_%02d" "$N" "\$rep")
mkdir -p "\$OUTDIR"

export OMP_NUM_THREADS=1

mpiexec lmp_plgrid \
    -in master.in \
    -var NA $NA \
    -var NB $NB \
    -var rep \$rep \
    -var nsteps $NSTEPS \
    -var outdir "\$OUTDIR"
EOF

done
