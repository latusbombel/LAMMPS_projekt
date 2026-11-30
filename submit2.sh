#!/bin/bash
set -euo pipefail

# ============================================================================
#  submit.sh — Ares / LAMMPS OpenMP sweep
#  Usage:  ./submit.sh [test|prod] [A|B|C|D]
# ============================================================================

MODE="${1:-test}"        # test = 1e5 steps / 30 min ; prod = 1e8 steps / 72 h
VARIANT="${2:-A}"        # wariant przypięcia (patrz tabela)

ACCOUNT="plgmnsealter2-cpu"      # <-- POPRAWIONE (było plgmnsealter-cpu)
PARTITION="plgrid"

case "${MODE}" in
    test) NSTEPS=100000;    WALLTIME="00:30:00" ;;
    prod) NSTEPS=100000000; WALLTIME="72:00:00" ;;
    *) echo "Usage: $0 [test|prod] [A|B|C|D]"; exit 1 ;;
esac

# --- Wariant -> dodatkowe dyrektywy + typ bindingu ---
SBATCH_EXTRA=""
BIND="cores"
case "${VARIANT}" in
    A) : ;;
    B) SBATCH_EXTRA=$'\n#SBATCH --sockets-per-node=1\n#SBATCH --cores-per-socket=12' ;;
    C) BIND="sockets" ;;
    D) SBATCH_EXTRA=$'\n#SBATCH --distribution=block:block' ;;
    *) echo "Nieznany wariant '${VARIANT}' (użyj A|B|C|D)"; exit 1 ;;
esac

# W testach prosimy srun o wypisanie zastosowanej maski (trafia do .err)
SRUN_BIND="--cpu-bind=${BIND}"
[[ "${MODE}" == "test" ]] && SRUN_BIND="--cpu-bind=verbose,${BIND}"

NUM_REPS=5
SIZES=(100 386 408 428 512 729 1000 1728 2744 4096 8000)
CORES=(2   4   4   4   4   4   8    8    8    12   12)

mkdir -p "${HOME}/prod/logs" "${HOME}/prod/run" "${SCRATCH}/prod"

for i in "${!SIZES[@]}"; do
    N=${SIZES[$i]}
    NP=${CORES[$i]}
    NA=$(( N / 2 ))
    NB=$(( N - NA ))

    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=msc_N${N}_${MODE}_${VARIANT}
#SBATCH --account=${ACCOUNT}
#SBATCH --partition=${PARTITION}
#SBATCH --output=${HOME}/prod/logs/slurm_N${N}_%A_%a.out
#SBATCH --error=${HOME}/prod/logs/slurm_N${N}_%A_%a.err
#SBATCH --array=0-$(( NUM_REPS - 1 ))
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${NP}
#SBATCH --mem-per-cpu=512M
#SBATCH --mem-bind=local
#SBATCH --time=${WALLTIME}${SBATCH_EXTRA}

set -euo pipefail

REP=\${SLURM_ARRAY_TASK_ID}
REPDIR=\$(printf "rep_%02d" "\${REP}")

OUTDIR="\${SCRATCH}/prod/N${N}"
mkdir -p "\${OUTDIR}/\${REPDIR}"

cp -f "\${SLURM_SUBMIT_DIR}/master.in" "\${OUTDIR}/\${REPDIR}/master.in"
cp -f "\${SLURM_SUBMIT_DIR}/table.eopp" "\${OUTDIR}/\${REPDIR}/table.eopp"
cd "\${OUTDIR}/\${REPDIR}"

module purge
module load lammps/22jul2025_update1-intel-2021b

# --- OpenMP: JEDEN mechanizm (OMP_*), bez KMP_AFFINITY (nadpisałby OMP_*) ---
export OMP_NUM_THREADS=${NP}
export OMP_DYNAMIC=false
export OMP_PROC_BIND=close
export OMP_PLACES=cores

# --- Diagnostyka przydziału (tylko w trybie test) ---
if [[ "${MODE}" == "test" ]]; then
    echo "[diag] variant=${VARIANT} node=\$(hostname)"
    grep Cpus_allowed_list /proc/self/status || true
    numactl --show || true
fi

srun --exact --ntasks=1 --cpus-per-task=${NP} \\
     ${SRUN_BIND} \\
     lmp_plgrid \\
     -sf omp -pk omp ${NP} neigh yes \\
     -in "\${OUTDIR}/\${REPDIR}/master.in" \\
     -log "${HOME}/prod/run/N${N}_\${REPDIR}.log" \\
     -screen none \\
     -var rep \${REP} -var repdir "\${REPDIR}" \\
     -var NA ${NA} -var NB ${NB} \\
     -var nsteps ${NSTEPS} \\
     -var outdir "\${OUTDIR}"
EOF
done

echo "Submitted ${#SIZES[@]} systems x ${NUM_REPS} replicas (mode=${MODE}, variant=${VARIANT})"
