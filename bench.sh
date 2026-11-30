#!/bin/bash
set -euo pipefail

# --- System & Run Parameters ---
N=1728
NSTEPS=1000000
NA=$(( N / 2 ))
NB=$(( N - NA ))
REP=0
REPDIR=$(printf "rep_%02d" "${REP}")
LMP_EXEC="/home/latus/lammps-source/build/lmp"

# Each group = jobs that run at the same time, written as "threads:threads:..."
# Every group sums to 12 so all cores stay busy.
GROUPS_TO_RUN=("12" "8:4" "6:6" "2:10")

BENCH_DIR="${PWD}/local/bench_N${N}"
mkdir -p "${BENCH_DIR}"
TIMINGS="${BENCH_DIR}/timings.csv"
[ -f "${TIMINGS}" ] || echo "group,threads,cores,wall_s,steps_per_s" > "${TIMINGS}"

# --- Resource monitor (your logger, one log set per group) ---
DELTALOG=${DELTALOG:-300}
start_monitor() {  # $1 = log dir
    local logdir="$1"
    (
        SECONDS=0
        CPUS=${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
        while true; do
            NOW=$(date +%Y-%m-%d_%H:%M:%S)
            ELAPSED=$SECONDS
            CPU=$(awk '/^cpu/ {t=$2+$3+$4+$5+$6+$7+$8; i=$5+$6; if(NR==FNR){T[$1]=t;I[$1]=i} else printf "%.1f ", 100*(t-T[$1]-(i-I[$1]))/(t-T[$1])}' /proc/stat <(sleep 1; cat /proc/stat))
            MEM=$(free -m | awk '/^Mem:/ {print $2, $3}')
            THR=$(ps -u "$USER" -L -o state= | awk '/^R/{r++} END{print r+0}')
            echo "$NOW $ELAPSED $CPU"       >> "${logdir}/cpu.log"
            echo "$NOW $ELAPSED $MEM"       >> "${logdir}/mem.log"
            echo "$NOW $ELAPSED $THR $CPUS" >> "${logdir}/threads.log"
            sleep $(( DELTALOG - 1 ))
        done
    ) &
    MON_PID=$!
}
stop_monitor() { kill "${MON_PID}" 2>/dev/null || true; wait "${MON_PID}" 2>/dev/null || true; }
trap 'stop_monitor' EXIT

# --- One LAMMPS run pinned to a fixed core range ---
run_job() {  # $1=group  $2=threads  $3=core list (e.g. 0-7)
    local group="$1" T="$2" cores="$3"
    local outdir="${BENCH_DIR}/g${group}_t${T}"
    mkdir -p "${outdir}/${REPDIR}"

    local t0 t1 wall
    t0=$(date +%s.%N)
    (
        export OMP_NUM_THREADS=${T}
        export OMP_PROC_BIND=close
        export OMP_PLACES=cores
        export KMP_BLOCKTIME=infinite
        taskset -c "${cores}" "${LMP_EXEC}" \
            -sf omp -pk omp ${T} neigh yes \
            -in "master.in" \
            -log none -screen none \
            -var rep ${REP} -var repdir "${REPDIR}" \
            -var NA ${NA} -var NB ${NB} \
            -var nsteps ${NSTEPS} \
            -var outdir "${outdir}"
    )
    t1=$(date +%s.%N)
    wall=$(echo "${t1} - ${t0}" | bc -l)
    printf "%s,%s,%s,%.2f,%.1f\n" "${group}" "${T}" "${cores}" "${wall}" \
        "$(echo "${NSTEPS} / ${wall}" | bc -l)" >> "${TIMINGS}"
    echo "[group ${group}] ${T} threads on cores ${cores}: ${wall}s"
}

# --- Main loop ---
g=0
for GROUP in "${GROUPS_TO_RUN[@]}"; do
    g=$(( g + 1 ))
    IFS=':' read -ra JOBS <<< "${GROUP}"
    glog="${BENCH_DIR}/group${g}_$(echo "${GROUP}" | tr ':' '+')"
    mkdir -p "${glog}"
    echo "=== Group ${g}: ${GROUP} threads ==="

    start_monitor "${glog}"

    pids=()
    next_core=0
    for T in "${JOBS[@]}"; do
        cores="${next_core}-$(( next_core + T - 1 ))"
        run_job "${g}" "${T}" "${cores}" &
        pids+=($!)
        next_core=$(( next_core + T ))
    done

    for p in "${pids[@]}"; do wait "$p"; done
    stop_monitor
done

echo "Done. Results: ${TIMINGS}"
column -s, -t "${TIMINGS}"
