#!/bin/bash
set -euo pipefail

# --- System & Run Parameters ---
N=1728
NSTEPS=1000000
NA=$(( N / 2 ))
NB=$(( N - NA ))

# Single replica setup
REP=0
OUTDIR="${PWD}/local/N${N}"
REPDIR=$(printf "rep_%02d" "${REP}")
LMP_EXEC="/home/latus/lammps-source/build/lmp"

# Create directories
mkdir -p "${OUTDIR}/${REPDIR}"

# Copy inputs into the replica's directory
# cp -f "master.in" "${OUTDIR}/master.in"
# cp -f "table.eopp" "${OUTDIR}/table.eopp"
# cd "${OUTDIR}"

# --- Configure OpenMP Threading ---
export OMP_NUM_THREADS=10
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export KMP_BLOCKTIME=infinite

# --- Run LAMMPS ---
# Note: Change 'lmp' to your local LAMMPS binary name if different (e.g., lmp_mpi, lmp_omp)
${LMP_EXEC} \
    -sf omp -pk omp ${OMP_NUM_THREADS} neigh yes \
    -in "master.in" \
    -log none \
    -screen none \
    -var rep ${REP} \
    -var repdir "${REPDIR}" \
    -var NA ${NA} \
    -var NB ${NB} \
    -var nsteps ${NSTEPS} \
    -var outdir "${OUTDIR}"
