LMP_EXEC = ${/home/latus/lammps-source/build/lmp}

LMP_EXEC -sf omp -pk omp ${OMP_NUM_THREADS} neigh yes \
    -in "${OUTDIR}/${REPDIR}/master.in" \
    -log none \
    -screen none \
    -var rep ${REP} \
    -var repdir "${REPDIR}" \
    -var NA ${NA} \
    -var NB ${NB} \
    -var nsteps ${NSTEPS} \
    -var outdir "${OUTDIR}" \
    -var read_chk ${READ_CHK} \
    -var start_stage ${START_STAGE} \
    -var chk_file "${CHK_FILE}"
