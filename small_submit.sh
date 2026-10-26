#!/bin/bash
export OMP_NUM_THREADS=3
export LMP_EXE="/home/latus/lammps-source/build/lmp"
for N in 100 386 408 428 512 729; do
	for rep in $(seq -w 1 5); do
		echo "$N $rep"
	done
done | xargs -n 2 -P 4 bash -c '
	N=$0
	rep=$1
    NA=$(( N / 2 ))
	NB=$(( N - NA ))
	OUTDIR="${N}/rep_${rep}"
	mkdir -p "$OUTDIR"
	$LMP_EXE -in master.in -sf omp -pk omp 3 -var NA ${NA} \
		   	 -var NB $NB -var rep $((10#$rep)) \
			 -var nsteps 100000000 -var outdir "$OUTDIR" -screen none
	echo "$N atom replica no. $rep run finished!"
'
