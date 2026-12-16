T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MM="$T/bin/micromamba run -r $T/mamba -n ps"
cd $T/code
launch() { # key bbox(4) epsg
  tmux new -d -s chip_$1 "cd $T/code && PYTHONPATH=src nice -n 10 $MM python -m portsar.ingest.s1_chip --passes $T/data/s1_schedule/$1_passes.parquet --bbox $2 $3 $4 $5 --epsg $6 --outdir $T/data/chips/$1 --start 2019-01-01 --workers 6 2>&1 | tee $T/logs/chip_$1.log"
}
launch lalb -118.33 33.62 -118.05 33.80 32611
launch rotterdam 3.85 51.86 4.45 52.02 32631
launch ningbo 121.70 29.75 122.35 30.12 32651
tmux ls
