# Off-the-shelf xView3 ensemble on all pilot chips, one GPU, following the chip jobs.
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MM="$T/bin/micromamba run -r $T/mamba -n ps"
GPU=${GPU:-1}
cmd=""
for k in ${PORTS:-lalb rotterdam ningbo}; do
  cmd="$cmd CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=src nice -n 10 $MM python -m portsar.infer.xview3_offshelf --jit $T/ext/xview3_1st/weights/traced_ensemble.jit --chipdir $T/data/chips/$k --outdir $T/data/det/xv3_offshelf/$k --follow $T/logs/chip_$k.log;"
done
tmux new -d -s xv3 "cd $T/code; ($cmd) 2>&1 | grep --line-buffered -v -i warn >> $T/logs/xv3.log"
