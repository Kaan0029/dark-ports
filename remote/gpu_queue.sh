#!/bin/bash
# Sequential GPU queue that yields to other users: before each step wait until some GPU has
# >= MIN MiB free (stable for 5 min); run the step; if its log lacks the success token, wait and retry.
# usage: gpu_queue.sh   (steps defined below; logs in $T/logs/q_*.log)
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
MIN=${MIN:-6000}
pick_gpu() {
  while true; do
    g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v m=$1 '$2>=m{print $1; exit}')
    if [ -n "$g" ]; then sleep 300
      f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
      [ "$f" -ge "$1" ] && { echo $g; return; }
    fi
    sleep 300
  done
}
step() {  # step <name> <min_free> <token> <cmd...>
  name=$1; min=$2; tok=$3; shift 3
  for try in 1 2 3 4 5 6; do
    g=$(pick_gpu $min)
    echo "$(date) START $name try $try GPU $g"
    GPU=$g "$@" > $T/logs/q_$name.log 2>&1
    grep -q "$tok" $T/logs/q_$name.log && { echo "$(date) OK $name"; return 0; }
    echo "$(date) FAIL $name (see logs/q_$name.log)"; sleep 600
  done
  echo "$(date) GIVEUP $name"
}
step tr_B_s1  6000 TRAIN_DONE bash $T/train_nearshore.sh nsB_vv_r34_s1 --no-vh --seed 1   # resumes from last.pt (killed at epoch 21)
step inf_B_s1 6000 INFER_DONE bash $T/infer_nearshore.sh nsB_vv_r34_s1
step inf_A_s2 6000 INFER_DONE bash $T/infer_nearshore.sh nsA_vvvh_r34_s2
step tr_B_s2  6000 TRAIN_DONE bash $T/train_nearshore.sh nsB_vv_r34_s2 --no-vh --seed 2
step inf_B_s2 6000 INFER_DONE bash $T/infer_nearshore.sh nsB_vv_r34_s2
touch $T/logs/seeds.done
step ood_rot  8000 INFER_DONE bash $T/infer_ood.sh nsA_vvvh_r34 rotterdam
step ood_nb   8000 INFER_DONE bash $T/infer_ood.sh nsA_vvvh_r34 ningbo
step xv3      9000 XV3_ALL_DONE bash $T/xv3_only.sh rotterdam ningbo
echo "$(date) QUEUE_DONE"
