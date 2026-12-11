#!/bin/bash
# With/without Text3DAug on a SemanticKITTI subset: base and aug arms, seeds 0 and 1, same schedule.
# Usage (host): KITTI=<kitti> MESHES=<meshes dir with kitti_seg_all_instance_path.pkl> RUNS=<runs> EPOCHS=25 bash docker/run_experiment.sh
set -u
IMG=osrr/cemos-is__text3daug-augmentation:demo
EPOCHS=${EPOCHS:-25}
for seed in ${SEEDS:-0 1}; do
  for arm in base aug; do
    out=/runs/${arm}_s${seed}
    [ -f "$RUNS/${arm}_s${seed}/history.json" ] && continue
    docker run --rm --gpus all --shm-size 8g -e OMP_NUM_THREADS=1 --user "$(id -u):$(id -g)" --name osrr_text3daug_${arm}_s${seed} \
      -v "$KITTI":/data/kitti -v "$MESHES":/data/meshes -v "$RUNS":/runs $IMG \
      python /opt/osrr/train_rangenet.py --arm $arm --seed $seed --epochs $EPOCHS --workers 15 --out $out \
      > "$RUNS/${arm}_s${seed}.log" 2>&1
    echo "[exp] $arm seed $seed exit $?: $(grep FINAL "$RUNS/${arm}_s${seed}.log")"
  done
done
echo "[exp] ALL DONE"
