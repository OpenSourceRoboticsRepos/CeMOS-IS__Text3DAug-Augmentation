#!/bin/bash
# Headless Text3DAug demo: README example data, segmentation + detection augmentation, checks.
set -e
W=/work; mkdir -p $W && cd $W
if [ ! -d minimal ]; then
  echo "[demo] downloading KITTI mini set (README link)"
  wget -q https://github.com/PRBonn/lidar_transfer/raw/main/minimal.zip && unzip -q minimal.zip && rm minimal.zip
fi
if [ ! -d Instance_Meshes_mini ]; then
  echo "[demo] downloading released example meshes (Instance_Meshes_mini)"
  # Public Nextcloud share from the README; the folder download is a zip containing Instance_Meshes_mini.zip
  curl -s -c cj.txt -o /dev/null https://clousi.hs-mannheim.de/index.php/s/4qknpPB6PjPWEg9
  curl -s -b cj.txt -o meshes.zip "https://clousi.hs-mannheim.de/public.php/dav/files/4qknpPB6PjPWEg9?accept=zip"
  unzip -q meshes.zip && unzip -q Instance_Meshes/Instance_Meshes_mini.zip && rm -rf meshes.zip Instance_Meshes cj.txt
fi
cp -r /opt/text3daug/examples/configs $W/
echo "[demo] pickle_file.py (segmentation and detection mappings)"
python /opt/text3daug/examples/pickle_file.py --mesh_path ./Instance_Meshes_mini/ --config ./configs/kitti_prompt_to_label_mapping_segmentation.yaml --name kitti_seg
python /opt/text3daug/examples/pickle_file.py --mesh_path ./Instance_Meshes_mini/ --config ./configs/kitti_prompt_to_label_mapping_detection.yaml --name kitti_det
python /opt/osrr/demo_check.py --root $W --out ${OUT:-/out}
