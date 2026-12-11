# Text3DAug (IROS 2024) - prompted instance augmentation for LiDAR point clouds.
#
# Build:
#   docker build -t osrr/cemos-is__text3daug-augmentation:demo .
# Demo (CPU, no data needed beyond what the image downloads at run time, ~25 MB):
#   docker run --rm --name osrr_text3daug osrr/cemos-is__text3daug-augmentation:demo
#   -> fetches the README's KITTI mini set (PRBonn lidar_transfer minimal.zip) and the released
#      Instance_Meshes_mini meshes, builds the class->mesh pickle with examples/pickle_file.py,
#      runs SegmentationInstances and DetectionInstances on every scan, checks the inserted
#      points/labels/boxes and prints "[demo] RESULT: PASS|FAIL".
#   Pass -v <dir>:/out to keep PLY files and top-view PNGs of the augmented scans.
# With/without training experiment (GPU, needs a SemanticKITTI subset, see docker/train_rangenet.py):
#   docker run --rm --gpus all --shm-size 8g -v <kitti>:/data/kitti -v <meshes>:/data/meshes \
#     -v <runs>:/runs osrr/cemos-is__text3daug-augmentation:demo \
#     python /opt/osrr/train_rangenet.py --arm aug --out /runs/aug ...
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential g++ libgl1 libgomp1 libegl1 libusb-1.0-0 wget unzip curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# open3d 0.13 (README) has no wheel for Python 3.11; 0.18 provides the same read_triangle_mesh API.
RUN pip install --no-cache-dir "numpy<2" cython pyyaml open3d==0.18.0 matplotlib

COPY . /opt/text3daug
WORKDIR /opt/text3daug
# setup.py imports numpy/Cython at top level -> no build isolation. It compiles with -march=native.
RUN pip install --no-cache-dir --no-build-isolation -e . \
    && python -c "import text3daug, text3daug.RayTracerCython; print('text3daug OK')"

COPY docker/ /opt/osrr/
CMD ["bash", "/opt/osrr/run_demo.sh"]
