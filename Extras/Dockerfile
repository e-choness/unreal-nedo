# NeDO's own CUDA code, to check the plugin against: docker build -t unreal-nedo/cuda:1 Extras
#   docker run --rm --gpus all -v <plugin>:/p -w /p unreal-nedo/cuda:1 python Extras/reference.py ...
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime
RUN pip install --no-cache-dir --break-system-packages "numpy>=2" scipy pyyaml trimesh warp-lang
