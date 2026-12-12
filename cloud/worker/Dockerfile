# Lambda container image: CPU-only PyTorch + RF-DETR + DroneMegaDetector weights.
# Build with scripts/deploy.ps1 (uses --platform linux/amd64 --provenance=false, which Lambda requires).
# python:3.12 is Amazon Linux 2023 (glibc 2.34). The 3.11 image is older (glibc 2.26) and cannot use current wheels.
FROM public.ecr.aws/lambda/python:3.12

# numpy first from PyPI: the PyTorch CPU index only has a source tarball for it.
# CPU-only torch keeps the image far smaller than the CUDA build.
RUN pip install --no-cache-dir numpy \
 && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-worker.txt .
RUN pip install --no-cache-dir -r requirements-worker.txt \
 && (pip uninstall -y opencv-python opencv-contrib-python || true) \
 && pip install --no-cache-dir opencv-python-headless
# Fail the build if a dependency replaced the CPU torch with the multi-GB CUDA build.
RUN python -c "import torch; print('torch', torch.__version__); assert '+cpu' in torch.__version__, 'CUDA torch got installed'"
# ^ Lambda has no libGL, so the non-headless OpenCV wheel fails on import.

# Weights are baked in from the official release (the repo's .gitignore excludes *.pth).
ARG WEIGHTS_URL=https://github.com/ConservationDronesAI/DroneMegaDetector/releases/download/v1.1/DroneMegaDetector_RFDETRMedium_2026.10.04.pth
RUN mkdir -p /opt/model && python -c "import urllib.request,sys; urllib.request.urlretrieve(sys.argv[1], '/opt/model/model.pth')" "$WEIGHTS_URL"

# Only /tmp is writable in Lambda; never try to download anything at runtime.
ENV HOME=/tmp \
    TORCH_HOME=/tmp/torch \
    HF_HOME=/tmp/hf \
    HF_HUB_OFFLINE=1 \
    MODEL_PATH=/opt/model/model.pth

COPY handler.py rules.py ${LAMBDA_TASK_ROOT}/
CMD ["handler.lambda_handler"]
