# Dockerfile for CRE Mutation Map training
# Pinning versions to ensure reproducibility and compatibility

FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies
# We use requirements.txt but ensure versions are compatible with the base image
RUN pip install --no-cache-dir \
    transformers==4.36.0 \
    peft==0.7.0 \
    bitsandbytes==0.41.0 \
    accelerate==0.25.0 \
    einops \
    biopython \
    pandas \
    scikit-learn \
    mlflow \
    shap \
    captum \
    hydra-core

# Copy source code
COPY . .

# Set PYTHONPATH
ENV PYTHONPATH=/app:$PYTHONPATH

# Default command
CMD ["/bin/bash"]
