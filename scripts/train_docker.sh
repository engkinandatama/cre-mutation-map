#!/bin/bash
# Script untuk menjalankan training di dalam Docker container

echo "Building Docker image..."
docker build -t cre-mutation-train:latest -f docker/Dockerfile .

echo "Running training in Docker container..."
docker run --gpus all --rm \
    -v $(pwd)/data:/app/data \
    -v $(pwd)/results:/app/results \
    -v $(pwd)/config:/app/config \
    cre-mutation-train:latest \
    python scripts/test_nucleotide_transformer.py

echo "Training completed. Results saved to ./results/"
