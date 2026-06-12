#!/usr/bin/env bash
# Minimal reproduction of PaddleOCR-VL-1.6 (arXiv 2606.03264).
# Runs the FULL released v1.6 document-parsing pipeline (PP-DocLayout layout
# analysis + the compact 0.9B VLM recognizer) on document images and writes the
# structured Markdown/JSON parse to .openresearch/artifacts/.
set -euo pipefail

echo "=== Environment ==="
nvidia-smi || true
python --version

echo "=== Install PaddlePaddle (GPU, CUDA 12.6) + PaddleOCR doc-parser ==="
python -m pip install --upgrade pip
# PaddlePaddle GPU wheel matching the v1.6 model card.
python -m pip install paddlepaddle-gpu==3.2.1 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
# PaddleOCR with the document-parsing extras (pulls the PaddleOCR-VL pipeline).
python -m pip install -U "paddleocr[doc-parser]>=3.6.0"

echo "=== Run PaddleOCR-VL-1.6 pipeline PoC ==="
python run_poc.py
