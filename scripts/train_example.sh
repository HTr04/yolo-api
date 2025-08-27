#!/usr/bin/env bash
set -euo pipefail

yolo-train \
  --data configs/sample_data.yaml \
  --model yolov8n.pt \
  --epochs 10 \
  --imgsz 640 \
  --batch 16
