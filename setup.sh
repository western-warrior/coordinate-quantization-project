#!/bin/bash
set -e

# 1. Download & extract MPI Sintel Training Images (albedo, clean, final) + Depth passes
mkdir -p Sintel
curl -fL "http://mpg.de" -o MPI-Sintel-training_images.zip
curl -fL "http://files.is.tue.mpg.de/sintel/MPI-Sintel-depth-training-20150305.zip" -o MPI-Sintel-depth.zip

unzip -qo MPI-Sintel-training_images.zip -d Sintel/
unzip -qo MPI-Sintel-depth.zip -d Sintel/
rm -rf MPI-Sintel-training_images.zip MPI-Sintel-depth.zip Sintel/sdk

# 2. Download Intel IoT DevKit sample videos into videos/
mkdir -p videos
BASE_URL="https://github.com"

VIDEOS=(
  "bolt-detection.mp4"
  "bolt-multi-size-detection.mp4"
  "bottle-detection.mp4"
  "car-detection.mp4"
  "classroom.mp4"
  "driver-action-recognition.mp4"
  "face-demographics-walking-and-pause.mp4"
  "face-demographics-walking.mp4"
  "fruit-and-vegetable-detection.mp4"
  "head-pose-face-detection-female-and-male.mp4"
  "head-pose-face-detection-female.mp4"
  "head-pose-face-detection-male.mp4"
  "one-by-one-person-detection.mp4"
  "people-detection.mp4"
  "person-bicycle-car-detection.mp4"
  "store-aisle-detection.mp4"
  "worker-zone-detection.mp4"
)

for vid in "${VIDEOS[@]}"; do
  curl -fL "$BASE_URL/$vid" -o "videos/$vid"
done

