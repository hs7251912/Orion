# Trajectory Visualization Guide

This guide explains how to visualize 3D trajectory predictions from the Orion model by projecting them onto front-view camera images.

## Overview

The trajectory visualization feature takes the predicted 3D trajectories from the model and projects them onto the front camera images using the camera's intrinsic and extrinsic parameters. This provides an intuitive way to visualize and evaluate the model's trajectory predictions.

## Features

- Projects 3D trajectory points to 2D image coordinates
- Color-coded trajectory points (green to red gradient over time)
- Numbered waypoints for temporal reference
- Automatic handling of coordinate system transformations
- Robust error handling for missing data

## Usage

To visualize trajectories during evaluation, use the following command:

```bash
python ./adzoo/orion/test.py \
    ./adzoo/orion/configs/orion_stage3_infer.py \
    ./ckpts/models--poleyzdk--Orion/Orion.pth \
    --eval bbox \
    --vis-traj \
    --vis-save-dir ./trajectory_visualizations
```

### Command Line Arguments

- `--vis-traj`: Enable trajectory visualization
- `--vis-save-dir`: Directory to save visualization results (default: `./trajectory_vis`)

## Output

The visualization results will be saved as JPEG images in the specified directory with the naming format:
- `trajectory_XXXXXX.jpg` where XXXXXX is the sample index

Each image contains:
- The original front camera view
- **Predicted trajectory**: Colored circles (green to red gradient) with connecting lines
- **Ground truth trajectory**: Blue circles with connecting lines (when available)
- Timestamp labels (t0, t1, ..., t5) for predicted waypoints
- A legend distinguishing prediction from ground truth

## Technical Details

### Coordinate Systems
- **3D Trajectories**: In LiDAR coordinate system (x, y, z) where trajectories are cumulative sums of predicted deltas
- **2D Projections**: In image pixel coordinates (u, v)

### Camera Transformation Structure
The visualization uses the following camera parameters from the dataset:
- `intrinsic`: Camera intrinsic matrix (3x3 or 4x4)
- `cam2ego`: Transformation from camera coordinates to ego vehicle coordinates (4x4)
- `lidar2ego`: Transformation from LiDAR coordinates to ego vehicle coordinates (4x4)

### Projection Process
1. Convert 2D trajectory predictions to 3D by adding z-coordinate (default: 0 for ground plane in LiDAR frame)
2. Compute LiDAR-to-camera transformation: `lidar2cam = inv(cam2ego) @ lidar2ego`
3. Apply camera intrinsic matrix: `lidar2img = intrinsic @ lidar2cam`
4. Project 3D points and normalize by depth to get pixel coordinates

### Visualization Style

**Predicted Trajectory:**
- **Colors**: Gradient from green (start) to red (end) showing temporal progression
- **Point Size**: 8px radius circles with white border
- **Line Width**: 4px connecting consecutive points

**Ground Truth Trajectory:**
- **Color**: Blue (#FF0000 in BGR)
- **Point Size**: 6px radius circles with white border
- **Line Width**: 2px connecting consecutive points

**Labels:**
- **Font**: OpenCV's FONT_HERSHEY_SIMPLEX
- **Legend**: Shows prediction (red) and ground truth (blue) when both are available

## Troubleshooting

Common warnings and their meanings:
- `"Image not found"`: The image file path in the dataset doesn't exist
- `"No front camera info"`: The sample doesn't have front camera data
- `"Missing camera transformation"`: Camera calibration data is incomplete (missing `intrinsic` or `cam2ego`)
- `"Missing LIDAR_TOP sensor"`: The sample doesn't have LIDAR sensor transformation data
- `"No trajectory predictions"`: The model didn't produce trajectory outputs for this sample

## Implementation Files

- `adzoo/orion/apis/visualizer.py`: Core visualization functions
  - `project_3d_to_2d()`: Projects 3D LiDAR points to 2D image coordinates
  - `compute_future_track()`: Computes ground truth future trajectory positions
  - `visualize_trajectory()`: Draws predicted and GT trajectories on images
  - `visualize_trajectories()`: Main function that processes all test samples
- `adzoo/orion/test.py`: Modified to add visualization options

## Technical Implementation Details

### Ground Truth Trajectory Computation

The `compute_future_track()` function calculates the actual future positions of the ego vehicle:

1. **Retrieves future frames** at consecutive intervals (default: 1 frame apart, 6 future steps)
   - Uses `sample_rate=1` to match the model's prediction frequency
   - GT frame i corresponds to prediction timestep i
2. **Computes coordinate transformation** from each future frame to the current frame:
   ```python
   fut2cur_lidar = world2lidar_cur @ inv(world2lidar_fut)
   xy = fut2cur_lidar[0:2, 3]  # Extract translation (position)
   ```
3. **Transforms through coordinate systems**: LiDAR → Ego → Camera → Image
4. **Returns absolute positions** in current frame's LiDAR coordinate system
5. **Handles edge cases**: Scene boundaries, missing frames, index overflow

### Coordinate System Consistency

- **Predicted trajectories**: Model outputs deltas, converted to absolute via `cumsum()`
- **Ground truth trajectories**: Directly computed as absolute positions in current LiDAR frame
- Both use the same projection pipeline: LiDAR → Camera → Image pixels
