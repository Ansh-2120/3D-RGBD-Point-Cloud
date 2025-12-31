# 3D RGB-D Point Cloud Generator

Generate high-quality 3D point clouds from RGB images using text-prompted object detection, segmentation, and depth estimation. This pipeline combines state-of-the-art vision models to create metric 3D reconstructions of objects from single images.

## Features

- **Text-Prompted Detection**: YOLO World for zero-shot object detection using natural language prompts - no training required for new object classes
- **Precise Segmentation**: SAM (Segment Anything Model) for pixel-accurate object mask extraction from bounding boxes
- **Metric Depth Estimation**: Depth Anything V2 for real-world depth measurements in meters (not relative depth)
- **3D Point Cloud Generation**: RGB-colored point clouds with automatic refinement including:
  - Voxel-based downsampling for uniform point distribution
  - Statistical outlier removal for noise reduction
  - Normal estimation for surface reconstruction
- **Camera Calibration Support**: Automatic intrinsic parameter estimation from FOV or manual specification
- **Post-Processing Options**: Bilateral filtering, depth smoothing, and customizable point cloud refinement

## Approach

The pipeline follows a four-stage process:

1. **Object Detection**: YOLO World detects objects based on text prompts (e.g., "a red car", "person sitting"). The model performs zero-shot detection without requiring training on specific object classes. The best detection is automatically selected based on confidence scores.

2. **Segmentation**: SAM (Segment Anything Model) generates precise pixel-level masks from the detected bounding boxes. Multiple mask candidates are generated and the highest-scoring mask is selected for optimal object boundary extraction.

3. **Depth Estimation**: Depth Anything V2 estimates metric depth maps in real-world units (meters). The model uses a Vision Transformer encoder and outputs absolute depth values, enabling accurate 3D reconstruction. Optional bilateral filtering can be applied to smooth depth while preserving edges.

4. **Point Cloud Generation**: The depth map and RGB image are combined using the pinhole camera model to generate 3D coordinates. The point cloud is then refined through:
   - Voxel downsampling for uniform density
   - Statistical outlier removal
   - Normal estimation for surface orientation
   - Coordinate system transformation (OpenCV to Open3D convention)

## Project Structure

```
├── pointcloud/                    # Main pipeline modules
│   ├── main.py                   # Main entry point - orchestrates the full pipeline
│   ├── yolo_detector.py          # YOLO World integration for text-prompted detection
│   ├── sam_segmenter.py          # SAM integration for mask generation
│   ├── depth_estimator.py        # Depth Anything V2 wrapper for metric depth estimation
│   └── pointcloud_generator.py   # 3D point cloud generation and refinement utilities
├── scripts/                      # Utility scripts
│   ├── dataset_prepare.py        # Prepare train/val splits for depth model training
│   └── viewr.py                  # Simple point cloud viewer using Open3D
├── models/                        # Model checkpoints (not in repo - download separately)
│   ├── sam_vit_h_4b8939-002.pth
│   └── depth_anything_v2_metric_hypersim_vitl.pth
├── datasets/                     # Dataset storage
│   ├── images/                   # RGB input images
│   ├── depth/                    # Ground truth depth maps (for training)
│   ├── prompt/                   # Text prompts for objects
│   └── prompt_segmentation/      # Segmentation masks
├── Depth-Anything-V2/            # Depth Anything V2 submodule
│   └── metric_depth/             # Metric depth estimation implementation
└── requirements.txt              # Python dependencies
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM (16GB+ recommended)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Install models:
```bash
pip install gdown
python scripts/download.py
```
## Usage

### Basic Usage

```bash
python pointcloud/main.py \
    --image path/to/image.png \
    --prompt "a red car" \
    --output output.ply \
    --sam-checkpoint models/sam_vit_h_4b8939-002.pth \
    --depth-checkpoint models/depth_anything_v2_metric_hypersim_vitl.pth
```

### Command-Line Arguments

#### Required Arguments
- `--image`: Path to input RGB image (PNG, JPG, etc.)
- `--prompt`: Text description of the object to detect (e.g., "person", "bicycle", "red car")
- `--sam-checkpoint`: Path to SAM model checkpoint
- `--depth-checkpoint`: Path to Depth Anything V2 model checkpoint

#### Output Options
- `--output`: Output path for point cloud file (default: `output.ply`)
- `--save-masks`: Save segmentation masks as PNG images
- `--save-depth`: Save depth maps as colored visualization images

#### Detection Parameters
- `--confidence`: YOLO detection confidence threshold (default: 0.1, lower = more detections)
- `--nms-threshold`: Non-maximum suppression threshold (default: 0.2)

#### Device Selection
- `--device`: Force device selection - `cuda` or `cpu` (auto-detects if not specified)

## Viewing Point Clouds

### Using the Built-in Viewer

Edit `scripts/viewr.py` to point to your output file, then run:
```bash
python scripts/viewr.py
```

### Viewing in Python

```python
import open3d as o3d

pcd = o3d.io.read_point_cloud("output.ply")
o3d.visualization.draw_geometries([pcd])
```

## Technical Details

### Depth Estimation
- Uses Depth Anything V2 with Vision Transformer (ViT) encoder finetuned on custom dataset
- Outputs metric depth in meters (not normalized)
- Supports multiple encoder sizes: ViT-S, ViT-B, ViT-L, ViT-G
- Trained on large-scale datasets for robust depth estimation

### Point Cloud Generation
- Pinhole camera model for 3D projection
- Coordinate system: OpenCV convention (Z forward) converted to Open3D (Y up)
- RGB colors preserved from input image
- Automatic mask application to isolate object points

### Performance
- Processing time depends on image size and model selection
- ViT-L encoder: ~2-5 seconds per image (GPU)
- ViT-S encoder: ~1-2 seconds per image (GPU)
- CPU processing: 5-10x slower
