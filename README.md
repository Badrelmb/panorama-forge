# PanoramaForge

Automatic panorama stitching from multiple overlapping images, built from scratch using Python and OpenCV.

## Result

![Panorama result](panorama.jpg)

## Features

- **SIFT** feature detection and description
- **FLANN-based matching** with Lowe's ratio test for robust correspondence filtering
- **Homography estimation** via RANSAC with determinant sanity check and affine fallback
- **Chained transforms** — pairwise homographies are composed relative to the first image for stable multi-image stitching
- **Linear alpha blending** at seams for smooth transitions between images (bonus feature)
- Automatic black border cropping on the final output

## Requirements

```
Python 3.x
opencv-python
numpy
```

Install dependencies:

```bash
pip install opencv-python numpy
```

## Usage

```bash
python image_stitching.py --images img1.jpg img2.jpg img3.jpg img4.jpg
```

### Options

| Flag | Description |
|------|-------------|
| `--images` | Input images in left-to-right shooting order (required) |
| `--output` | Output filename (default: `panorama.jpg`) |
| `--no-blend` | Disable seam blending (hard edges) |
| `--save-steps` | Save intermediate result after each image is added |
| `--width` | Working resolution width in pixels (default: 800) |

## How It Works

1. Each adjacent image pair is matched using SIFT keypoints and FLANN matching
2. Lowe's ratio test (threshold 0.75) filters out ambiguous matches
3. RANSAC estimates a homography between each pair; if the determinant is outside a valid range, it falls back to a partial affine transform
4. All transforms are chained relative to the first image to build a common coordinate space
5. Images are warped onto a shared canvas and composited with linear alpha blending at overlap regions
6. Black borders are cropped from the final result
