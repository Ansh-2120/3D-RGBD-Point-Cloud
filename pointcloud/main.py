import argparse
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import open3d as o3d
from yolo_detector import YOLODetector
from sam_segmenter import SAMSegmenter
from depth_estimator import DepthEstimator
from pointcloud_generator import PointCloudGenerator


def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    return np.array(image)


def main():
    parser = argparse.ArgumentParser(
        description='Generate 3D point cloud from image using YOLO, SAM, and Depth Anything'
    )
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--prompt', type=str, required=True,
                        help='Text prompt describing the object to detect')
    parser.add_argument('--output', type=str, default='output.ply',
                        help='Output path for point cloud (.ply file)')
    parser.add_argument('--sam-checkpoint', type=str, 
                        default='D:\Coding\Point-Cloud\models\sam_vit_h_4b8939-002.pth',
                        help='Path to SAM checkpoint')
    parser.add_argument('--depth-checkpoint', type=str,
                        default='D:\Coding\Point-Cloud\models\depth_anything_v2_metric_hypersim_vitl.pth',
                        help='Path to Depth Anything checkpoint')
    parser.add_argument('--confidence', type=float, default=0.1,
                        help='YOLO detection confidence threshold')
    parser.add_argument('--nms-threshold', type=float, default=0.2,
                        help='Non-maximum suppression threshold')
    parser.add_argument('--encoder', type=str, default='vitl',
                        choices=['vits', 'vitb', 'vitl', 'vitg'],
                        help='Depth Anything encoder type')
    parser.add_argument('--max-depth', type=float, default=20.0,
                        help='Maximum depth value in meters')
    parser.add_argument('--input-size', type=int, default=518,
                        help='Input size for depth estimation')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'cpu'],
                        help='Device to use (auto-detect if not specified)')
    parser.add_argument('--save-masks', action='store_true',
                        help='Save segmentation masks as images')
    parser.add_argument('--save-depth', action='store_true',
                        help='Save depth map as image')
    
    parser.add_argument('--voxel-size', type=float, default=0.01,
                        help='Voxel size for downsampling (0 = no downsampling)')
    parser.add_argument('--outlier-neighbors', type=int, default=20,
                        help='Number of neighbors for outlier removal')
    parser.add_argument('--outlier-std', type=float, default=2.0,
                        help='Std ratio for outlier removal')
    parser.add_argument('--smooth-normals', action='store_true',
                        help='Smooth point cloud normals')
    parser.add_argument('--bilateral-filter', action='store_true',
                        help='Apply bilateral filter to depth map')
    parser.add_argument('--fov', type=float, default=60.0,
                        help='Horizontal field of view in degrees')
    parser.add_argument('--fx', type=float, default=None,
                        help='Focal length x (overrides FOV)')
    parser.add_argument('--fy', type=float, default=None,
                        help='Focal length y (overrides FOV)')
    parser.add_argument('--cx', type=float, default=None,
                        help='Principal point x')
    parser.add_argument('--cy', type=float, default=None,
                        help='Principal point y')
    
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    image = load_image(args.image)
    h, w = image.shape[:2]
    print(f"Image size: {w}x{h}")

    print("\n[1/4] Running YOLO detection...")
    yolo = YOLODetector(device=device)
    detections = yolo.detect(
        image,
        args.prompt,
        confidence_threshold=args.confidence,
        nms_threshold=args.nms_threshold,
    )
    detections = yolo.select_best_detection(detections)

    if len(detections.xyxy) == 0:
        print("❌ No detection found")
        return

    bbox = detections.xyxy[0]
    x1, y1, x2, y2 = map(int, bbox)
    print(f"✓ Detected at: ({x1}, {y1}) to ({x2}, {y2})")
    print(f"  Size: {x2-x1}x{y2-y1} pixels")

    print("\n[2/4] Running SAM segmentation...")
    sam = SAMSegmenter(args.sam_checkpoint, device=device)
    masks, scores, _ = sam.segment(image, bbox, multimask_output=True)
    mask = sam.get_best_mask(masks, scores)
    print(f"✓ Mask: {mask.sum()} pixels ({100*mask.sum()/(h*w):.2f}% of image)")

    print("\n[3/4] Estimating depth...")
    depth_estimator = DepthEstimator(
        checkpoint_path=args.depth_checkpoint,
        encoder=args.encoder,
        max_depth=args.max_depth,
        device=device,
    )

    depth = depth_estimator.estimate_depth(
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        input_size=args.input_size,
    )

    if depth.shape[:2] != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)

    if args.bilateral_filter:
        print("  Applying bilateral filter to depth...")
        depth = cv2.bilateralFilter(depth.astype(np.float32), 9, 75, 75)

    masked_depth = depth[mask]
    if len(masked_depth) > 0:
        d_min = np.percentile(masked_depth, 1)
        d_max = np.percentile(masked_depth, 99)
        d_median = np.median(masked_depth)
        d_mean = np.mean(masked_depth)
        
        print(f"  Depth stats (object region):")
        print(f"    Range: {d_min:.3f}m to {d_max:.3f}m (Δ={d_max-d_min:.3f}m)")
        print(f"    Mean: {d_mean:.3f}m, Median: {d_median:.3f}m")

    if args.save_depth:
        output_dir = Path(args.output).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth_colored = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), 
                                         cv2.COLORMAP_TURBO)
        cv2.imwrite(str(output_dir / "depth_full.png"), depth_colored)
        
        depth_masked_vis = np.zeros_like(depth)
        depth_masked_vis[mask] = depth[mask]
        depth_masked_norm = (depth_masked_vis - depth_masked_vis.min()) / \
                           (depth_masked_vis.max() - depth_masked_vis.min() + 1e-8)
        depth_masked_colored = cv2.applyColorMap((depth_masked_norm * 255).astype(np.uint8),
                                                 cv2.COLORMAP_TURBO)
        cv2.imwrite(str(output_dir / "depth_masked.png"), depth_masked_colored)
        print(f"  Saved depth maps to {output_dir}")

    if args.save_masks:
        output_dir = Path(args.output).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cv2.imwrite(str(output_dir / "mask.png"), (mask * 255).astype(np.uint8))
        
        overlay = image.copy()
        overlay[mask] = (overlay[mask] * 0.6 + np.array([0, 255, 0]) * 0.4).astype(np.uint8)
        cv2.imwrite(str(output_dir / "mask_overlay.png"), 
                   cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"  Saved masks to {output_dir}")

    print("\n[4/4] Generating point cloud...")
    
    if args.fx and args.fy:
        fx, fy = args.fx, args.fy
    else:
        fx, fy, cx_calc, cy_calc = PointCloudGenerator.estimate_intrinsics_from_fov(
            w, h, args.fov
        )
        print(f"  Using FOV: {args.fov}° → fx={fx:.1f}, fy={fy:.1f}")
    
    cx = args.cx if args.cx else w / 2.0
    cy = args.cy if args.cy else h / 2.0

    pcg = PointCloudGenerator(fx=fx, fy=fy, cx=cx, cy=cy)

    pcd = pcg.depth_to_pointcloud(
        depth_map=depth,
        rgb_image=image,
        mask=mask,
    )
    print(f"  Initial points: {len(pcd.points)}")

    if args.voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=args.voxel_size)
        print(f"  After voxel downsampling ({args.voxel_size}m): {len(pcd.points)} points")

    if len(pcd.points) > 50:
        pcd, ind = pcd.remove_statistical_outlier(
            nb_neighbors=args.outlier_neighbors,
            std_ratio=args.outlier_std
        )
        print(f"  After outlier removal: {len(pcd.points)} points")

    if len(pcd.points) > 10:
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.05, max_nn=30
            )
        )
        pcd.orient_normals_consistent_tangent_plane(30)
        
        if args.smooth_normals:
            pcd.normals = o3d.utility.Vector3dVector(
                np.asarray(pcd.normals)
            )

    pcg.save_pointcloud(pcd, args.output)
    
    print(f"\n✅ SUCCESS!")
    print(f"   Saved: {args.output}")
    print(f"   Points: {len(pcd.points)}")
    print(f"   Bounds: {np.asarray(pcd.points).min(axis=0)} to {np.asarray(pcd.points).max(axis=0)}")


if __name__ == "__main__":
    main()