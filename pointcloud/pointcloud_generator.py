import numpy as np
import open3d as o3d
from pathlib import Path


class PointCloudGenerator:
    """
    Generate 3D point clouds from depth maps using pinhole camera model.
    """
    
    def __init__(self, fx, fy, cx, cy):
        """
        Initialize with camera intrinsic parameters.
        
        Args:
            fx: Focal length in x direction (pixels)
            fy: Focal length in y direction (pixels)
            cx: Principal point x coordinate (pixels)
            cy: Principal point y coordinate (pixels)
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy

    def depth_to_pointcloud(self, depth_map, rgb_image, mask=None, 
                           min_depth=0.1, max_depth=None):
        """
        Convert depth map to 3D point cloud using pinhole camera model.
        
        Args:
            depth_map: Depth values in meters (H, W)
            rgb_image: RGB image (H, W, 3) in [0, 255] or [0, 1]
            mask: Optional binary mask (H, W)
            min_depth: Minimum valid depth (meters)   
            max_depth: Maximum valid depth (meters, None = no limit)
        """
        h, w = depth_map.shape

        if rgb_image.max() > 1.0:
            rgb_image = rgb_image.astype(np.float32) / 255.0

        u, v = np.meshgrid(np.arange(w), np.arange(h))
        
        z = depth_map.copy()
        
        valid_depth = (z > min_depth)
        if max_depth is not None:
            valid_depth &= (z < max_depth)
        
        if mask is not None:
            valid_depth &= mask.astype(bool)
        
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        
        x_valid = x[valid_depth]
        y_valid = y[valid_depth]
        z_valid = z[valid_depth]
        colors_valid = rgb_image[valid_depth]
        
        points = np.stack([x_valid, y_valid, z_valid], axis=-1)
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors_valid)
        
        transform = np.array([
            [1,  0,  0, 0],  
            [0,  0,  1, 0],  
            [0, -1,  0, 0],  
            [0,  0,  0, 1]
        ])
        pcd.transform(transform)
        
        return pcd

    def save_pointcloud(self, pcd, output_path, binary=True):
        """
        Save point cloud to file.
        
        Args:
            pcd: Open3D PointCloud
            output_path: Output file path (.ply, .pcd, .xyz)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        success = o3d.io.write_point_cloud(
            str(output_path), 
            pcd, 
            write_ascii=not binary
        )
        
        if not success:
            raise RuntimeError(f"Failed to save point cloud to {output_path}")
    
    @staticmethod
    def visualize_pointcloud(pcd, window_name="Point Cloud", show_coordinate_frame=True):
        """
        Visualize point cloud interactively.
        
        Args:
            pcd: Open3D PointCloud
            window_name: Window title
            show_coordinate_frame: Show XYZ axes
        """
        geometries = [pcd]
        
        if show_coordinate_frame:
            coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
                size=0.3, origin=[0, 0, 0]
            )
            geometries.append(coord_frame)
        
        o3d.visualization.draw_geometries(
            geometries,
            window_name=window_name,
            width=1280,
            height=720,
            point_show_normal=False
        )
    
    @staticmethod
    def estimate_intrinsics_from_fov(width, height, hfov_degrees=60):
        """
        Estimate camera intrinsics from image size and horizontal FOV.
        
        Args:
            width: Image width (pixels)
            height: Image height (pixels)
            hfov_degrees: Horizontal field of view (degrees)
        
        Returns:
            fx, fy, cx, cy: Camera intrinsic parameters
        """
        hfov_rad = np.deg2rad(hfov_degrees)
        fx = width / (2 * np.tan(hfov_rad / 2))
        fy = fx
        cx = width / 2.0
        cy = height / 2.0
        return fx, fy, cx, cy
    
    @staticmethod
    def apply_depth_smoothing(depth_map, kernel_size=5, sigma=1.5):
        """
        Apply Gaussian smoothing to depth map.
        
        Args:
            depth_map: Input depth map
            kernel_size: Gaussian kernel size (odd number)
            sigma: Gaussian sigma
        
        Returns:
            smoothed_depth: Smoothed depth map
        """
        import cv2
        return cv2.GaussianBlur(depth_map, (kernel_size, kernel_size), sigma)
    
    @staticmethod
    def apply_bilateral_filter(depth_map, d=9, sigma_color=75, sigma_space=75):
        """
        Apply bilateral filter to depth map (preserves edges).
        
        Args:
            depth_map: Input depth map
            d: Diameter of pixel neighborhood
            sigma_color: Filter sigma in color space
            sigma_space: Filter sigma in coordinate space
        
        Returns:
            filtered_depth: Filtered depth map
        """
        import cv2
        return cv2.bilateralFilter(
            depth_map.astype(np.float32), d, sigma_color, sigma_space
        )
    
    @staticmethod
    def refine_pointcloud(pcd, voxel_size=0.01, nb_neighbors=20, std_ratio=2.0):
        """
        Refine point cloud by downsampling and removing outliers.
        
        Args:
            pcd: Input point cloud
            voxel_size: Voxel size for downsampling (0 = skip)
            nb_neighbors: Number of neighbors for outlier removal
            std_ratio: Standard deviation ratio for outlier removal
        
        Returns:
            refined_pcd: Refined point cloud
        """
        if voxel_size > 0:
            pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        
        if len(pcd.points) > 50:
            pcd, _ = pcd.remove_statistical_outlier(
                nb_neighbors=nb_neighbors,
                std_ratio=std_ratio
            )
        
        return pcd
    
    @staticmethod
    def estimate_normals(pcd, radius=0.05, max_nn=30):
        """
        Estimate point cloud normals.
        
        Args:
            pcd: Input point cloud
            radius: Search radius
            max_nn: Maximum number of neighbors
        
        Returns:
            pcd: Point cloud with normals
        """
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius, max_nn=max_nn
            )
        )
        pcd.orient_normals_consistent_tangent_plane(max_nn)
        return pcd