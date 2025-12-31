import open3d as o3d

pcd = o3d.io.read_point_cloud("D:\Coding\Point-Cloud\output.ply")
o3d.visualization.draw_geometries([pcd])