import numpy as np
import os



def BuildVisibilityMatrix(final_poses, world_points, pts1_correspondence, match_dict, main_directory):
    # Initialize visibility matrix with zeros
    # Rows: world points, Columns: camera poses
    visibility_matrix = np.zeros((world_points.shape[0], len(final_poses)))

    pixel_matrix = np.empty((world_points.shape[0], len(final_poses)), dtype=object)
    
    # First, create a dictionary to map (camera_idx, x, y) to world point index
    point_to_world_idx = {}
    
    # Assuming pts1_correspondence contains points in order corresponding to world_points
    for i, point_info in enumerate(pts1_correspondence):
        if i >= len(world_points):
            break
            
        camera_idx, x, y = point_info
        point_to_world_idx[(camera_idx, x, y)] = i
    b = 1
    # Process each point in point_to_world_idx
    for (camera_idx, x, y), world_idx in point_to_world_idx.items():
        # print(f"Camera {camera_idx}: Point ({x}, {y}) corresponds to world point {world_idx}")
        b = b+1
        # Mark this point as visible in its original camera
        matrix_camera_idx = camera_idx - 1  # Assuming camera indices start at 1

        matching_keys = [key for key in match_dict.keys() if key[0] == camera_idx]
        
        if matching_keys:

            
            # For each matching key, check the tracks
            for key in matching_keys:
                tracks = match_dict[key]
                # print('track:', tracks)
                # Check each track to see if it contains our point
                for track_idx, track in enumerate(tracks):
                    # print('trackidx : ',track_idx, 'track :', track)
                    # Look for our point in this track
                    for point in track:
                        if point[0] == camera_idx and abs(point[1] - x) < 0.0001 and abs(point[2] - y) < 0.0001:
 

                            for other_point in track:
                                other_camera_idx = other_point[0]
                                other_x, other_y = other_point[1], other_point[2]
                                
                                
                                # Mark this point as visible in the other camera
                                other_matrix_camera_idx = other_camera_idx - 1
                                visibility_matrix[world_idx, other_matrix_camera_idx] = 1
                                pixel_matrix[world_idx, other_matrix_camera_idx] = (other_x, other_y)
                            
                            # Once we've found and processed the track, we can break
                            break
                        
         
                
            
    return visibility_matrix, pixel_matrix

