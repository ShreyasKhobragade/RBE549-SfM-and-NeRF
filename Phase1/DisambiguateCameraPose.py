import numpy as np
from LinearTriangulation import linear_triangulation
np.random.seed(100)
def disambiguate_camera_pose(candidates, pts1, pts2, K):

    P1 = K @ np.hstack((np.eye(3), np.zeros((3,1))))
    
    best_count = -1
    best_pose = None
    best_points = None
    
    for (C, R) in candidates:
        # Build the projection matrix for the second camera: P2 = K [R | -R * C]
        P2 = K @ np.hstack((R, -R @ C.reshape(3, 1)))
        
        # Triangulate the 3D points using linear least squares.
        X = linear_triangulation(P1, P2, pts1, pts2)
        num_points = X.shape[0]
        # print('num_points:',num_points)

        count = 0
        
        for i in range(num_points):
            X_hom = X[i]
            # Convert from homogeneous coordinates to 3D.
            X_euc = X_hom[:3]
            
            # For camera 1 (canonical), the depth is the third coordinate.
            depth1 = X_euc[2]
            
            # For camera 2, transform the point: X_cam2 = R*(X_euc - C)
            X_cam2 = R @ (X_euc - C)
            depth2 = X_cam2[2]
            
            # Check if the point is in front of both cameras.
            if depth1 > 0 and depth2 > 0:
                count += 1
        
        # Save the candidate if it has the maximum number of points satisfying cheirality.
        if count > best_count:
            best_count = count
            best_pose = (C, R)
            best_points = X
            
    return best_pose, best_points


