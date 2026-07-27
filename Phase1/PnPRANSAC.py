import numpy as np
from LinearPnP import *

np.random.seed(100)




def PnPRANSAC(corresponding_world_points, image3_points, K, threshold=5.0, max_iterations=100):

    best_inliers = []
    best_R = None
    best_t = None

    # Convert inputs to NumPy arrays
    X_world = np.array(corresponding_world_points)
    # print('X_world:',X_world)
    x_image = np.array(image3_points)


    N = len(corresponding_world_points)
    # max_iterations = 1
    for _ in range(max_iterations):
        # Randomly sample at least six correspondences
        indices = np.random.choice(N, size=6, replace=False)
        X_sampled = X_world[indices]
        
        x_sampled = x_image[indices]
 
        # Estimate pose using LinearPnP
        R, t = LinearPnP(X_sampled, x_sampled, K)

        # Compute reprojection error for all points
        X_homogeneous = np.hstack((X_world, np.ones((N, 1))))  # Convert to homogeneous coordinates
       
        P = K @ np.hstack((R, -R @ t.reshape(3, 1)))
              
        projected_points_homogeneous = P @ X_homogeneous.T

        projected_points_homogeneous = projected_points_homogeneous.T  # Transpose to shape: (N x 3)
  
        projected_points = projected_points_homogeneous[:, :2] / projected_points_homogeneous[:, [2]]

        errors = np.linalg.norm(projected_points - x_image, axis=1)


        # Identify inliers based on reprojection error
        inliers = np.where(errors < threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers.tolist()
            best_R = R
            best_t = t

    return best_R, best_t, best_inliers

