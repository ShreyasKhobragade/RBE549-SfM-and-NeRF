import numpy as np
import random
from EstimateFundamentalMatrix import estimate_fundamental_matrix
np.random.seed(100)
def ransac_fundamental_matrix(matches, threshold=0.1, iterations=1000):

    max_inliers = 0
    best_F = None
    best_inlier_mask = None


    x1 = matches[:, :2]  
    x2 = matches[:, 2:]  
    print('x1, shape:',x1.shape[0])
    for _ in range(iterations):
        # Randomly sample 8 correspondences
        if len(x1) < 8:
            break  # Not enough correspondences for RANSAC
        indices = np.random.choice(x1.shape[0], 8, replace=False)
        sampled_x1 = x1[indices]
        sampled_x2 = x2[indices]

        # Estimate Fundamental Matrix using the sampled points
        F_candidate = estimate_fundamental_matrix(sampled_x1, sampled_x2)

        # Compute epipolar constraint |x2^T F x1|
        ones_col = np.ones((x1.shape[0], 1))
        x1_homogeneous = np.hstack((x1, ones_col))
        x2_homogeneous = np.hstack((x2, ones_col))

        errors = np.abs(np.sum(x2_homogeneous * (F_candidate @ x1_homogeneous.T).T, axis=1)) / 8
        # Identify inliers based on threshold
        inlier_mask = errors < threshold

        # Count inliers and update best model if necessary
        num_inliers = np.sum(inlier_mask)
        if num_inliers > max_inliers:
            max_inliers = num_inliers
            best_F = F_candidate
            best_F = best_F / best_F[2, 2]  # Normalize F
            best_inlier_mask = inlier_mask

    return best_F, best_inlier_mask
