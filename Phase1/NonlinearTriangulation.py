import numpy as np
from scipy.optimize import least_squares

def nonlinear_triangulation(X_linear, points1, points2, P1, P2):

    def reprojection_error(X, points1, points2, P1, P2):

        X_homogeneous = X
  
        proj1 = P1 @ X_homogeneous.T
        proj2 = P2 @ X_homogeneous.T


        proj1 /= proj1[2]
        proj2 /= proj2[2]


        residuals1 = proj1[:2].T - points1
        residuals2 = proj2[:2].T - points2

        return np.hstack((residuals1.ravel(), residuals2.ravel()))


    X_refined = []
    for i in range(X_linear.shape[0]):

        x0 = X_linear[i]


        result = least_squares(
            reprojection_error,
            x0,
            args=(points1[i:i+1], points2[i:i+1], P1, P2),
            method='trf'  
        )

        X_refined.append(result.x)

    return np.array(X_refined)





