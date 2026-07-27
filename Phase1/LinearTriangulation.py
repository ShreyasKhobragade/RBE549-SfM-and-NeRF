import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
np.random.seed(100)
def linear_triangulation(P1, P2, pts1, pts2):

    num_points = pts1.shape[0]
    X = np.zeros((num_points, 4))
    
    for i in range(num_points):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]
        A = np.array([
            x1 * P1[2, :] - P1[0, :],
            y1 * P1[2, :] - P1[1, :],
            x2 * P2[2, :] - P2[0, :],
            y2 * P2[2, :] - P2[1, :]
        ])
        
        # Solve for X using SVD.
        _, _, Vt = np.linalg.svd(A)
        X_homog = Vt[-1]
        X[i, :] = X_homog / X_homog[-1]  # Normalize to convert from homogeneous to Euclidean.
        
    return X



