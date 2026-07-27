import numpy as np
np.random.seed(100)


def estimate_fundamental_matrix(x1, x2):

    # Normalize the coordinates
    x1, T1 = normalize_points(x1)
    x2, T2 = normalize_points(x2)

    A = np.zeros((x1.shape[0],9))
    for i in range(x1.shape[0]):

        x_1,y_1 = x1[i][0], x1[i][1]
        x_2,y_2 = x2[i][0], x2[i][1]
        A[i] = np.array([x_1*x_2, x_2*y_1, x_2, y_2*x_1, y_2*y_1, y_2, x_1, y_1, 1])


    U,S,V = np.linalg.svd(A)

    # print(S)
    F = V.T[:, -1].reshape(3,3)

    U,S,V = np.linalg.svd(F)
    # print(S)
    S[2] = 0                            #rank 2 constraint
    F = np.dot(U,np.dot(np.diag(S),V))
    # print("F before normalization", F)
    F = np.dot(T2.T, np.dot(F, T1))   #This is given in algorithm for normalization
    #F = F / F[2,2]

    return F

def normalize_points(points):

    mean = np.mean(points, axis=0)
    std_dev = np.std(points)
    
    scale_factor = np.sqrt(2) / std_dev
    
    T = np.array([[scale_factor, 0, -scale_factor * mean[0]],
                  [0, scale_factor, -scale_factor * mean[1]],
                  [0, 0, 1]])
    
    points_homogeneous = np.hstack((points, np.ones((points.shape[0], 1))))
    
    normalized_points_homogeneous = (T @ points_homogeneous.T).T
    
    return normalized_points_homogeneous[:, :2], T


















# def estimate_fundamental_matrix1(x1, x2):
#     """
#     Estimate the fundamental matrix using the normalized eight-point algorithm.

#     Args:
#         x1: Nx2 array of points from the first image.
#         x2: Nx2 array of corresponding points from the second image.

#     Returns:
#         F: The estimated Fundamental Matrix (3x3).
#     """
#     # Normalize points
#     x1_normalized, T1 = normalize_points(x1)
#     x2_normalized, T2 = normalize_points(x2)
    
#     # Construct matrix A for Ax = 0
#     A = []
#     for i in range(x1.shape[0]):
#         u1, v1 = x1_normalized[i]
#         u2, v2 = x2_normalized[i]
#         A.append([u1 * u2, u1 * v2, u1,
#                   v1 * u2, v1 * v2, v1,
#                   u2, v2, 1])
    
#     A = np.array(A)
    
#     # Solve for F using SVD
#     _, _, Vt = np.linalg.svd(A)
#     F_initial = Vt[-1].reshape(3, 3)
    
#     # Enforce rank-2 constraint on F
#     U, S, Vt = np.linalg.svd(F_initial)
#     S[2] = 0  # Set the smallest singular value to zero
#     F_rank_2 = U @ np.diag(S) @ Vt
    
#     # Denormalize F back to original coordinates
#     F_final = T2.T @ F_rank_2 @ T1
#     F_final = F_final / F_final[2, 2]  # Normalize F
#     return F_final