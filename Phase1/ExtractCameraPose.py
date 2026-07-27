import numpy as np
np.random.seed(100)
def ExtractCameraPose(E):

    U, _, Vt = np.linalg.svd(E)

    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1

    W = np.array([[0, -1,  0],
                  [1,  0,  0],
                  [0,  0,  1]])


    C1 = U[:, 2]
    R1 = U @ W @ Vt
    if np.linalg.det(R1) < 0:  # Ensure det(R) = 1
        R1 = -R1
        C1 = -C1

    C2 = -U[:, 2]
    R2 = U @ W @ Vt
    if np.linalg.det(R2) < 0:  # Ensure det(R) = 1
        R2 = -R2
        C2 = -C2

    C3 = U[:, 2]
    R3 = U @ W.T @ Vt
    if np.linalg.det(R3) < 0:  # Ensure det(R) = 1
        R3 = -R3
        C3 = -C3

    C4 = -U[:, 2]
    R4 = U @ W.T @ Vt
    if np.linalg.det(R4) < 0:  # Ensure det(R) = 1
        R4 = -R4
        C4 = -C4


    poses = [(C1, R1), (C2, R2), (C3, R3), (C4, R4)]
    
    return poses



