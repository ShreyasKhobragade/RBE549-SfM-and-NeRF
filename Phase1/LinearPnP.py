import numpy as np





def LinearPnP(X_world, x_image, K):


    N = X_world.shape[0]
    A = []

    for i in range(N):
        X = X_world[i]
        #u, v = x_normalized[i]
        u,v = x_image[i]

        # Construct rows for A
        A.append(np.hstack((X, [1], np.zeros(4), -u * X, [-u])))
        A.append(np.hstack((np.zeros(4), X, [1], -v * X, [-v])))

    A = np.array(A)

    # Solve for P using SVD
    _, _, Vt = np.linalg.svd(A)
    P = Vt[-1].reshape(3, 4)

    temp = np.linalg.inv(K) @ P[:, :3]
    U_t, D_t, V_t = np.linalg.svd(temp)
    R = U_t @ V_t
    C = np.linalg.inv(K) @ P[:, 3]/D_t[0]
    if np.linalg.det(R) < 0:
        R = -R
        C = -C
    
    C = -R.T@C
    return R, C






