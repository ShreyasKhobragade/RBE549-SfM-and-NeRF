import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def reprojection_loss_pnp(params, X_world, x_image, K):
    # Extract quaternion and translation from parameters
    q = params[3:]  # First four elements are quaternion
    t = params[:3]  # Last three elements are translation

    # Convert quaternion to rotation matrix
    R_mat = R.from_quat(q).as_matrix()

    # Compute projection matrix: P = K [R | t]
    P = K @ np.hstack((R_mat, -R_mat @ t.reshape(3, 1)))

    # Project all 3D points into the image plane
    X_homogeneous = np.hstack((X_world, np.ones((len(X_world), 1))))  # Add homogeneous coordinate
    projected_points_homogeneous = P @ X_homogeneous.T  # Shape: (3 x N)
    projected_points_homogeneous = projected_points_homogeneous.T  # Transpose to shape: (N x 3)
    # Convert from homogeneous to Cartesian coordinates
    projected_points = projected_points_homogeneous[:, :2] / projected_points_homogeneous[:, [2]]
    
    # Compute residuals (differences between observed and reprojected points)
    errors = np.sum(np.linalg.norm(projected_points - x_image, axis=1, ord=2))
    # Compute L2 reprojection errors for all points


    return errors  # Flatten into a single vector for least_squares




def NonlinearPnP(X_world, x_image, K, R_init, t_init):
    # Convert initial rotation matrix to quaternion
    q_init = R.from_matrix(R_init).as_quat()  # Quaternion format: [x, y, z, w]
    t_init = t_init.flatten()  # Ensure translation is a flat array

    # Combine initial parameters into a single array
    params_init = np.hstack(( t_init,q_init))

    # Solve using nonlinear least squares
    optim_params = least_squares(
        fun=reprojection_loss_pnp,
        x0=params_init,
        args=(X_world, x_image, K),  # Pass additional arguments as a tuple
    )

    # Extract refined parameters from result
    q_refined = optim_params.x[3:]  # Refined quaternion
    t_refined = optim_params.x[:3]  # Refined translation

    # Convert refined quaternion back to rotation matrix
    R_refined = R.from_quat(q_refined).as_matrix()

    return R_refined, t_refined

