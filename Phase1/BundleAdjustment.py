import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import cv2
from scipy.spatial.transform import Rotation




def bundle_adjustment_sparsity(no_cameras, no_pts, camera_idx, pt_idx):
    m = camera_idx.size * 2
    n = no_cameras * 6 + no_pts * 3
    A = lil_matrix((m, n), dtype=int)
    i = np.arange(camera_idx.size)
    for j in range(6):
        A[2 * i, camera_idx * 6 + j] = 1
        A[2 * i + 1, camera_idx * 6 + j] = 1
    for j in range(3):
        A[2 * i, no_cameras * 6 + pt_idx * 3 + j] = 1
        A[2 * i + 1, no_cameras * 6 + pt_idx * 3 + j] = 1
    return A

def reprojection_error(params, pixel_matrix, visibility_matrix, no_cameras, no_pts, K):

    camera_euler_angles = params[:no_cameras * 3].reshape((no_cameras, 3))
    camera_Rs = [Rotation.from_euler('zyx', r).as_matrix() for r in camera_euler_angles]
    camera_Rs = np.array(camera_Rs)
    camera_Ts = params[no_cameras * 3:no_cameras * 6].reshape((no_cameras, 3))
    world_points = params[no_cameras * 6:].reshape((no_pts, 3))
    
    error = []
    for point_idx, visibility_row in enumerate(visibility_matrix):
        x0 = np.append(world_points[point_idx], 1)
        for image_idx, visible in enumerate(visibility_row):
            if visible:  # Check if the point is visible in the current image

                img_pts_2d = np.array(pixel_matrix[point_idx, image_idx])
                R = camera_Rs[image_idx]
                T = camera_Ts[image_idx]

                P = K @ np.hstack((R, -R @ T.reshape(3, 1)))
                projected_pts = P @ x0
                projected_pts = projected_pts[:2] / projected_pts[2]

                Ex = np.abs(img_pts_2d[0] - projected_pts[0])**2
                Ey = np.abs(img_pts_2d[1] - projected_pts[1])**2
                E = np.array([Ex, Ey])
                error.append(E.ravel())

    return np.array(error).ravel()

def bundleAdjustment(final_poses, world_points, visibility_matrix, pixel_matrix, K):
    
    camera_idx = []
    pt_idx = []
    for i, row in enumerate(visibility_matrix):
        for j, visible in enumerate(row):
            if visible:
                camera_idx.append(j)
                pt_idx.append(i)
    camera_idx, pt_idx = np.array(camera_idx), np.array(pt_idx)

    rotation_matrices = [pose[0] for pose in final_poses]
    translation_vectors = [pose[1] for pose in final_poses]

    R_every = np.array(rotation_matrices)
    C_every = np.array(translation_vectors)

    no_pts = len(world_points)
    no_cameras = len(final_poses)
    R_every = [Rotation.from_matrix(r).as_euler('zyx') for r in R_every]
    R_every = np.array(R_every)
    
    initial_params = np.hstack((R_every.ravel(), C_every.ravel(), world_points.ravel()))

    A = bundle_adjustment_sparsity(no_cameras, no_pts, camera_idx, pt_idx)

    result = least_squares(
    fun=reprojection_error,
    jac_sparsity=A,
    method="dogbox",  
    x0=initial_params,
    ftol=1e-35,
    xtol=1e-35,
    gtol=1e-15,
    verbose=2,
    x_scale='jac',
    max_nfev=1000000,
    args=(pixel_matrix, visibility_matrix, no_cameras, no_pts, K)
)

    corrected_params = result.x
    corrected_R = corrected_params[:no_cameras * 3].reshape((no_cameras, 3))
    corrected_R = [Rotation.from_euler('zyx', r, degrees=True).as_matrix() for r in corrected_R]
    corrected_C = corrected_params[no_cameras * 3:no_cameras * 6].reshape((no_cameras, 3))
    optimized_world_points = corrected_params[no_cameras * 6:].reshape((no_pts, 3))
    
    return corrected_R, corrected_C, optimized_world_points




