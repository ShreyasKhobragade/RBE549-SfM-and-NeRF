# Create Your Own Starter Code :)
#!/usr/bin/env python3
import numpy as np
import cv2
import math
import argparse
import os
import random
from scipy.spatial.transform import Rotation
from EstimateFundamentalMatrix import *
from GetInlierRANSANC import ransac_fundamental_matrix
from EssentialMatrixFromFundamentalMatrix import EssentialMatrixFromFundamentalMatrix
from ExtractCameraPose import ExtractCameraPose
from DisambiguateCameraPose import disambiguate_camera_pose
from LinearTriangulation import linear_triangulation
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from NonlinearTriangulation import *
from NonlinearPnP import *
from PnPRANSAC import *
from BuildVisibilityMatrix import *
from BundleAdjustment import *
from utils import *
np.random.seed(100)



def main():
    # Add your code here
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--path",default = 'P2Data', type=str, help="Path to the main directory containing image sets")
    Parser.add_argument("--Threshold", default=0.005, type=float, help="RANSAC Threshold")
    Parser.add_argument("--Nmax", default=1000, type=int, help="RANSAC iterations")
    Parser.add_argument("--EdgeThresh", default=10, type=int, help="Edge Threshold for avoiding features matching from image edges")
    

    Args = Parser.parse_args()
    main_directory=os.path.abspath(Args.path)
    main_directory1='Data/IntermediateOutputImages'
    #print(f"Processing images from {main_directory}")
    if not os.path.exists("Data"):
        os.makedirs("Data")

# Create the "IntermediateOutputImages" subfolder if it doesn't exist
    if not os.path.exists(os.path.join("Data", "IntermediateOutputImages")):
        os.makedirs(os.path.join("Data", "IntermediateOutputImages"))
    images = read_images(main_directory)
    #print('no of images:', len(images))
    
    intrinsic_matrix = read_intrinsic_matrix(main_directory)
    #print('Intrinsic Matrix:',intrinsic_matrix)

    matches = read_matching_files(main_directory)
    print(matches.keys())
    #print(matches[(1, 3)])
    # Print number of matches between each image pair
    for (img1, img2), match_data in matches.items():
        print(f"Images {img1}-{img2}: {len(match_data)} matches")
    matches1 = matches.copy()
    matches1 = {k: matches1[k] for k in sorted(matches1.keys())}
    print(matches1.keys())
    
    output_folder = os.path.join(main_directory1, "ransac_matches")
    os.makedirs(output_folder, exist_ok=True)
    E_M=[]
    F_M=[]
    P_M=[]
    Inliners_X1_list=[]
    Inliners_X2_list=[]
    C_poses=[]
    final_poses=[]
    final_poses.append([np.eye(3), np.zeros((3, 1)).flatten()])
    print('***************  Estimating Fundamental Matrix ********************')
    for (img1_idx, img2_idx), match_data in matches1.items():
        
        
        F_best, inlier_mask = ransac_fundamental_matrix(match_data,
                                                        threshold=Args.Threshold,
                                                        iterations=Args.Nmax)

        inliers_x1 = match_data[inlier_mask][:, :2]
        Inliners_X1_list.append(inliers_x1)
        #print('inliers_x1:',len(inliers_x1))
        inliers_x2 = match_data[inlier_mask][:, 2:]
        Inliners_X2_list.append(inliers_x2)
        F = estimate_fundamental_matrix(inliers_x1, inliers_x2)
        F = F / F[2, 2]  # Normalize F

        F_M.append(F)

        outliers_x1 = match_data[~inlier_mask][:, :2]
        outliers_x2 = match_data[~inlier_mask][:, 2:]
        
        save_path = os.path.join(output_folder,
                                f"ransac_matches_{img1_idx}_{img2_idx}.png")
   
        
        draw_and_save_matches(images[img1_idx - 1], images[img2_idx - 1],
                            inliers_x1, inliers_x2,
                            outliers_x1, outliers_x2,
                            save_path=save_path)
        E = EssentialMatrixFromFundamentalMatrix(F_best, intrinsic_matrix)
        
        E_M.append(E)

    
        poses = ExtractCameraPose(E)
        C_poses.append(poses)




    image_pair = (1, 2)
    if image_pair in matches:
        num_points = len(matches[image_pair])


        pts1 = matches[image_pair][:num_points, :2]
        pts2 = matches[image_pair][:num_points, 2:]

    print('******************** Plotting Epipolar Lines ********************')


    lines1 = cv2.computeCorrespondEpilines(pts2.reshape(-1,1,2), 2,F_M[1])
    lines1 = lines1.reshape(-1,3)
    img5,img6 = visualize_lines(images[0].copy(),images[1].copy(),lines1,pts1,pts2)
    lines2 = cv2.computeCorrespondEpilines(pts1.reshape(-1,1,2), 1,F_M[1])
    lines2 = lines2.reshape(-1,3)
    img3,img4 = visualize_lines(images[1].copy(),images[0].copy(),lines2,pts2,pts1)
    plt.subplot(121),plt.imshow(img5)
    plt.subplot(122),plt.imshow(img3)
    


    output_path = os.path.join(main_directory1, "epipolar_lines_plot.png")
    plt.savefig(output_path)
    #plt.show()
    plt.close()


    colors = ['r', 'g', 'b', 'y'] 

    print('********************   Linear Triangulation Start  ********************')
    for i, (C, R) in enumerate(C_poses[0]):

        P1 = intrinsic_matrix @ np.hstack((np.eye(3), np.zeros((3, 1))))
        P2 = intrinsic_matrix @ np.hstack((R, -R @ C.reshape(3, 1)))
        
        X_homogeneous = linear_triangulation(P1, P2, Inliners_X1_list[0], Inliners_X2_list[0])
        X_euclidean = X_homogeneous[:, :3]/ X_homogeneous[:, -1][:, None]
        plt.axis([-30,30,-30,30])

        plt.scatter(X_euclidean[:, 0], X_euclidean[:, 2], label=f'Pose {i+1}', color=colors[i], s=2)





    # # Set plot labels and title
    plt.title("Triangulated Points in x-z Plane for All Camera Pose Combinations")
    plt.xlabel("X")
    plt.ylabel("Z")
    plt.legend()
    plt.grid()
    output_path = os.path.join(main_directory1, "linear_triangulation.png")
    plt.savefig(output_path)
    #plt.show()

    print('******************** Starting Cheirality Test ********************')

    best_pose, best_points = disambiguate_camera_pose(C_poses[0], Inliners_X1_list[0],Inliners_X2_list[0], intrinsic_matrix)
    # print(pts1)
    print("Best camera pose:")
    print("Translation (C):\n", best_pose[0])
    print("Rotation (R):\n", best_pose[1])
    C=best_pose[0]
    R=best_pose[1]
    final_poses.append((R,C))
    P1 = intrinsic_matrix @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = intrinsic_matrix @ np.hstack((R, -R @ C.reshape(3, 1)))
    P_M.append(P1)
    P_M.append(P2)
    pts1_projected = project_points(P1, best_points)
    pts2_projected = project_points(P2, best_points)



    print('********************  Starting Non-Linear Triangulation ********************')


    X_non_linear=nonlinear_triangulation(best_points, Inliners_X1_list[0], Inliners_X2_list[0], P1, P2)

    
    best_points = best_points[:, :3]/ best_points[:, -1][:, None]
    X_non_linear = X_non_linear[:, :3]/ X_non_linear[:, -1][:, None]

    fig, ax = plt.subplots()
    plt.scatter(best_points[:, 0], best_points[:, 2], label='linear', color='r', s=1)
    plt.scatter(X_non_linear[:, 0], X_non_linear[:, 2], label='non linear', color='b', s=1)
    for rotation, position, label in  [(np.eye(3), np.zeros((3, 1)), "1"), (R, C, "2")]:
        # Convert rotation matrix to Euler angles
        angles = Rotation.from_matrix(rotation).as_euler('XYZ')
        angles_deg = np.rad2deg(angles)
        ax.plot(position[0], position[2], marker=(3, 0, int(angles_deg[1])), markersize=15, linestyle='None', label=f'Camera {label}') 
        correction = -0.1
        ax.annotate(label, xy=(position[0] + correction, position[2] + correction))
    plt.axis([-20,20,-5,35])
    
    plt.title("Non Linear Triangulation")
    plt.xlabel("X")
    plt.ylabel("Z")
    plt.legend()
    plt.grid()
    output_path = os.path.join(main_directory1, "Non_Linear_Triangulation.png")
    plt.savefig(output_path)
 
    #plt.show()

    # best_points = best_points[:, :3] / best_points[:, -1][:, None]
    # X_non_linear = X_non_linear[:, :3] / X_non_linear[:, -1][:, None]

    # Create a 3D plot
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')

    # # Plot the linear and non-linear triangulated points
    # ax.scatter(best_points[:, 0], best_points[:, 1], best_points[:, 2], label='linear', color='r', s=1)
    # ax.scatter(X_non_linear[:, 0], X_non_linear[:, 1], X_non_linear[:, 2], label='nonlinear', color='b', s=1)

    # # Plot camera positions and orientations
    # for rotation, position, label in [(np.eye(3), np.zeros((3, 1)), "1"), (R, C, "2")]:
    #     # Convert rotation matrix to Euler angles
    #     angles = Rotation.from_matrix(rotation).as_euler('XYZ')
    #     angles_deg = np.rad2deg(angles)
        
    #     # Flatten position to ensure it is a 1D array
    #     position = position.flatten()
        
    #     # Plot camera position
    #     ax.scatter(position[0], position[1], position[2], marker=(3, 0, int(angles_deg[1])), s=50, label=f'Camera {label}')
        
    #     # Annotate camera with label
    #     ax.text(position[0] + 0.1, position[1] + 0.1, position[2] + 0.1, label)

    # # Set axis limits and labels
    # ax.set_xlim([-20, 20])
    # ax.set_ylim([-20, 20])
    # ax.set_zlim([-5, 35])
    # ax.set_xlabel("X")
    # ax.set_ylabel("Y")
    # ax.set_zlabel("Z")

    # # Add title and legend
    # plt.title("Triangulated Points in 3D Space for All Camera Pose Combinations")
    # plt.legend()
    # plt.grid()
    # plt.show()




    X_non_linear_hom = np.hstack((X_non_linear, np.ones((X_non_linear.shape[0], 1))))
    pts1_projected_nl = project_points(P1, X_non_linear_hom)
    pts2_projected_nl = project_points(P2, X_non_linear_hom)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Plot for Image 1
    ax1.imshow(images[0])
    ax1.scatter(Inliners_X1_list[0][:, 0], Inliners_X1_list[0][:, 1], color='r', label='Original Points', s=5)
    ax1.scatter(pts1_projected[:, 0], pts1_projected[:, 1], color='b', label='Projected Points Linear', marker='x', s=5)
    ax1.set_title("Original vs Projected Points on Image 1 Linear Triangulation")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.legend()
    ax1.grid(False)

    
    ax2.imshow(images[0])
    ax2.scatter(Inliners_X1_list[0][:, 0], Inliners_X1_list[0][:, 1], color='r', label='Original Points', s=5)
    ax2.scatter(pts1_projected_nl[:, 0], pts1_projected_nl[:, 1], color='b',
                label='Projected Points Non Linear', marker='x', s=5)
    ax2.set_title("Original vs Projected Points on Image 1 Non Linear Triangulation")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.legend()
    ax2.grid(False)

    plt.tight_layout()

    output_path = os.path.join(main_directory1, "OriginalvsProjected_points_After_Linear_Triangulation.png")
    plt.savefig(output_path)
 
    #plt.show()




    # print('Length of inliers',Inliners_X1_list )
    error_x = Inliners_X1_list[0][:, 0] - pts1_projected_nl[:, 0]

# Calculating error along y
    error_y = Inliners_X1_list[0][:, 1] - pts1_projected_nl[:, 1]

    # Calculating the mean error by averaging the errors along x and y
    mean_error = (np.mean(np.abs(error_x)) + np.mean(np.abs(error_y))) / 2


    print("Mean error linear triangulation:", mean_error)




    error_x = Inliners_X1_list[0][:, 0] - pts1_projected[:, 0]

# Calculating error along y
    error_y = Inliners_X1_list[0][:, 1] - pts1_projected[:, 1]

    # Calculating the mean error by averaging the errors along x and y
    mean_error = (np.mean(np.abs(error_x)) + np.mean(np.abs(error_y))) / 2


    print("Mean error  non linear triangulation:", mean_error)


    print('******************** Started PnP ********************')
    world_points = X_non_linear
    pts1_correspondence = Inliners_X1_list[0]

    pts1_correspondence_list = []


    camera_idx = 1


    for pt in pts1_correspondence:

        pts1_correspondence_list.append((camera_idx, pt[0], pt[1]))


    pts_correspondence_dict = {1: pts1_correspondence}



    file_path = "P2Data/matching1.txt"
    match_dict = read_and_store_matches_trimmed(file_path, Inliners_X1_list[0])

    key = (1, 2)   

    pts_correspondence = np.array([])

    pts2=[]
    pnp_error=0
    nl_pnp_error=0
    for i in range(2,len(images)):


        key = (*key, i+1)
        imagei_points, image1_common_points, corresponding_world_points = extract_image_points_and_world_points(match_dict, key, pts1_correspondence, world_points)
        R_ransac, t_ransac, inliers = PnPRANSAC(corresponding_world_points,
                                                imagei_points,
                                                intrinsic_matrix,
                                                threshold=10,
                                                max_iterations=1000)
        
        R_refined, t_refined = NonlinearPnP( corresponding_world_points, imagei_points, intrinsic_matrix, R_ransac, t_ransac)
        final_poses.append((R_refined, t_refined))


        P3_refined = intrinsic_matrix @ np.hstack((R_refined, -R_refined @ t_refined.reshape(3, 1)))
        P3_ransac = intrinsic_matrix @ np.hstack((R_ransac, -R_ransac @ t_ransac.reshape(3, 1)))
        P_M.append(P3_refined)


        X_non_linear_hom = np.hstack((corresponding_world_points, np.ones((len(corresponding_world_points), 1))))


        pts3_projected_refined = project_points(P3_refined, X_non_linear_hom)
        pts3_projected_ransac = project_points(P3_ransac, X_non_linear_hom)


        x_coords = [point[0] for point in imagei_points]
        y_coords = [point[1] for point in imagei_points]
   
  
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    
        axes[0].imshow(images[i])
        axes[0].scatter(x_coords, y_coords, color='r', label='Original Points', s=5)
        axes[0].scatter(pts3_projected_refined[:, 0], pts3_projected_refined[:, 1], 
                    color='b', label='Non-Linear PnP Projected Points', marker='x', s=5)
        axes[0].set_title("Original vs Non-Linear PnP Projected Points")
        axes[0].set_xlabel("X")
        axes[0].set_ylabel("Y")
        axes[0].legend()
        axes[0].grid(False)

        # Second subplot - Linear Projection
        axes[1].imshow(images[i])
        axes[1].scatter(x_coords, y_coords, color='r', label='Original Points', s=5)
        axes[1].scatter(pts3_projected_ransac[:, 0], pts3_projected_ransac[:, 1], 
                    color='b', label='Linear PnP Projected Points', marker='x', s=5)
        axes[1].set_title("Original vs Linear PnP Projected Points")
        axes[1].set_xlabel("X")
        axes[1].set_ylabel("Y")
        axes[1].legend()
        axes[1].grid(False)
        output_path = os.path.join(main_directory1, f"Linear_Non_LinearPnP_{i+1}.png")
        plt.savefig(output_path)
 



        # Adjust layout and display
        plt.tight_layout()
        #plt.show()

        x_error = x_coords - pts3_projected_ransac[:, 0]
        y_error = y_coords - pts3_projected_ransac[:, 1]
   
        
        mean_error = (np.mean(np.abs(x_error))+np.mean(np.abs(y_error)))/2
        pnp_error = pnp_error + mean_error


        x_error = x_coords - pts3_projected_refined[:, 0]
        y_error = y_coords - pts3_projected_refined[:, 1]
   

        mean_error = (np.mean(np.abs(x_error))+np.mean(np.abs(y_error)))/2
        nl_pnp_error= nl_pnp_error + mean_error
   






        if i==2:
            q = 4
            X_new = linear_triangulation(P_M[1], P_M[i], Inliners_X1_list[q], Inliners_X2_list[q])
            X_new = nonlinear_triangulation(X_new, Inliners_X1_list[q], Inliners_X2_list[q], P_M[1], P_M[i])

        if i==3:
            q = 5
            X_new = linear_triangulation(P_M[i-2], P_M[i], Inliners_X1_list[q], Inliners_X2_list[q])
            X_new = nonlinear_triangulation(X_new, Inliners_X1_list[q], Inliners_X2_list[q], P_M[i-2], P_M[i])

        if i==4:
            q = 6
            X_new = linear_triangulation(P_M[i-3], P_M[i], Inliners_X1_list[q], Inliners_X2_list[q])
            X_new = nonlinear_triangulation(X_new, Inliners_X1_list[q], Inliners_X2_list[q], P_M[i-3], P_M[i])
 
        
        for pt in Inliners_X1_list[q]:
            pts1_correspondence_list.append((2, pt[0], pt[1]))

        if pts_correspondence.size == 0:
            pts_correspondence = Inliners_X1_list[q]
        else:

            pts_correspondence = np.vstack((pts_correspondence, Inliners_X1_list[q]))


        X_new = X_new[:, :3] / X_new[:, -1][:, None]
        world_points = np.vstack((world_points, X_new))
        

    pts_correspondence_dict.update({2: pts_correspondence})

    print('Mean reprojection error after PnP:',pnp_error/3)
    print('Mean reprojection error after Non Linear PnP:',nl_pnp_error/3)


    
    fig, ax = plt.subplots()
    plt.scatter(world_points[:, 0], world_points[:, 2], label='newly added', color='r', s=1)
    for label, (rotation, position) in  enumerate(final_poses):
        angles = Rotation.from_matrix(rotation).as_euler('XYZ')
        angles_deg = np.rad2deg(angles)        
        ax.plot(position[0], position[2], marker=(3, 0, int(angles_deg[1])), markersize=15, linestyle='None', label=f'Camera {label+1}') 
        correction = -0.1
        ax.annotate(label+1, xy=(position[0] + correction, position[2] + correction))
    plt.axis([-20,20,-5,35])
    
    plt.title("Triangulated Points in x-z Plane for All Camera Pose Combinations using PnP")
    plt.xlabel("X")
    plt.ylabel("Z")
    plt.legend()
    plt.grid()
    output_path = os.path.join(main_directory1, "PnPresult.png")
    plt.savefig(output_path)
 
    #plt.show()




    new_matches = read_matching_files_modified(main_directory)
    print('keys match_dict:',match_dict.keys())
    print('keys new_matches:',new_matches.keys())

    keys_to_add = [(2, 3), (2, 4), (2, 5)]
    for key in keys_to_add:
        if key in new_matches:
            match_dict[key] = new_matches[key]




    print('******************** Building Visibility Matrix ********************')


    v2,u2 = BuildVisibilityMatrix(final_poses, world_points, pts1_correspondence_list, match_dict, main_directory)
    print('final_poses:',final_poses)

    print('******************** Starting Bundle Adjustment ********************')
    optimized_R_All, optimized_C_All, optimized_world_points=bundleAdjustment(final_poses, world_points,v2, u2, intrinsic_matrix)
    print('optimized_final_poses:',optimized_R_All, optimized_C_All)

    
    fig, ax = plt.subplots()
    plt.scatter(world_points[:, 0], world_points[:, 2], label='non optimised', color='r', s=1)
    plt.scatter(optimized_world_points[:, 0], optimized_world_points[:, 2], label='optimised world points', color='b', s=1)
    for label, (rotation, position) in  enumerate(zip(optimized_R_All, optimized_C_All)):
        # Convert rotation matrix to Euler angles
        angles = Rotation.from_matrix(rotation).as_euler('XYZ')
        angles_deg = np.rad2deg(angles)
        # print(f"Camera {label} position: {position}, orientation: {angles_deg}")
        
        ax.plot(position[0], position[2], marker=(3, 0, int(angles_deg[1])), markersize=15, linestyle='None', label=f'NewCamera {label+1}') 
        
        # Annotate camera with label
        correction = -0.1
        ax.annotate(label+1, xy=(position[0] + correction, position[2] + correction))

    plt.axis([-15,15,-5,25])
    
    plt.title("Bundle Adjusted Output")
    plt.xlabel("X")
    plt.ylabel("Z")
    plt.legend()
    plt.grid()
    output_path = os.path.join(main_directory1, "Bundle Adjustment.png")
    plt.savefig(output_path)
 
    #plt.show()

if __name__ == "__main__":
    main()
