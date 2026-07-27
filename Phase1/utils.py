import numpy as np
import cv2
import math
import argparse
import os
import random


def read_images(folder_path):

    grayscale_images = []
    files = [f for f in os.listdir(folder_path) if f.lower().endswith('.png')]
    files = sorted(files, key=lambda x: int(os.path.splitext(x)[0]))
    for filename in files:
        image_path = os.path.join(folder_path, filename)
        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Could not read file {image_path}")
            continue
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        grayscale_images.append(gray_image)
    
    return grayscale_images


def read_intrinsic_matrix(folder_path):

    calibration_file = os.path.join(folder_path, "calibration.txt") 
    try:
        intrinsic_matrix = np.loadtxt(calibration_file)
    except IOError:
        print(f"Error: Unable to read file {calibration_file}")
        return None
    
    return intrinsic_matrix



def read_matching_files(folder_path):
    matches_dict = {}

# Process matching1.txt through matching4.txt
    for i in range(1, 5):
        matching_file = os.path.join(folder_path, f"matching{i}.txt")
        
        with open(matching_file, 'r') as f:
            # First line contains number of features
            num_features = int(f.readline().split(':')[1])  # Fixed: Added to get the number
            
            # Read each feature line
            for line in f:
                data = line.strip().split()
                if not data:
                    continue
                
                # Number of matches for this feature
                num_matches = int(data[0])  # Fixed: Added index
                
                # Current image (i) coordinates
                x_curr = float(data[4])  # Fixed: Added index
                y_curr = float(data[5])  # Fixed: Added index
                
                # Process each match
                idx = 6  # Start index for matches data
                for _ in range(num_matches):
                    # Check if we have enough data for this match
                    if idx + 2 >= len(data):
                        break
                        
                    # Get matching image information
                    j = int(data[idx])        # matching image ID
                    x_match = float(data[idx + 1])  # x coordinate in image j
                    y_match = float(data[idx + 2])  # y coordinate in image j
                    
                    # Create key for image pair (smaller index first)
                    pair = (min(i, j), max(i, j))
                    
                    # Initialize list for this pair if needed
                    if pair not in matches_dict:
                        matches_dict[pair] = []
                    
                    # Create the match coordinates list
                    match_entry = [x_curr, y_curr, x_match, y_match]
                    
                    # Add the match coordinates only if this exact match is not already present
                    if match_entry not in matches_dict[pair]:
                        matches_dict[pair].append(match_entry)
                    
                    idx += 3  # Move to next match

    for pair in matches_dict:
        matches_dict[pair] = np.array(matches_dict[pair])
        
    return matches_dict


def read_matching_files_modified(folder_path):
    matches_dict = {}


    for i in range(1, 5):
        matching_file = os.path.join(folder_path, f"matching{i}.txt")
        
        with open(matching_file, 'r') as f:

            num_features = int(f.readline().split(':')[1])
            
 
            for line in f:
                data = line.strip().split()
                if not data:
                    continue
                
                # Number of matches for this feature
                num_matches = int(data[0])
                
                # Current image (i) coordinates
                x_curr = float(data[4])
                y_curr = float(data[5])
                
                # Process each match
                idx = 6  # Start index for matches data
                for _ in range(num_matches):
                    # Check if we have enough data for this match
                    if idx + 2 >= len(data):
                        break
                        
                    # Get matching image information
                    j = int(data[idx])        # matching image ID
                    x_match = float(data[idx + 1])  # x coordinate in image j
                    y_match = float(data[idx + 2])  # y coordinate in image j
                    
                    # Create key for image pair (smaller index first)
                    pair = (min(i, j), max(i, j))
                    
                    # Initialize list for this pair if needed
                    if pair not in matches_dict:
                        matches_dict[pair] = []
                    
   
                    if i < j:
                        match_entry = [(i, x_curr, y_curr), (j, x_match, y_match)]
                    else:
                        match_entry = [(j, x_match, y_match), (i, x_curr, y_curr)]
                    
                    # Add the match only if this exact match is not already present
                    if match_entry not in matches_dict[pair]:
                        matches_dict[pair].append(match_entry)
                    
                    idx += 3  # Move to next match

    return matches_dict



def draw_and_save_matches(image1, image2, x1_inliers, x2_inliers,
                          x1_outliers=None, x2_outliers=None,
                          save_path=None):
    
    kp1_inliers = [cv2.KeyPoint(p[0], p[1], 1) for p in x1_inliers]
    kp2_inliers = [cv2.KeyPoint(p[0], p[1], 1) for p in x2_inliers]
    
    matches_inliers = [cv2.DMatch(i, i, 0) for i in range(len(kp1_inliers))]
    # color_image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2BGR)

    # color_image2 = cv2.cvtColor(image2, cv2.COLOR_GRAY2BGR)
    color_image1 = image1
    color_image2 = image2

    # Draw inlier matches (green lines)
    result_image_i = cv2.drawMatches(color_image1, kp1_inliers,
                                   color_image2, kp2_inliers,
                                   matches_inliers, None,
                                   matchColor=(0, 255, 0),
                                   singlePointColor=(255, 255, 255))
    
    # If outliers are provided, draw them as red lines
    if x1_outliers is not None and x2_outliers is not None:
        kp1_outliers = [cv2.KeyPoint(p[0], p[1], 1) for p in x1_outliers]
        kp2_outliers = [cv2.KeyPoint(p[0], p[1], 1) for p in x2_outliers]
        
        matches_outliers = [cv2.DMatch(i, i, 0) for i in range(len(kp1_outliers))]
        
        result_image_o = cv2.drawMatches(color_image1, kp1_outliers,
                                       color_image2, kp2_outliers,
                                       matches_outliers, None,
                                       matchColor=(0, 0, 255),
                                       singlePointColor=(255, 255, 255))
        
    
    # Save the resulting image
    if save_path is not None:
        cv2.imwrite(save_path, result_image_i) # only inliers


def project_points(P, X):

    # Multiply with projection matrix
    X_projected_homog = (P @ X.T).T
    
    # Normalize homogeneous coordinates
    x_projected = X_projected_homog[:, :2] / X_projected_homog[:, 2][:, np.newaxis]
    return x_projected




def visualize_lines(img_1,img_2,lines,pts1,pts2):

    h,w,_ = img_1.shape

    for h,point1,point2 in zip(lines,pts1,pts2):
        colour = tuple(np.random.randint(0,255,3).tolist())
        x0,y0 = map(int, [0, -h[2]/h[1] ])
        x1,y1 = map(int, [w, -(h[2]+h[0]*w)/h[1] ])
        img_1 = cv2.line(img_1, (x0,y0), (x1,y1), colour,1)
        img_1 = cv2.circle(img_1,(int(point1[0]), int(point1[1])),3,colour, -1)
        img_2 = cv2.circle(img_2,(int(point2[0]), int(point2[1])),3,colour, -1)
    return img_1,img_2




def read_and_store_matches_trimmed(file_path, ransac_points, tol=1e-3):

    good_points = [tuple(point) for point in ransac_points]
    
    def point_matches(p1, p2, tol):
        return abs(p1[0] - p2[0]) < tol and abs(p1[1] - p2[1]) < tol

    # Predefine the dictionary with preset keys.
    matches_dict = {
        (1, 2): [],
        (1, 2, 3): [],
        (1, 2, 3, 4): [],
        (1, 2, 3, 4, 5): []
    }
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    

    feature_lines = lines[1:]
    
    for line in feature_lines:
        parts = line.strip().split()
        if not parts:
            continue
        
        try:
            # The first token represents the total number of images in this track (including image 1).
            total_images = int(parts[0])
        except ValueError:
            continue
        
        try:
            # Tokens 4 and 5 are the (u, v) coordinates for image 1.
            u1, v1 = map(float, parts[4:6])
        except ValueError:
            continue
        
        pt1 = (u1, v1)
        # Check if the image 1 point is among the RANSAC good points (within tolerance).
        if not any(point_matches(pt1, gp, tol) for gp in good_points):
            continue
        
        # Build the complete track.
        track = [(1, u1, v1)]
        for i in range(total_images - 1):
            base = 6 + i * 3
            try:
                image_id = int(parts[base])
                u, v = map(float, parts[base + 1: base + 3])
            except (ValueError, IndexError):
                track = []
                break
            track.append((image_id, u, v))
        
        if not track:
            continue
        
        # Gather the set of image IDs present in this track.
        track_images = set(pt[0] for pt in track)

        for key in matches_dict:
            if set(key).issubset(track_images):

                trimmed_track = []
                for img in key:
                    # Locate the point corresponding to the current image.
                    for point in track:
                        if point[0] == img:
                            trimmed_track.append(point)
                            break
                
                # Check for duplicates before adding the trimmed track.
                if trimmed_track not in matches_dict[key]:
                    matches_dict[key].append(trimmed_track)
    
    return matches_dict




def extract_image3_and_world_points(match_dict, key, image1_points, world_points):

    common_tracks = []
    for track in match_dict[key]:
        if len(track) == len(key):  # Ensure the track has points for all images in the key
            common_tracks.append(track)


    image1_common_points = [track[0][1:] for track in common_tracks]  # Points from image 1


    indices = []
    for point in image1_common_points:
        idx = np.where((image1_points == point).all(axis=1))[0]
        if len(idx) > 0:
            indices.append(idx[0])


    corresponding_world_points = [world_points[i] for i in indices]

    image3_points = [track[2][1:] for track in common_tracks]  # Points from image 3

    return image3_points, corresponding_world_points

def extract_image_points_and_world_points(match_dict, key, image1_points, world_points):

    common_tracks = []
    for track in match_dict[key]:
        if len(track) == len(key):  # Ensure the track has points for all images in the key
            common_tracks.append(track)


    image1_common_points = [track[0][1:] for track in common_tracks]  # Points from image 1


    indices = []
    for point in image1_common_points:
        idx = np.where((image1_points == point).all(axis=1))[0]
        if len(idx) > 0:
            indices.append(idx[0])


    corresponding_world_points = [world_points[i] for i in indices]
    image_index = len(key) - 1
    image_points = [track[image_index][1:] for track in common_tracks]  # Points from the specified image

    return image_points, image1_common_points, corresponding_world_points

