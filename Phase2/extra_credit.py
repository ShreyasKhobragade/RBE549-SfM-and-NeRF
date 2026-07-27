import argparse
import glob
from tqdm import tqdm
import random
from torch.utils.tensorboard import SummaryWriter
import imageio
import torch
import matplotlib.pyplot as plt
import os
import numpy as np
import cv2
import json
from NeRFModel import *
import wandb
from torchmetrics.image import StructuralSimilarityIndexMeasure
from gif import *

wandb.init(
    # set the wandb project where this run will be logged
    project="Nerf"
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(0)

def loadDataset(data_path, mode):
    json_file = os.path.join(data_path, f"transforms_{mode}.json")
    
    with open(json_file, 'r') as f:
        transforms = json.load(f)
    
    camera_angle_x = transforms['camera_angle_x']
    
    # Load the first image to get dimensions
    first_image_path = os.path.join(data_path, transforms['frames'][0]['file_path'])
    print(first_image_path)
    first_image = cv2.imread(first_image_path)
    H, W = first_image.shape[:2]
    
    focal = 0.5 * W / np.tan(0.5 * camera_angle_x)
    
    images = []
    poses = []
    
    for frame in transforms['frames']:
        image_path = os.path.join(data_path, frame['file_path'])
        image = cv2.imread(image_path)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = image/255.0
            images.append(image)
            poses.append(np.array(frame['transform_matrix']))
    
    images = np.array(images)
    poses = np.array(poses)
    
    camera_info = {
        'focal_length': focal,
        'width': W,
        'height': H,
        'camera_angle_x': camera_angle_x
    }
    
    return images, poses, camera_info

def PixelToRay(camera_info, pose, pixel_coords, args):
    """
    Convert specific pixel coordinates to ray origins and directions.
    
    Input:
        camera_info: Dictionary containing focal length, width, height
        pose: Camera pose in world frame (single 4x4 transformation matrix)
        pixel_coords: Tuple of arrays (pixels_y, pixels_x) containing pixel coordinates
        args: Additional arguments
    
    Outputs:
        ray_origins: Origins of rays in world space
        ray_directions: Directions of rays in world space
    """
    focal_length = camera_info['focal_length']
    width = camera_info['width']
    height = camera_info['height']
    
    # Extract pixel coordinates
    pixels_y, pixels_x = pixel_coords
    
    # Calculate normalized device coordinates
    x = (pixels_x - width / 2) / focal_length
    y = -(pixels_y - height / 2) / focal_length
    
    # Create ray directions in camera space
    ray_dirs_camera = np.stack([x, y, -np.ones_like(x)], axis=-1)
    
    # Transform ray directions to world space
    ray_dirs_world = np.dot(ray_dirs_camera, pose[:3, :3].T)
    
    # Normalize ray directions
    ray_dirs_world = ray_dirs_world / np.linalg.norm(ray_dirs_world, axis=-1, keepdims=True)
    
    # Ray origins are the camera position in world coordinates
    ray_origins = np.broadcast_to(pose[:3, 3], ray_dirs_world.shape)
    
    return ray_origins, ray_dirs_world

def generateBatch(images, poses, camera_info, args):
    """
    Input:
        images: all images in dataset
        poses: corresponding camera pose in world frame
        camera_info: image width, height, camera matrix
        args: get batch size related information
    Outputs:
        A set of rays
    """
    batch_size = args.n_rays_batch
    height, width = camera_info['height'], camera_info['width']
    
    # Randomly select an image and its corresponding pose
    img_idx = np.random.randint(0, len(images))
    img = images[img_idx]
    pose = poses[img_idx]
    
    # Randomly select pixels
    pixels_y = np.random.randint(0, height, size=batch_size)
    pixels_x = np.random.randint(0, width, size=batch_size)
    
    # Get corresponding ground truth RGB values
    target_rgb = img[pixels_y, pixels_x]
    
    # Generate rays for selected pixels using PixelToRay
    ray_origins, ray_directions = PixelToRay(camera_info, pose, (pixels_y, pixels_x), args)
    

    ray_origins = torch.from_numpy(ray_origins.copy()).float().to(device)
    ray_directions = torch.from_numpy(ray_directions.copy()).float().to(device)
    target_rgb = torch.from_numpy(target_rgb.copy()).float().to(device)

    
    # Package as a "set of rays" dictionary
    rays = {
        'origins': ray_origins,        # [batch_size, 3]
        'directions': ray_directions,  # [batch_size, 3]
        'target_rgb': target_rgb       # [batch_size, 3]
    }
    
    return rays

def render(model, rays_origin, rays_direction, args):
    """
    Input:
        model: NeRF model
        rays_origin: origins of input rays
        rays_direction: direction of input rays
        args: arguments containing number of samples
    Outputs:
        rgb values of input rays
    """
    # Hardcoded near and far planes instead of using args
    near = 2.0  # Default near plane distance
    far = 6.0   # Default far plane distance
    
    batch_size = rays_origin.shape[0]
    device = rays_origin.device
    
    # Determine whether to use stratified sampling based on mode
    perturb = False
    if hasattr(args, 'mode') and args.mode == 'train':
        perturb = True
    
    # Generate evenly spaced intervals between near and far
    t_vals = torch.linspace(near, far, args.n_sample + 1, device=device)
    
    # Compute bin midpoints and sizes for stratified sampling
    bin_mids = 0.5 * (t_vals[:-1] + t_vals[1:])
    
    if perturb:
        # Random offsets within each bin (stratification)
        lower = t_vals[:-1].unsqueeze(0)
        upper = t_vals[1:].unsqueeze(0)
        t_rand = torch.rand([batch_size, args.n_sample], device=device)
        
        # Sample points randomly within each bin
        t_samples = lower + (upper - lower) * t_rand
    else:
        # No perturbation (for evaluation), use bin midpoints
        t_samples = bin_mids.unsqueeze(0).expand(batch_size, -1)
    
    # Compute sampled points along each ray
    points = rays_origin.unsqueeze(1) + rays_direction.unsqueeze(1) * t_samples.unsqueeze(-1)
    
    points_shape = points.shape
    # Flatten points and directions for batched evaluation
    flattened_points = points.reshape(-1, 3)
    
    # Create directions for each point (same direction for all points along a ray)
    directions = rays_direction.unsqueeze(1).expand_as(points)
    flattened_directions = directions.reshape(-1, 3)
    
    # Evaluate model at each point
    rgb, sigma = model(flattened_points, flattened_directions)
    
    # Reshape back to [batch_size, n_sample, 3/1]
    rgb = rgb.reshape(points_shape[0], points_shape[1], 3)
    sigma = sigma.reshape(points_shape[0], points_shape[1], 1)
    
    # Calculate distances between samples
    delta_dists = t_vals[1:] - t_vals[:-1]
    deltas = delta_dists.unsqueeze(0).expand(batch_size, -1).unsqueeze(-1)
    
    # Add an infinite delta at the end
    delta_inf = torch.tensor([1e10], device=device).expand(batch_size, 1, 1)
    deltas = torch.cat([deltas, delta_inf], dim=1)
    
    # Calculate alpha values (opacity)
    sigma_padded = torch.cat([sigma, torch.zeros_like(sigma[:, :1, :])], dim=1)
    alpha = 1.0 - torch.exp(-sigma_padded * deltas)
    
    # Calculate transmittance (probability of light passing through all previous samples)
    transmittance = torch.cumprod(1.0 - alpha + 1e-10, dim=1)
    transmittance = torch.roll(transmittance, 1, dims=1)
    transmittance[:, 0] = 1.0
    
    # Calculate weights for each sample's contribution to the final color
    weights = alpha * transmittance
    
    # Calculate final color by integrating along the ray
   # rgb_map = torch.sum(weights * rgb, dim=1)
    rgb_padded = torch.cat([rgb, torch.zeros_like(rgb[:, :1, :])], dim=1)

# Calculate final color
    rgb_map = torch.sum(weights * rgb_padded, dim=1)
    
    return rgb_map



def loss(groundtruth, prediction):
    """
    Calculate Mean Squared Error loss between ground truth and predicted RGB values.
    
    Input:
        groundtruth: Target RGB values [batch_size, 3]
        prediction: Predicted RGB values [batch_size, 3]
    Output:
        MSE loss value
    """
    return torch.mean((groundtruth - prediction) ** 2)

def loss_to_psnr(groundtruth, prediction, max_pixel_value=1.0):
    """
    Calculate PSNR (Peak Signal-to-Noise Ratio) from ground truth and predicted RGB values.

    Args:
        groundtruth: Target RGB values [batch_size, 3].
        prediction: Predicted RGB values [batch_size, 3].
        max_pixel_value: Maximum possible pixel value (default is 255 for 8-bit images).

    Returns:
        psnr: The Peak Signal-to-Noise Ratio value.
    """
    # Compute Mean Squared Error (MSE)
    mse = torch.mean((groundtruth - prediction) ** 2)
    
    # Handle case where MSE is zero to avoid division by zero
    if mse == 0:
        return float('inf')  # Perfect match leads to infinite PSNR
    
    # Compute PSNR using the formula
    psnr = 10 * torch.log10((max_pixel_value ** 2) / mse)
    
    return psnr

def train(images, poses, camera_info, args):
    """
    Train the NeRF model.
    """
    # Create output directories if they don't exist
    os.makedirs(args.checkpoint_path, exist_ok=True)
    os.makedirs(args.logs_path, exist_ok=True)
    
    # Initialize the model
    #model = NeRFmodel(embed_pos_L=args.n_pos_freq, embed_dir_L=args.n_dirc_freq).to(device)
    if args.positional_encoding == True:
        model = NeRFmodel(embed_pos_L=args.n_pos_freq, embed_dir_L=args.n_dirc_freq).to(device)
    else:
        model = NeRFmodel2().to(device)

    
    # Load checkpoint if specified
    if args.load_checkpoint:
        checkpoint_files = [f for f in os.listdir(args.checkpoint_path) if f.endswith('.pth')]
        if checkpoint_files:
            latest_checkpoint = sorted(checkpoint_files)[-1]
            checkpoint_path = os.path.join(args.checkpoint_path, latest_checkpoint)
            print(f"Loading checkpoint from {checkpoint_path}")
            model.load_state_dict(torch.load(checkpoint_path))
    
    # Set up optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lrate))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[2,4,8], gamma=0.5)
    # Set up tensorboard writer
    writer = SummaryWriter(args.logs_path)
    
    # Initialize best loss
    best_loss = float('inf')
    model.train()
    # Training loop
    for iteration in tqdm(range(int(args.max_iters))):
        # Generate ray batch
        rays = generateBatch(images, poses, camera_info, args)
        
        # Forward pass
        rgb_predicted = render(model, rays['origins'], rays['directions'], args)
        
        
        # Calculate loss
        loss_value = loss(rays['target_rgb'], rgb_predicted)
        psnr = loss_to_psnr(rays['target_rgb'], rgb_predicted)
        
        # Backpropagation
        optimizer.zero_grad()
        loss_value.backward()
        optimizer.step()
        scheduler.step()
        # Log progress
        if iteration % 100 == 0:
            print(f"Iteration {iteration}, Loss: {loss_value.item():.6f}")
            writer.add_scalar('Loss/train', loss_value.item(), iteration)
        
        # Save checkpoint
        if iteration % int(args.save_ckpt_iter) == 0:
            checkpoint_path = os.path.join(args.checkpoint_path, f"model_{iteration}.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint saved to {checkpoint_path}")
            
            # Update best loss
            if loss_value.item() < best_loss:
                best_loss = loss_value.item()
                best_checkpoint_path = os.path.join(args.checkpoint_path, "model_best.pth")
                torch.save(model.state_dict(), best_checkpoint_path)
                print(f"New best model saved with loss {best_loss:.6f}")

        wandb.log({"Training loss": loss_value, "Training PSNR": psnr, "Epoch": iteration})
    
    # Save final model
    final_checkpoint_path = os.path.join(args.checkpoint_path, "model_final.pth")
    torch.save(model.state_dict(), final_checkpoint_path)
    print(f"Training completed. Final model saved to {final_checkpoint_path}")
    wandb.finish()

def PSNR(gt, pred):
    # Convert to tensor
    gt = torch.tensor(gt)
    pred = torch.tensor(pred)
    mse = torch.mean((gt - pred) ** 2)
    return 10 * torch.log10(1.0 / mse)

def SSIM(gt, pred):
    # Convert to tensor
    gt = torch.tensor(gt).permute(2, 0, 1).unsqueeze(0)
    pred = torch.tensor(pred).permute(2, 0, 1).unsqueeze(0)
    # Calculate SSIM
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
    return ssim(pred, gt)

def test(images, poses, camera_info, args):
    """
    Test the NeRF model by rendering novel views.
    """
    # Create output directory
    os.makedirs(args.images_path, exist_ok=True)
    
    # Initialize the model
    #model = NeRFmodel(embed_pos_L=args.n_pos_freq, embed_dir_L=args.n_dirc_freq).to(device)
    if args.positional_encoding == True:
        model = NeRFmodel(embed_pos_L=args.n_pos_freq, embed_dir_L=args.n_dirc_freq).to(device)
    else:
        model = NeRFmodel2().to(device)
    
    # Load checkpoint
    if args.load_checkpoint:
        checkpoint_path = os.path.join(args.checkpoint_path, "model_55000.pth")
        if os.path.exists(checkpoint_path):
            model.load_state_dict(torch.load(checkpoint_path))
            print(f"Model loaded from {checkpoint_path}")
        else:
            checkpoint_path = os.path.join(args.checkpoint_path, "model_best.pth")
            if os.path.exists(checkpoint_path):
                model.load_state_dict(torch.load(checkpoint_path))
                print(f"Model loaded from {checkpoint_path}")
            else:
                print("No checkpoint found. Please train the model first.")
                return
    
    # Set model to evaluation mode
    model.eval()
    
    # Get image dimensions
    height, width = camera_info['height'], camera_info['width']
    
    # Create test poses (either use existing ones or create novel views)
    test_poses = poses  # Use existing poses for testing
    
    PSNR_ = []
    SSIM_ = []

    # Render images for each test pose
    with torch.no_grad():
        for idx, pose in enumerate(tqdm(test_poses)):
            # Create all rays for this image
            all_rays_origins = []
            all_rays_directions = []
            
            # Generate rays for each pixel
            for i in range(height):
                for j in range(width):
                    # Convert pixel coordinates to rays
                    ray_origins, ray_directions = PixelToRay(
                        camera_info, 
                        pose, 
                        (np.array([i]), np.array([j])), 
                        args
                    )
                    
                    all_rays_origins.append(ray_origins[0])
                    all_rays_directions.append(ray_directions[0])
            
            # Convert to tensors
            all_rays_origins = torch.tensor(np.stack(all_rays_origins), dtype=torch.float32).to(device)
            all_rays_directions = torch.tensor(np.stack(all_rays_directions), dtype=torch.float32).to(device)
            
            # Render the image in chunks to avoid GPU memory issues
            chunk_size = 4096  # Adjust based on your GPU memory
            rgb_chunks = []
            
            for i in range(0, all_rays_origins.shape[0], chunk_size):
                chunk_rays_origins = all_rays_origins[i:i+chunk_size]
                chunk_rays_directions = all_rays_directions[i:i+chunk_size]
                
                rgb_chunk = render(model, chunk_rays_origins, chunk_rays_directions, args)
                rgb_chunks.append(rgb_chunk.cpu())
            
            # Combine chunks
            rendered_image = torch.cat(rgb_chunks, dim=0).reshape(height, width, 3).numpy()
            
            # Ensure RGB values are in [0, 1]
            rendered_image = np.clip(rendered_image, 0, 1)

            target_image = images[idx]

            # Compute PSNR
            psnr_value = PSNR(target_image, rendered_image)
            PSNR_.append(psnr_value)

            # # Compute SSIM
            ssim_value = SSIM(target_image, rendered_image)
            SSIM_.append(ssim_value)
           
            # Save the rendered image
            output_path = os.path.join(args.images_path, f"rendered_view_{idx:03d}.png")
            cv2.imwrite(output_path, (rendered_image * 255).astype(np.uint8)[:, :, ::-1])  # Convert RGB to BGR for cv2
            
            print(f"Rendered image saved to {output_path}")
            wandb.log({"Testing SSIM": ssim_value, "Testing PSNR": psnr_value, "Epoch": idx})


    print(f"Average PSNR: {np.mean(PSNR_):.2f}")
    print(f"Average SSIM: {np.mean(SSIM_):.2f}")
    
    print(f"Testing completed. Rendered images saved to {args.images_path}")



def main(args):
    # load data
    print("Loading data...")
    #images, poses, camera_info = loadDataset(args.data_path, args.mode)

    if args.mode == 'train':
        print("Start training")
        data_path = "Data_custom/astronaut/"
        images, poses, camera_info = loadDataset(data_path, args.mode)
        print('Camera info:',camera_info)
        train(images, poses, camera_info, args)
    elif args.mode == 'test':
        print("Start testing")
        args.load_checkpoint = True
        data_path = "Data_custom/astronaut/"
        images, poses, camera_info = loadDataset(data_path, args.mode)
        test(images, poses, camera_info, args)
        output_filename = "NeRF.gif"
        create_gif(args.images_path, output_filename, duration=50, loop=0)

def configParser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path',default="./Phase2/Data_custom/astronaut/",help="dataset path")
    parser.add_argument('--mode',default='test',help="train/test/val")
    parser.add_argument('--lrate',default=5e-4,help="training learning rate")
    parser.add_argument('--n_pos_freq',default=10,help="number of positional encoding frequencies for position")
    parser.add_argument('--n_dirc_freq',default=4,help="number of positional encoding frequencies for viewing direction")
    parser.add_argument('--n_rays_batch',default=32*32,help="number of rays per batch")
    parser.add_argument('--n_sample',default=400,help="number of sample per ray")
    parser.add_argument('--max_iters',default=300000,help="number of max iterations for training")
    parser.add_argument('--logs_path',default="./logs/",help="logs path")
    parser.add_argument('--checkpoint_path',default="./Phase2/example_checkpoint_custom/",help="checkpoints path")
    parser.add_argument('--load_checkpoint',default=True,help="whether to load checkpoint or not")
    parser.add_argument('--save_ckpt_iter',default=1000,help="num of iteration to save checkpoint")
    parser.add_argument('--images_path', default="./image_custom/",help="folder to store images")
    parser.add_argument('--positional_encoding', default=True,help = "whether to use positional encoding or not" )
    return parser

if __name__ == "__main__":
    parser = configParser()
    args = parser.parse_args()
    main(args)


# This file is for extra credit....do not change this