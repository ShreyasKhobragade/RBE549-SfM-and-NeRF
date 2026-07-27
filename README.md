# Buildings Built in Minutes: Structure from Motion (SfM) and Neural Radiance Fields (NeRF)

This project implements a complete 3D scene reconstruction pipeline using both classical computer vision and deep learning-based neural representations:
1. **Phase 1: Structure from Motion (SfM):** A classical pipeline to reconstruct 3D sparse point clouds and estimate camera poses from a sequence of 2D images.
2. **Phase 2: Neural Radiance Fields (NeRF):** A PyTorch-based implicit neural scene representation that synthesizes novel views of a 3D scene using positional encoding and volumetric rendering.

For detailed methodologies, mathematical formulations, and results, please refer to the accompanying [Report.pdf](./Report.pdf).

---

## Phase 1: Structure from Motion (SfM)

Phase 1 implements a pipeline to estimate 3D structure and camera trajectories from 2D image sequences.

### Features
- **Feature Matching and Outlier Rejection:** Match features across images using SIFT and apply RANSAC to filter outliers.
- **Fundamental & Essential Matrix Estimation:** Compute the fundamental matrix and project it using camera intrinsics to get the essential matrix.
- **Camera Pose Estimation:** Disambiguate camera poses by ensuring the cheirality condition (points must lie in front of both cameras).
- **Triangulation:** Reconstruct 3D points from 2D correspondences using linear and non-linear triangulation.
- **Perspective-n-Point (PnP):** Register new camera poses with respect to the existing 3D structure using PnPRANSAC and optimize with Non-linear PnP.
- **Bundle Adjustment:** Perform global non-linear optimization on camera poses and 3D points to minimize reprojection error.

### Dataset & Setup
To run Phase 1, you must download the dataset and place it in the `Phase1/` folder.
- **Download Dataset:** [P2Data Dataset](https://wpi0-my.sharepoint.com/:u:/g/personal/skhobragade_wpi_edu/EX9tFPik_3hBvY9CLE_BFeYBHnjwaW3IH8dq1hdyYGMlUw?e=O3XfwY)
- **Folder Structure:**
  ```
  Phase1/
  └── P2Data/
      ├── image1.png
      ├── image2.png
      ...
  ```

### Running the Code
1. Navigate to the Phase 1 directory:
   ```bash
   cd Phase1
   ```
2. Run the main wrapper script:
   ```bash
   python Wrapper.py
   ```
*Intermediate outputs and final sparse reconstructions will be saved under `Phase1/Data/IntermediateOutputImages`.*

---

## Phase 2: Neural Radiance Fields (NeRF)

Phase 2 implements a neural view synthesis framework that represents a 3D scene continuously using a neural network.

### Rendered Outputs (Synthetic & Custom Novel View Synthesis)

Here are the comparison results of novel view synthesis with and without positional encoding:

| **Lego (With Positional Encoding)** | **Lego (No Positional Encoding)** |
|:---:|:---:|
| ![Lego NeRF](./Phase2/NeRF_lego.gif) | ![Lego NeRF No Pos](./Phase2/NeRF_lego_no_pos.gif) |

| **Ship (With Positional Encoding)** | **Ship (No Positional Encoding)** |
|:---:|:---:|
| ![Ship NeRF](./Phase2/NeRF_ship.gif) | ![Ship NeRF No Pos](./Phase2/NeRF_ship_nopos.gif) |

| **Custom Scene (With Positional Encoding)** |
|:---:|
| ![Custom NeRF](./Phase2/NeRF_custom.gif) |

### Features
- **Two Network Architectures:**
  - `NeRFmodel`: Uses positional encoding for spatial coordinates (high-frequency detail) and viewing directions.
  - `NeRFmodel2`: Processes raw coordinates directly without positional encoding (for comparison).
- **Volumetric Rendering:** Implements stratified sampling along camera rays, alpha compositing, and loss minimization between predicted and ground-truth pixel colors.
- **GIF Generation:** Utilities to compile sequential test outputs into smooth, animated 3D perspective transition GIFs.

### Command-Line Arguments
The behavior of the `Wrapper.py` in Phase 2 can be configured using command-line arguments:

| **Argument** | **Default Value** | **Description** |
|---|---|---|
| `--data_path` | `"Data/nerf_synthetic/lego/"` | Path to the dataset directory containing transformations and images. |
| `--mode` | `"test"` | Mode of operation: `train`, `test`, or `val`. |
| `--lrate` | `5e-4` | Learning rate for network optimization. |
| `--n_pos_freq` | `10` | Number of positional encoding frequencies for 3D coordinates. |
| `--n_dirc_freq` | `4` | Number of positional encoding frequencies for viewing directions. |
| `--n_rays_batch` | `1024` | Number of rays sampled per training step batch. |
| `--n_sample` | `400` | Number of sample points evaluated along each ray. |
| `--max_iters` | `300000` | Maximum training iterations. |
| `--logs_path` | `"./logs/"` | Directory where Tensorboard logs are saved. |
| `--checkpoint_path` | `"./Checkpoints/example_checkpoint_lego/"` | Directory for saving/loading model checkpoints. |
| `--load_checkpoint` | `True` | Whether to load a checkpoint to resume training or run testing. |
| `--save_ckpt_iter` | `1000` | Frequency (in iterations) to save checkpoints. |
| `--images_path` | `"./image_lego/"` | Output folder for rendered test images. |
| `--positional_encoding`| `True` | Set to `False` to use the raw coordinate model (`NeRFmodel2`). |

### Dataset & Checkpoints Setup
1. **Download Datasets & Checkpoints:** [Phase 2 Data & Checkpoints Link](https://wpi0-my.sharepoint.com/:f:/g/personal/nbahadarpurkar_wpi_edu/EpBgMByqbP9Lhz1mnuCEOl4BZQg4SNbtew048yOVGDPoBg?e=KHqF9L)
2. Arrange the folders inside the `Phase2/` directory as follows:
   ```
   Phase2/
   ├── Data/
   │   └── nerf_synthetic/
   │       ├── lego/
   │       └── ship/
   └── Checkpoints/
       ├── checkpoint_ship/
       └── checkpoint_lego/
   ```

### Running the Code
1. Navigate to the Phase 2 directory:
   ```bash
   cd Phase2
   ```

2. **Train the Model:**
   ```bash
   python Wrapper.py --data_path Data/nerf_synthetic/ship/ --mode train --positional_encoding True --checkpoint_path ./Checkpoints/checkpoint_ship/
   ```

3. **Test/Synthesize Views:**
   ```bash
   python Wrapper.py --data_path Data/nerf_synthetic/ship/ --mode test --positional_encoding True --checkpoint_path ./Checkpoints/checkpoint_ship/ --images_path ./image_testing
   ```

### Extra Credit: Custom Dataset
To run the pipeline on custom datasets, download the `Data_custom` folder from the SharePoint link, add it under `Phase2/`, and run:
- **Train Custom Dataset:**
  ```bash
  python extra_credit.py --mode train
  ```
- **Test Custom Dataset:**
  ```bash
  python extra_credit.py --mode test
  ```


