from PIL import Image
import glob


def create_gif(image_folder, output_filename, duration=100, loop=0):

    images = sorted(glob.glob(f"{image_folder}/*.png"))
    if not images:
        print(f"No images found in {image_folder}")
        return
    
    # Open all images
    frames = [Image.open(image) for image in images]
    
    # Save as GIF
    frames[0].save(
        output_filename,
        format="GIF",
        append_images=frames[1:],
        save_all=True,
        duration=duration,
        loop=loop,
        optimize=False
    )
    
    print(f"GIF successfully generated: {output_filename}")


