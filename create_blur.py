import os 
import glob 
import cv2 
import numpy as np 
from stacking import align_images

def create_blurred_image(file_path: str): 
    """
    This function takes in a list of images and creates the averaged version of the image 
    """

    # Path to the images
    image_dir = file_path
    output_dir = "output"

    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Get list of all JPEG images in the directory
    image_paths = glob.glob(os.path.join(image_dir, "*.JPG"))
    print(image_paths)

    # Check if we found any images
    if not image_paths:
        print(f"No JPEG images found in {image_dir}")
    else:
        # Read all images
        print(f"Found {len(image_paths)} images. Loading...")
        images = [cv2.imread(path) for path in image_paths]
        aligned_imgs, coverage_masks = align_images(images)
        aligned_imgs = np.array(aligned_imgs)
        print(aligned_imgs.shape)

        averaged_image = np.mean(aligned_imgs[1:], axis=0).astype(np.uint8)

        return averaged_image
    

