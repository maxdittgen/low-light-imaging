import os 
from saliency import * 
from create_blur import * 
import argparse 


def main(args):
    # Path to the images
    image_dir = args.image_dir
    output_dir = args.output_dir

    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Create blurred image
    blurred_image = create_blurred_image(image_dir)
    cv2.imwrite(os.path.join(output_dir, "blurred_image.jpg"), blurred_image)

    # Stack images without saliency
    stacked_image, salients = stack_without_salient(image_dir, pad=16, only_first=False)
    cv2.imwrite(os.path.join(output_dir, "stacked_image_without_salient.jpg"), stacked_image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process some images.")
    parser.add_argument("--image_dir", type=str, help="Path to the directory containing images")
    parser.add_argument("--output_dir", type=str, help="Path to the output directory")
    args = parser.parse_args()

    main(args)