import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from stacking import  stack_high_iso_images, align_images
from ultralytics import YOLO

def get_bounding_boxes(image):
    """
    returns bounding box of salient objects in an image
    """
    model = YOLO("yolov8n.pt")
    result = model(image)

    classes = np.array(result[0].boxes.cls)
    bounding_boxes = np.array(result[0].boxes.xyxy)

    mask = (classes <= 8) | ((14 <= classes) & (classes <= 22))
    return bounding_boxes[mask]


def stack_without_salient(image_directory, pad=16, only_first=False):

    # Get list of all JPEG images in the directory
    image_paths = glob.glob(os.path.join(image_directory, "*.JPG"))

    # Check if we found any images
    if not image_paths:
        print(f"No JPEG images found in {image_dir}")
    else:
        # Read all images
        print(f"Found {len(image_paths)} images. Loading...")
        images = [cv2.imread(path) for path in image_paths]
        aligned_imgs, coverage_masks = align_images(images)

    # stack images
    output_salients = [] # list of bounding-box salient objects
    masks = [] # list of bounding box salient masks
    for idx, image in enumerate(aligned_imgs):
        print(f'Segmenting image {idx + 1} of {len(image_paths)}')
        bbs = get_bounding_boxes(image)
        if only_first:
            bbs = [bbs[0]]
        current_image_masks = []
        for bb in bbs: # for bounding box in bounding boxes
            x1, y1, x2, y2 = map(int, bb)
            coverage_masks[idx][y1-pad:y2+pad, x1-pad:x2+pad] = 0

            # generate salient bounding box
            output_salients.append(image)

            mask = np.zeros_like(image)
            mask[y1-pad:y2+pad, x1-pad:x2+pad] = 1
            current_image_masks.append(mask)
        masks.append(current_image_masks)

    return stack_high_iso_images(aligned_imgs, coverage_masks, spatial_denoise=True), list(zip(output_salients, masks))

def get_salients(image_directory, pad=64):
    model = YOLO("yolo11n-seg.pt")
    # Check if we found any images
    image_paths = glob.glob(os.path.join(image_directory, "*.JPG"))

    if not image_paths:
        print(f"No JPEG images found in {image_directory}")
    else:
        # Read all images
        print(f"Found {len(image_paths)} images. Loading...")
        images = [cv2.imread(path) for path in image_paths][:30]

    salients = []
    for image in images:
        results = model(image)
        og_size = results[0][0].masks.orig_shape  # e.g., (4000,6000)
        mask = results[0][0].masks.data[0].cpu().numpy()  # typically something like (448,640)

        # Upscale the mask to match the original image size
        mask_resized = cv2.resize(
            mask,
            (og_size[1], og_size[0]),  # note: (width, height) order for OpenCV!
            interpolation=cv2.INTER_NEAREST  # keep it binary (0 or 1)
        )

        # Ensure mask is broadcastable over the image (HxWxC)
        if len(mask_resized.shape) == 2:
            mask_resized = mask_resized[..., None]  # shape (H, W, 1)

        output = np.zeros_like(image)
        output += (mask_resized * image).astype(image.dtype)
        salients.append(output)

    return salients

def mse(imageA, imageB, mask=None):
    # assumes float32 images, same size
    if mask is not None:
        diff = (imageA - imageB) * mask[..., None]
        return np.sum(diff ** 2) / np.sum(mask)
    else:
        diff = (imageA - imageB)
        return np.mean(diff ** 2)

def stack_salients(ref_idx, salients, mse_thresh=500):  # adjust threshold as needed
    aligned, coverage_masks = align_images(salients)

    ref_salient = aligned[ref_idx].astype(np.float32)
    ref_mask    = coverage_masks[ref_idx].astype(np.float32)

    to_stack = [aligned[ref_idx]]
    to_stack_masks = [coverage_masks[ref_idx]]

    # Go backwards
    for i in range(ref_idx - 1, -1, -1):
        sal = aligned[i].astype(np.float32)
        mask = coverage_masks[i].astype(np.float32)
        # Only compare valid (masked) areas
        overlap_mask = (ref_mask * mask)
        if np.sum(overlap_mask) < 1:
            continue  # no overlap, skip
        # Compute MSE in overlapping area
        error = mse(ref_salient, sal, mask=overlap_mask)
        print(f"Comparing idx {i} to ref_idx {ref_idx}, MSE: {error:.2f}")
        if error < mse_thresh:
            to_stack.append(aligned[i])
            to_stack_masks.append(coverage_masks[i])

    # Go forwards
    for i in range(ref_idx + 1, len(salients)):
        sal = aligned[i].astype(np.float32)
        mask = coverage_masks[i].astype(np.float32)
        overlap_mask = (ref_mask * mask)
        if np.sum(overlap_mask) < 1:
            continue
        error = mse(ref_salient, sal, mask=overlap_mask)
        print(f"Comparing idx {i} to ref_idx {ref_idx}, MSE: {error:.2f}")
        if error < mse_thresh:
            to_stack.append(aligned[i])
            to_stack_masks.append(coverage_masks[i])

    print(f"Stacking {len(to_stack)} images out of {len(salients)} total")
    stacked = stack_high_iso_images(to_stack, to_stack_masks)
    return stacked

def splat_bounding_box(background_image, foreground_image, mask):
    mask_soft = cv2.GaussianBlur(mask.astype(np.float32), (31, 31), sigmaX=5)
    #splat
    # # Apply bilateral filter to foreground
    # foreground_smoothed = cv2.bilateralFilter(foreground_image, d=9, sigmaColor=75, sigmaSpace=75)
    foreground_blurred = cv2.GaussianBlur(foreground_image, (3, 3), sigmaX=2)

    # Blend (same as before)
    return foreground_blurred * mask_soft + background_image * (1-mask_soft)


