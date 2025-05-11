import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from stacking import  stack_high_iso_images, align_images
from ultralytics import YOLO
_YOLO_MODEL = None

def get_bounding_boxes(image):
    """
    returns bounding box of salient objects in an image
    """
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        _YOLO_MODEL = YOLO("yolov8n.pt")
    
    result = _YOLO_MODEL(image)

    # Only extract what's needed
    classes = result[0].boxes.cls.cpu().numpy()
    bounding_boxes = result[0].boxes.xyxy.cpu().numpy()

    mask = (classes <= 8) | ((14 <= classes) & (classes <= 22))
    
    # Clear cache
    if hasattr(result, 'clear_cache'):
        result.clear_cache()
    
    return bounding_boxes[mask]


def stack_without_salient(image_directory, pad=16, only_first=False):

    # Get list of all JPEG images in the directory
    image_paths = sorted(glob.glob(os.path.join(image_directory, "*.JPG")))

    # Check if we found any images
    if not image_paths:
        print(f"No JPEG images found in {image_directory}")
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
            # output_salients.append(image)
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y1-pad:y2+pad, x1-pad:x2+pad] = 1
            current_image_masks.append(mask)
        if current_image_masks:
            output_salients.append(idx) # instead of storing image (this blows up), we store the index of the image in the original directory
            masks.append(current_image_masks)

    return stack_high_iso_images(aligned_imgs, coverage_masks, spatial_denoise=True), (output_salients, masks)

def get_salients(image_directory, pad=64):
    model = YOLO("yolo11n-seg.pt")
    # Check if we found any images
    image_paths = sorted(glob.glob(os.path.join(image_directory, "*.JPG")))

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
    # Only process the region that's affected
    if len(mask.shape) == 2:
        # Find ROI coordinates
        rows, cols = np.where(mask > 0)
        if len(rows) == 0 or len(cols) == 0:
            return background_image.copy()
            
        y_min, y_max = np.min(rows), np.max(rows)
        x_min, x_max = np.min(cols), np.max(cols)
        
        # Add padding for blur
        pad = 31  # Must be odd, matches the GaussianBlur kernel size
        y_min = max(0, y_min - pad)
        y_max = min(background_image.shape[0], y_max + pad)
        x_min = max(0, x_min - pad)
        x_max = min(background_image.shape[1], x_max + pad)
        
        # Extract only the region that needs processing
        roi_mask = mask[y_min:y_max, x_min:x_max]
        roi_background = background_image[y_min:y_max, x_min:x_max].copy()
        
        # Extract ROI from foreground or use full foreground if shapes match
        if foreground_image.shape == background_image.shape:
            roi_foreground = foreground_image[y_min:y_max, x_min:x_max]
        else:
            # Handle case where foreground might be already cropped or different size
            # We need to resize foreground to match background ROI
            roi_foreground = cv2.resize(foreground_image, 
                                      (roi_background.shape[1], roi_background.shape[0]),
                                      interpolation=cv2.INTER_LINEAR)
            
        # Apply blur to mask
        mask_soft = cv2.GaussianBlur(roi_mask.astype(np.float32), (31, 31), sigmaX=5)
        
        # Apply blur to foreground
        foreground_blurred = cv2.GaussianBlur(roi_foreground, (3, 3), sigmaX=2)
        
        # Ensure dimensions match by reshaping mask if needed
        if mask_soft.shape[:2] != foreground_blurred.shape[:2]:
            mask_soft = cv2.resize(mask_soft, 
                                 (foreground_blurred.shape[1], foreground_blurred.shape[0]),
                                 interpolation=cv2.INTER_LINEAR)
        
        # Blend only in the ROI
        roi_result = foreground_blurred * mask_soft[..., None] + roi_background * (1 - mask_soft[..., None])
        
        # Copy result back to original image
        result = background_image.copy()
        result[y_min:y_max, x_min:x_max] = roi_result
        return result
    else:
        # If mask has a channel dimension
        # Ensure mask is same shape as foreground
        if mask.shape[:2] != foreground_image.shape[:2]:
            mask = cv2.resize(mask, 
                            (foreground_image.shape[1], foreground_image.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
            
        mask_soft = cv2.GaussianBlur(mask.astype(np.float32), (31, 31), sigmaX=5)
        foreground_blurred = cv2.GaussianBlur(foreground_image, (3, 3), sigmaX=2)
        return foreground_blurred * mask_soft + background_image * (1 - mask_soft)


