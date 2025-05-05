import numpy as np
from scipy import fftpack
import cv2
from typing import List, Tuple, Optional
import time

#######
#simple approach
def stack_high_iso_images(images, spatial_denoise=False):
    """
    Simple temporal denoising by averaging aligned high ISO images.
    Perfect for tripod shots where all images have identical content
    except for random sensor noise.
    
    Args:
        images: List of input images (already aligned)
        spatial_denoise: if True, apply a bilateral filter to smooth residual noise spatially
    
    Returns:
        denoised_image: The result of averaging (and optional spatial denoising)
    """
    if not images:
        raise ValueError("Empty image list provided")
    
    # Convert images to float32 for processing
    float_images = [img.astype(np.float32) for img in images]
    
    # Simple temporal averaging
    result = np.mean(float_images, axis=0)

    # Apply spatial denoising if requested
    if spatial_denoise:
        # bilateral filter parameters:
        #   d          = diameter of each pixel neighborhood (odd int)
        #   sigmaColor = filter sigma in color/intensity space
        #   sigmaSpace = filter sigma in coordinate space
        #
        # Works on float32 (CV_32F) directly.
        result = cv2.bilateralFilter(
            result,
            d=5,
            sigmaColor=50,
            sigmaSpace=50
        )
    
    # Convert back to original dtype
    if images[0].dtype == np.uint8:
        result = np.clip(result, 0, 255)
        return result.astype(np.uint8)
    else:
        info = np.iinfo(images[0].dtype)
        result = np.clip(result, info.min, info.max)
        return result.astype(images[0].dtype)


#######
#complex approach

# def stack_images(images: List[np.ndarray], 
#                 spatial_denoise: bool = False,
#                 temporal_strength: float = 8.0,
#                 spatial_strength: float = 1.0,
#                 tile_size: int = 64) -> np.ndarray:  # Increased tile size for large images
#     """
#     Reduce noise by stacking multiple aligned images using frequency domain processing.
#     Implementation inspired by HDR+ paper.
    
#     Args:
#         images: List of input images (already aligned)
#         spatial_denoise: Apply spatial denoising after stacking
#         temporal_strength: Controls noise reduction strength during stacking
#         spatial_strength: Controls strength of spatial denoising
#         tile_size: Size of tiles for frequency domain processing
        
#     Returns:
#         denoised_image: The result of stacking
#     """
#     start_time = time.time()
    
#     if not images:
#         raise ValueError("Empty image list provided")
    
#     # Convert images to float32 for processing
#     float_images = [img.astype(np.float32) for img in images]
    
#     print(f"Starting stacking of {len(images)} images with dimensions {images[0].shape}")
    
#     # Process stacking
#     result = frequency_domain_stack(float_images, temporal_strength, tile_size)
    
#     # Apply spatial denoising if requested
#     if spatial_denoise:
#         print("Applying spatial denoising...")
#         result = spatial_frequency_denoise(result, spatial_strength, tile_size)
    
#     # Convert back to original dtype
#     if images[0].dtype == np.uint8:
#         result = np.clip(result, 0, 255)
#         result = result.astype(np.uint8)
#     else:
#         # For other dtypes (like uint16)
#         info = np.iinfo(images[0].dtype)
#         result = np.clip(result, info.min, info.max)
#         result = result.astype(images[0].dtype)
    
#     elapsed_time = time.time() - start_time
#     print(f"Stacking completed in {elapsed_time:.2f} seconds")
    
#     return result

# def frequency_domain_stack(images: List[np.ndarray], 
#                           temporal_strength: float = 8.0,
#                           tile_size: int = 64) -> np.ndarray:
#     """
#     Stack images using frequency domain processing for each tile.
    
#     Args:
#         images: List of input images
#         temporal_strength: Controls noise reduction strength
#         tile_size: Size of tiles for processing
        
#     Returns:
#         merged: The stacked image
#     """
#     # Ensure all images have same dimensions
#     heights = [img.shape[0] for img in images]
#     widths = [img.shape[1] for img in images]
#     if len(set(heights)) > 1 or len(set(widths)) > 1:
#         raise ValueError("All images must have the same dimensions")
    
#     # Get dimensions and channel info
#     height, width = images[0].shape[:2]
#     channels = 1 if len(images[0].shape) == 2 else images[0].shape[2]
    
#     # Create output image
#     result = np.zeros_like(images[0], dtype=np.float32)
#     normalization = np.zeros_like(images[0], dtype=np.float32)
    
#     # Choose first image as reference (no motion compensation in this version)
#     reference_idx = 0
    
#     # Calculate total number of tiles for progress reporting
#     h_steps = (height + (tile_size // 2) - 1) // (tile_size // 2)
#     w_steps = (width + (tile_size // 2) - 1) // (tile_size // 2)
#     total_tiles = h_steps * w_steps * channels
#     print(f"Processing {total_tiles} tiles in total")
    
#     # Process each channel separately
#     tile_counter = 0
    
#     for c in range(channels):
#         print(f"Processing channel {c+1}/{channels}")
        
#         # Extract channel from all images
#         if channels == 1:
#             channel_images = images
#         else:
#             channel_images = [img[:, :, c] for img in images]
        
#         # Process overlapping tiles
#         for y in range(0, height, tile_size // 2):
#             for x in range(0, width, tile_size // 2):
#                 # Update progress counter
#                 tile_counter += 1
#                 if tile_counter % 100 == 0:
#                     progress = (tile_counter / total_tiles) * 100
#                     print(f"Progress: {progress:.1f}% ({tile_counter}/{total_tiles} tiles)")
                
#                 # Define tile bounds
#                 y_end = min(y + tile_size, height)
#                 x_end = min(x + tile_size, width)
#                 y_start = max(0, y_end - tile_size)
#                 x_start = max(0, x_end - tile_size)
                
#                 # Create window function
#                 window = create_window(y_end - y_start, x_end - x_start)
                
#                 # Extract tiles from all images
#                 tiles = [img[y_start:y_end, x_start:x_end] for img in channel_images]
                
#                 # Process this tile
#                 merged_tile = merge_tile_frequency(tiles, reference_idx, window, temporal_strength)
                
#                 # Apply window and add to result
#                 if channels == 1:
#                     result[y_start:y_end, x_start:x_end] += merged_tile * window
#                     normalization[y_start:y_end, x_start:x_end] += window**2
#                 else:
#                     result[y_start:y_end, x_start:x_end, c] += merged_tile * window
#                     normalization[y_start:y_end, x_start:x_end, c] += window**2
    
#     # Normalize by window weights
#     print("Normalizing result...")
#     normalization[normalization < 1e-6] = 1.0
#     result /= normalization
    
#     return result

# def merge_tile_frequency(tiles: List[np.ndarray], 
#                         reference_idx: int,
#                         window: np.ndarray,
#                         temporal_strength: float) -> np.ndarray:
#     """
#     Merge a set of tiles using frequency domain processing.
    
#     Args:
#         tiles: List of tiles from different images
#         reference_idx: Index of reference tile
#         window: Window function to reduce edge artifacts
#         temporal_strength: Controls noise reduction strength
        
#     Returns:
#         merged_tile: Result of merging
#     """
#     n_tiles = len(tiles)
#     ref_tile = tiles[reference_idx]
    
#     # Apply window to reduce edge artifacts
#     windowed_tiles = [tile * window for tile in tiles]
    
#     # Convert to frequency domain
#     fft_tiles = [fftpack.fft2(tile) for tile in windowed_tiles]
#     ref_fft = fft_tiles[reference_idx]
    
#     # Estimate noise level for this tile
#     # For high ISO images, we can use a more aggressive estimate
#     # This works well for tripod shots where differences are just noise
#     tile_mean = np.mean(ref_tile)
#     noise_variance = max(0.01, np.var(ref_tile) / (tile_mean + 1e-6))
    
#     # Create output in frequency domain
#     result_fft = np.zeros_like(ref_fft, dtype=np.complex128)
#     total_weight = np.zeros_like(ref_fft, dtype=np.float32)
    
#     # Process each tile
#     for i in range(n_tiles):
#         # Compute difference in frequency domain
#         diff_fft = ref_fft - fft_tiles[i]
        
#         # Compute weights based on similarity
#         # For tripod shots with high ISO, we can be more aggressive
#         weight = 1.0 - np.minimum(1.0, np.abs(diff_fft)**2 / 
#                                  (temporal_strength * noise_variance + 1e-6))
        
#         # Accumulate weighted contribution
#         result_fft += weight * fft_tiles[i]
#         total_weight += weight
    
#     # Ensure minimum weight of 1.0 (at least reference frame)
#     total_weight = np.maximum(total_weight, 1.0)
    
#     # Normalize
#     result_fft /= total_weight
    
#     # Convert back to spatial domain
#     merged_tile = np.real(fftpack.ifft2(result_fft))
    
#     return merged_tile

# def spatial_frequency_denoise(image: np.ndarray, 
#                              spatial_strength: float = 1.0,
#                              tile_size: int = 64) -> np.ndarray:
#     """
#     Apply spatial denoising using frequency domain processing.
    
#     Args:
#         image: Input image
#         spatial_strength: Controls denoising strength
#         tile_size: Size of tiles for processing
        
#     Returns:
#         denoised: Denoised image
#     """
#     height, width = image.shape[:2]
#     channels = 1 if len(image.shape) == 2 else image.shape[2]
    
#     # Create output image
#     result = np.zeros_like(image, dtype=np.float32)
#     normalization = np.zeros_like(image, dtype=np.float32)
    
#     # Calculate total tiles for progress reporting
#     h_steps = (height + (tile_size // 2) - 1) // (tile_size // 2)
#     w_steps = (width + (tile_size // 2) - 1) // (tile_size // 2)
#     total_tiles = h_steps * w_steps * channels
    
#     # Process each channel separately
#     tile_counter = 0
    
#     for c in range(channels):
#         print(f"Spatial denoising: channel {c+1}/{channels}")
        
#         # Extract channel
#         if channels == 1:
#             channel = image
#         else:
#             channel = image[:, :, c]
        
#         # Process overlapping tiles
#         for y in range(0, height, tile_size // 2):
#             for x in range(0, width, tile_size // 2):
#                 # Update progress
#                 tile_counter += 1
#                 if tile_counter % 100 == 0:
#                     progress = (tile_counter / total_tiles) * 100
#                     print(f"Spatial denoising progress: {progress:.1f}% ({tile_counter}/{total_tiles} tiles)")
                
#                 # Define tile bounds
#                 y_end = min(y + tile_size, height)
#                 x_end = min(x + tile_size, width)
#                 y_start = max(0, y_end - tile_size)
#                 x_start = max(0, x_end - tile_size)
                
#                 # Extract tile
#                 tile = channel[y_start:y_end, x_start:x_end].copy()
                
#                 # Create window function
#                 window = create_window(y_end - y_start, x_end - x_start)
                
#                 # Apply window
#                 windowed_tile = tile * window
                
#                 # Transform to frequency domain
#                 fft_tile = fftpack.fft2(windowed_tile)
                
#                 # Estimate noise for this tile - more conservative for spatial denoising
#                 # We don't want to blur detail
#                 tile_mean = np.mean(tile)
#                 noise_variance = max(0.005, np.var(tile) / (tile_mean + 1e-6))
                
#                 # Apply shrinkage - similar to Wiener filter
#                 magnitude = np.abs(fft_tile)
#                 phase = np.angle(fft_tile)
                
#                 # Compute shrinkage factor
#                 shrinkage = np.maximum(0, 1 - (noise_variance * spatial_strength) / 
#                                       (magnitude**2 + 1e-6))
                
#                 # Apply shrinkage
#                 filtered_fft = magnitude * shrinkage * np.exp(1j * phase)
                
#                 # Transform back to spatial domain
#                 filtered_tile = np.real(fftpack.ifft2(filtered_fft))
                
#                 # Apply window and add to result
#                 if channels == 1:
#                     result[y_start:y_end, x_start:x_end] += filtered_tile * window
#                     normalization[y_start:y_end, x_start:x_end] += window**2
#                 else:
#                     result[y_start:y_end, x_start:x_end, c] += filtered_tile * window
#                     normalization[y_start:y_end, x_start:x_end, c] += window**2
    
#     # Normalize by window weights
#     print("Normalizing spatial denoising result...")
#     normalization[normalization < 1e-6] = 1.0
#     result /= normalization
    
#     return result

# def create_window(height: int, width: int) -> np.ndarray:
#     """
#     Create a raised cosine window function to reduce edge artifacts in FFT.
    
#     Args:
#         height: Height of the window
#         width: Width of the window
        
#     Returns:
#         window: 2D window function
#     """
#     # Avoid division by zero for small windows
#     if height <= 1:
#         window_y = np.ones(height)
#     else:
#         window_y = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(height) / (height - 1))
    
#     if width <= 1:
#         window_x = np.ones(width)
#     else:
#         window_x = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(width) / (width - 1))
    
#     # Create 2D window
#     window = np.outer(window_y, window_x)
#     return window