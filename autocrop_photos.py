#!/usr/bin/env python3
"""
Auto-crop scanned photos by detecting the actual photo boundaries and removing white borders.
This script processes multiple images in batch, automatically detecting and cropping the photo content.
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path
import argparse
from typing import Tuple, Optional

def find_photo_boundaries(image: np.ndarray, threshold_value: int = 240,
                         dust_size: int = 100, use_edge_detection: bool = True) -> Optional[Tuple[int, int, int, int]]:
    """
    Find the boundaries of the actual photo within a scanned image.

    Args:
        image: Input image as numpy array
        threshold_value: Threshold for detecting non-white pixels (0-255)
        dust_size: Maximum size of dust particles to remove (in pixels)
        use_edge_detection: Whether to use edge detection for better boundary finding

    Returns:
        Tuple of (x, y, width, height) for the photo region, or None if not found
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Apply Gaussian blur to reduce noise and dust impact
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if use_edge_detection:
        # Use Canny edge detection to find photo boundaries
        edges = cv2.Canny(blurred, 30, 100)

        # Dilate edges to connect nearby components
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=2)

        # Find contours from edges
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    else:
        # Fallback to threshold method
        _, binary = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY_INV)

        # Remove small dust particles
        kernel_small = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)

        # Close gaps in the photo region
        kernel_large = np.ones((15, 15), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Filter out dust and noise by area
    min_area = 0.05 * image.shape[0] * image.shape[1]  # At least 5% of image area
    valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    if not valid_contours:
        # If no large contours, try combining nearby smaller ones
        all_points = np.vstack(contours)
        x, y, w, h = cv2.boundingRect(all_points)

        # Still check if it's reasonably sized
        if w * h < min_area:
            return None
        return (x, y, w, h)

    # Find the largest contour (assumed to be the photo)
    largest_contour = max(valid_contours, key=cv2.contourArea)

    # Get bounding rectangle
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Refine boundaries by checking for actual content
    # This helps eliminate white space that might be included due to dust
    x, y, w, h = refine_boundaries(gray, x, y, w, h, threshold_value)

    return (x, y, w, h)

def trim_edges(gray: np.ndarray, x: int, y: int, w: int, h: int,
               threshold: int, trim_right: int = 5, trim_bottom: int = 5) -> Tuple[int, int, int, int]:
    """
    Trim small borders from right and bottom edges that often appear in scans.

    Args:
        gray: Grayscale image
        x, y, w, h: Current bounding box
        threshold: Threshold for content detection
        trim_right: Pixels to check/trim from right edge
        trim_bottom: Pixels to check/trim from bottom edge

    Returns:
        Trimmed bounding box
    """
    height, width = gray.shape

    # Trim right edge - scan from right to left to find actual content edge
    new_w = w
    for i in range(min(trim_right * 2, w // 4)):  # Check up to 2x trim amount or 1/4 width
        column = gray[y:y+h-trim_bottom, x+w-i-1]
        # Check if this column has significant non-white content
        dark_pixels = np.sum(column < threshold - 20)
        if dark_pixels > len(column) * 0.1:  # If >10% of column is non-white
            new_w = w - i + 1  # Keep 1 pixel buffer
            break

    # Trim bottom edge - scan from bottom to top to find actual content edge
    new_h = h
    for i in range(min(trim_bottom * 2, h // 4)):  # Check up to 2x trim amount or 1/4 height
        row = gray[y+h-i-1, x:x+new_w-trim_right]
        # Check if this row has significant non-white content
        dark_pixels = np.sum(row < threshold - 20)
        if dark_pixels > len(row) * 0.1:  # If >10% of row is non-white
            new_h = h - i + 1  # Keep 1 pixel buffer
            break

    return (x, y, new_w, new_h)

def refine_boundaries(gray: np.ndarray, x: int, y: int, w: int, h: int,
                     threshold: int, scan_depth: int = 50) -> Tuple[int, int, int, int]:
    """
    Refine boundaries by scanning inward from edges to find actual content.

    Args:
        gray: Grayscale image
        x, y, w, h: Initial bounding box
        threshold: Threshold for content detection
        scan_depth: How many pixels to scan inward

    Returns:
        Refined bounding box
    """
    height, width = gray.shape

    # Scan from each edge inward to find actual content
    # Left edge
    new_x = x
    for i in range(min(scan_depth, w)):
        column = gray[y:y+h, x+i]
        if np.min(column) < threshold - 10:  # Found non-white content
            new_x = x + i
            break

    # Right edge - now more aggressive
    new_w = w
    for i in range(min(scan_depth, w)):
        column = gray[y:y+h, x+w-i-1]
        # Look for substantial content, not just slight shadows
        dark_pixels = np.sum(column < threshold - 15)
        if dark_pixels > len(column) * 0.05:  # If >5% of column is non-white
            new_w = w - i + (new_x - x)
            break

    # Top edge
    new_y = y
    for i in range(min(scan_depth, h)):
        row = gray[y+i, new_x:new_x+new_w]
        if np.min(row) < threshold - 10:
            new_y = y + i
            break

    # Bottom edge - now more aggressive
    new_h = h
    for i in range(min(scan_depth, h)):
        row = gray[y+h-i-1, new_x:new_x+new_w]
        # Look for substantial content, not just slight shadows
        dark_pixels = np.sum(row < threshold - 15)
        if dark_pixels > len(row) * 0.05:  # If >5% of row is non-white
            new_h = h - i + (new_y - y)
            break

    # Apply automatic trim for common border issues
    new_x, new_y, new_w, new_h = trim_edges(gray, new_x, new_y, new_w, new_h, threshold)

    return (new_x, new_y, new_w, new_h)

def add_padding(x: int, y: int, w: int, h: int,
                image_shape: Tuple[int, int], padding: int = 10) -> Tuple[int, int, int, int]:
    """
    Add padding around the detected photo boundaries.

    Args:
        x, y, w, h: Original bounding box
        image_shape: Shape of the original image (height, width)
        padding: Number of pixels to add as padding

    Returns:
        Adjusted bounding box with padding
    """
    height, width = image_shape[:2]

    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(width - x, w + 2 * padding)
    h = min(height - y, h + 2 * padding)

    return (x, y, w, h)

def auto_crop_photo(image_path: str, output_path: str,
                   threshold: int = 240, padding: int = 10,
                   preview: bool = False, use_edge: bool = True,
                   aggressive: bool = False, auto_trim: int = 5) -> bool:
    """
    Auto-crop a single photo.

    Args:
        image_path: Path to input image
        output_path: Path for output image
        threshold: Threshold value for detecting non-white pixels
        padding: Pixels to add around detected photo
        preview: If True, show preview window
        use_edge: If True, use edge detection method
        aggressive: If True, use more aggressive cropping
        auto_trim: Pixels to auto-trim from right/bottom edges (0 to disable)

    Returns:
        True if successful, False otherwise
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image {image_path}")
        return False

    # Try edge detection first
    bounds = find_photo_boundaries(image, threshold, use_edge_detection=use_edge)

    # If edge detection fails, try threshold method
    if bounds is None and use_edge:
        print(f"  Edge detection failed, trying threshold method...")
        bounds = find_photo_boundaries(image, threshold, use_edge_detection=False)

    if bounds is None:
        print(f"Warning: Could not detect photo boundaries in {image_path}")
        return False

    x, y, w, h = bounds

    # Apply auto-trim to remove consistent borders
    if auto_trim > 0:
        # Convert to grayscale for trimming analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x, y, w, h = trim_edges(gray, x, y, w, h, threshold, auto_trim, auto_trim)

    # If aggressive mode, scan for even tighter crop
    if aggressive:
        # Create a slightly inset region and re-scan
        margin = 20
        if x + margin < image.shape[1] and y + margin < image.shape[0]:
            sub_region = image[y+margin:y+h-margin, x+margin:x+w-margin]
            if sub_region.size > 0:
                sub_bounds = find_photo_boundaries(sub_region, threshold, use_edge_detection=False)
                if sub_bounds is not None:
                    sx, sy, sw, sh = sub_bounds
                    x = x + margin + sx
                    y = y + margin + sy
                    w = sw
                    h = sh

    # Add padding (but reduce it for edges that were auto-trimmed)
    edge_padding_right = max(1, padding - auto_trim) if auto_trim > 0 else padding
    edge_padding_bottom = max(1, padding - auto_trim) if auto_trim > 0 else padding

    # Custom padding function for asymmetric padding
    height, width = image.shape[:2]
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(width - x, w + padding + edge_padding_right)
    h = min(height - y, h + padding + edge_padding_bottom)

    # Crop the image
    cropped = image[y:y+h, x:x+w]

    # Show preview if requested
    if preview:
        # Draw rectangle on original for preview
        preview_img = image.copy()
        cv2.rectangle(preview_img, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Resize for preview (max 800px on longest side)
        max_dim = max(preview_img.shape[:2])
        if max_dim > 800:
            scale = 800 / max_dim
            new_width = int(preview_img.shape[1] * scale)
            new_height = int(preview_img.shape[0] * scale)
            preview_img = cv2.resize(preview_img, (new_width, new_height))

        # Also show cropped result
        cropped_preview = cropped.copy()
        max_dim = max(cropped_preview.shape[:2])
        if max_dim > 800:
            scale = 800 / max_dim
            new_width = int(cropped_preview.shape[1] * scale)
            new_height = int(cropped_preview.shape[0] * scale)
            cropped_preview = cv2.resize(cropped_preview, (new_width, new_height))

        # Stack images horizontally
        h1, w1 = preview_img.shape[:2]
        h2, w2 = cropped_preview.shape[:2]
        max_h = max(h1, h2)

        # Create canvas
        canvas = np.ones((max_h, w1 + w2 + 10, 3), dtype=np.uint8) * 255
        canvas[:h1, :w1] = preview_img
        canvas[:h2, w1+10:] = cropped_preview

        cv2.imshow(f"Detection | Result: {os.path.basename(image_path)}", canvas)
        key = cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Press 'q' to quit, 's' to skip this image, any other key to save
        if key == ord('q'):
            return False
        elif key == ord('s'):
            print(f"Skipped: {image_path}")
            return True

    # Save cropped image
    cv2.imwrite(output_path, cropped)
    return True

def process_batch(input_dir: str, output_dir: str,
                 threshold: int = 240, padding: int = 10,
                 preview: bool = False, file_pattern: str = "*",
                 use_edge: bool = True, aggressive: bool = False,
                 auto_trim: int = 5) -> None:
    """
    Process multiple images in batch.

    Args:
        input_dir: Directory containing input images
        output_dir: Directory for output images
        threshold: Threshold value for detecting non-white pixels
        padding: Pixels to add around detected photo
        preview: If True, show preview for each image
        file_pattern: File pattern to match (e.g., "*.jpg")
        use_edge: If True, use edge detection method
        aggressive: If True, use more aggressive cropping
        auto_trim: Pixels to auto-trim from right/bottom edges
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)

    # Get list of image files
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    image_files = []

    for ext in extensions:
        image_files.extend(input_path.glob(f"{file_pattern}{ext}"))
        image_files.extend(input_path.glob(f"{file_pattern}{ext.upper()}"))

    if not image_files:
        print(f"No image files found in {input_dir}")
        return

    print(f"Found {len(image_files)} images to process")
    if aggressive:
        print("Using aggressive cropping mode (tighter boundaries)")
    if use_edge:
        print("Using edge detection for better dust handling")
    if auto_trim > 0:
        print(f"Auto-trimming {auto_trim}px from right/bottom edges")

    # Process each image
    success_count = 0
    for i, image_file in enumerate(image_files, 1):
        print(f"Processing {i}/{len(image_files)}: {image_file.name}")

        output_file = output_path / image_file.name

        if auto_crop_photo(str(image_file), str(output_file),
                          threshold, padding, preview, use_edge, aggressive, auto_trim):
            success_count += 1
            print(f"  ✓ Saved to: {output_file}")
        else:
            print(f"  ✗ Failed to process")

    print(f"\nProcessing complete: {success_count}/{len(image_files)} images cropped successfully")

def main():
    parser = argparse.ArgumentParser(
        description="Auto-crop scanned photos by removing white borders",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all images in a directory (auto-trims 5px from right/bottom by default)
  python autocrop_photos.py input_folder output_folder

  # Process with custom threshold (lower = more aggressive)
  python autocrop_photos.py input_folder output_folder --threshold 230

  # Aggressive mode for photos with dust/noise
  python autocrop_photos.py input_folder output_folder --aggressive

  # Custom auto-trim amount (default 5px)
  python autocrop_photos.py input_folder output_folder --auto-trim 8

  # Disable auto-trim
  python autocrop_photos.py input_folder output_folder --auto-trim 0

  # Add more padding around photos
  python autocrop_photos.py input_folder output_folder --padding 20

  # Preview each image before saving (press any key to save, 's' to skip, 'q' to quit)
  python autocrop_photos.py input_folder output_folder --preview

  # Process single image
  python autocrop_photos.py --single input.jpg output.jpg
        """
    )

    parser.add_argument("input", help="Input directory (or file if using --single)")
    parser.add_argument("output", help="Output directory (or file if using --single)")
    parser.add_argument("--threshold", type=int, default=240,
                       help="Threshold for detecting non-white pixels (0-255, default: 240)")
    parser.add_argument("--padding", type=int, default=10,
                       help="Pixels to add as padding around photo (default: 10)")
    parser.add_argument("--preview", action="store_true",
                       help="Show preview of each cropped image before saving")
    parser.add_argument("--single", action="store_true",
                       help="Process a single image instead of batch")
    parser.add_argument("--pattern", default="*",
                       help="File pattern to match (default: *)")
    parser.add_argument("--aggressive", action="store_true",
                       help="Use aggressive cropping to remove more white space (good for dusty scans)")
    parser.add_argument("--no-edge", action="store_true",
                       help="Disable edge detection (use threshold only)")
    parser.add_argument("--auto-trim", type=int, default=5,
                       help="Pixels to auto-trim from right/bottom edges (default: 5, use 0 to disable)")

    args = parser.parse_args()

    # Determine whether to use edge detection
    use_edge = not args.no_edge

    if args.single:
        # Process single image
        if not os.path.isfile(args.input):
            print(f"Error: Input file '{args.input}' not found")
            sys.exit(1)

        success = auto_crop_photo(args.input, args.output,
                                 args.threshold, args.padding, args.preview,
                                 use_edge, args.aggressive, args.auto_trim)
        if success:
            print(f"Successfully cropped: {args.output}")
        else:
            print("Failed to crop image")
            sys.exit(1)
    else:
        # Process batch
        if not os.path.isdir(args.input):
            print(f"Error: Input directory '{args.input}' not found")
            sys.exit(1)

        process_batch(args.input, args.output,
                     args.threshold, args.padding,
                     args.preview, args.pattern,
                     use_edge, args.aggressive, args.auto_trim)

if __name__ == "__main__":
    main()