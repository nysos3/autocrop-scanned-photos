# Auto-Crop Scanned Photos

This Python script automatically detects and crops photos from scanned images, removing white borders and scanner bed backgrounds. Perfect for batch processing hundreds of scanned photos!

## Features

- **Automatic photo detection** using computer vision
- **Batch processing** of entire directories
- **Customizable threshold** for different scanner backgrounds
- **Optional padding** around cropped photos
- **Preview mode** to review crops before saving
- **Support for multiple image formats** (JPG, PNG, BMP, TIFF)

## Installation

1. Install Python 3.7 or higher
2. Install required packages:

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install opencv-python numpy
```

## Quick Start

### Basic Usage - Process All Photos in a Folder

```bash
python autocrop_photos.py input_folder/ output_folder/
```

This will:
- Find all images in `input_folder/`
- Auto-detect and crop each photo
- Save cropped versions to `output_folder/`

### Process a Single Image

```bash
python autocrop_photos.py --single scan001.jpg cropped_001.jpg
```

## Advanced Options

### Adjust Detection Sensitivity

If photos aren't being detected properly, adjust the threshold:

```bash
# Lower threshold for darker/grayer backgrounds (default: 240)
python autocrop_photos.py input/ output/ --threshold 230

# Higher threshold for very light backgrounds
python autocrop_photos.py input/ output/ --threshold 245
```

### Add More Border Padding

```bash
# Add 20 pixels of padding instead of default 10
python autocrop_photos.py input/ output/ --padding 20
```

### Preview Mode

Review each crop before saving (useful for testing settings):

```bash
python autocrop_photos.py input/ output/ --preview
```

In preview mode:
- Press any key to save and continue
- Press 's' to skip current image
- Press 'q' to quit

### Process Specific File Types

```bash
# Only process JPG files
python autocrop_photos.py input/ output/ --pattern "*.jpg"

# Process files with specific prefix
python autocrop_photos.py input/ output/ --pattern "scan_*"
```

## Troubleshooting

### Photos Not Detected

If the script can't find your photos:

1. **Try adjusting the threshold**: Lower values (220-235) work better for photos with darker edges
2. **Check image quality**: Very low contrast photos may need manual adjustment
3. **Preview first**: Use `--preview` to see what's being detected

### Too Much/Little Cropping

- **Too tight**: Increase `--padding` value
- **Too loose**: Decrease `--threshold` value
- **Uneven**: The photo might be skewed - consider pre-processing with rotation correction

### Performance Tips

For hundreds of photos:
1. Test settings on a few images first using `--preview`
2. Once settings are good, run without preview for faster processing
3. The script processes images sequentially - expect ~1-2 seconds per image

## Example Workflow

1. Test on one image:
```bash
python autocrop_photos.py --single test_scan.jpg test_output.jpg --preview
```

2. Fine-tune if needed:
```bash
python autocrop_photos.py --single test_scan.jpg test_output.jpg --threshold 235 --padding 15 --preview
```

3. Process entire batch:
```bash
python autocrop_photos.py scans/ cropped_photos/ --threshold 235 --padding 15
```

## How It Works

The script uses computer vision to:
1. Convert image to grayscale
2. Apply threshold to separate photo from white background
3. Find largest contour (assumed to be the photo)
4. Extract bounding rectangle
5. Add optional padding
6. Crop and save

## Supported Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- TIFF (.tif, .tiff)

## Notes

- Original images are never modified
- Output directory is created if it doesn't exist
- Files keep their original names
- Processing speed depends on image size (typically 1-2 seconds per image)