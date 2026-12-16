# Eevee Render Output Folder Fix

## Problem
The Eevee renderer was creating separate folders for each frame (e.g., `frames_0_0_0001_0`, `frames_0_0_0009_0`, `frames_0_0_0017_0`) instead of putting all frames from the same camera into a single folder like the Cycles renderer does.

Additionally, optical flow PNG visualizations were not being generated during rendering.

A third issue was that the `reorganize_old_framesfolder` function was failing with "Directory not empty" errors when trying to clean up the new folder structure.

## Root Cause
1. The `output_folder` path in `queue_render_eevee` (and `queue_render`) was using `get_suffix(output_indices)` which includes the frame number. This caused each frame block to create its own folder.
2. The `reorganize_old_framesfolder` function didn't handle the new structure where files are already organized in camera subdirectories.

## Solution

### 1. Added `get_suffix_without_frame()` function
**File:** `src/infinigen/tools/suffixes.py`

Added a new function that generates a suffix without the frame number component:
```python
def get_suffix_without_frame(indices):
    """Get suffix without the frame number component for folder naming."""
    suffix = ""
    if indices is None:
        return suffix
    indices = copy(indices)
    for key in SUFFIX_ORDERING:
        if key == "frame":
            continue  # Skip frame number
        val = indices.get(key, 0)
        suffix += "_" + str(val)
    return suffix
```

### 2. Updated `queue_render_eevee()` 
**File:** `src/infinigen/datagen/job_funcs.py`

Modified to use the suffix without frame number for the output folder:
```python
from infinigen.tools.suffixes import get_suffix_without_frame
output_suffix_folder = get_suffix_without_frame(output_indices)
output_folder = Path(f"{folder}/frames{output_suffix_folder}")
```

### 3. Updated `queue_render()` for consistency
**File:** `src/infinigen/datagen/job_funcs.py`

Applied the same fix to the Cycles renderer for consistency.

### 4. Added optical flow PNG visualization
**File:** `src/infinigen_v2/exporters/render_eevee.py`

Added code to generate PNG visualizations for optical flow files after postprocessing:
```python
# Generate PNG visualization for optical flow
if pass_config.type == ExportType.OPTICAL_FLOW and postprocessed_path.suffix == ".npy":
    try:
        from infinigen_v2.exporters.visualize_gt import visualize_flow
        vis_path = postprocessed_path.with_stem(f"{postprocessed_path.stem}_vis").with_suffix(".png")
        visualize_flow(postprocessed_path, vis_path)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Failed to generate optical flow visualization: {e}")
```

### 5. Fixed `reorganize_old_framesfolder()` to handle new structure
**File:** `src/infinigen/tools/datarelease_toolkit.py`

Updated the function to:
- Detect when a folder already has camera subdirectories (new structure)
- Move the entire folder to `frames/` instead of reorganizing files
- Handle errors gracefully when directories can't be removed
```python
# Check if folder is already organized (contains camera subdirectories)
has_camera_subdirs = any(
    p.is_dir() and p.name.startswith("camera_") for p in frames_old.iterdir()
)

# If already organized with camera subdirectories, skip reorganization
if has_camera_subdirs:
    # If this is not already the "frames" folder, move it there
    if frames_dest != frames_old and not frames_dest.exists():
        shutil.move(frames_old, frames_dest)
    return
```

## Result

### Before
```
frames_0_0_0001_0/
  camera_0_0/
    Image_0001.png
    OpticalFlow_0001.npy
    ...
frames_0_0_0009_0/
  camera_0_0/
    Image_0009.png
    OpticalFlow_0009.npy
    ...
frames_0_0_0017_0/
  camera_0_0/
    Image_0017.png
    OpticalFlow_0017.npy
    ...
```

### After
```
frames_0_0_0/
  camera_0_0/
    Image_0001.png
    OpticalFlow_0001.npy
    OpticalFlow_0001_vis.png
    Image_0009.png
    OpticalFlow_0009.npy
    OpticalFlow_0009_vis.png
    Image_0017.png
    OpticalFlow_0017.npy
    OpticalFlow_0017_vis.png
    ...
```

OR organized by pass type (depending on configuration):
```
frames_0_0_0/
  Image/
    camera_0/
      Image_0_0_0001_0.png
      Image_0_0_0009_0.png
      Image_0_0_0017_0.png
      ...
  OpticalFlow/
    camera_0/
      OpticalFlow_0_0_0001_0.npy
      OpticalFlow_0_0_0001_0_vis.png
      OpticalFlow_0_0_0009_0.npy
      OpticalFlow_0_0_0009_0_vis.png
      ...
```

## Testing
Run `test_suffix_fix.py` to verify the suffix generation is working correctly:
```bash
python test_suffix_fix.py
```

This will show that all frames from the same camera rig now use the same folder (`frames_0_0_0`) regardless of the frame number.
