## Summary of Changes to Fix Eevee Render Output Folders

### Files Modified:

1. **src/infinigen/tools/suffixes.py**
   - Added `get_suffix_without_frame()` function

2. **src/infinigen/datagen/job_funcs.py**
   - Updated `queue_render_eevee()` to use suffix without frame number
   - Applied same fix to `queue_render()` for consistency

3. **src/infinigen_v2/exporters/render_eevee.py**
   - Added automatic PNG visualization generation for optical flow

4. **src/infinigen/tools/datarelease_toolkit.py**
   - Fixed `reorganize_old_framesfolder()` to handle new folder structure
   - Added detection for camera subdirectories
   - Added graceful error handling for directory removal

### Testing:
- `test_suffix_fix.py` - Verifies suffix generation works correctly
- `test_reorganize_fix.py` - Verifies folder reorganization handles both new and legacy structures

### Issue Fixed:
The error `OSError: [Errno 39] Directory not empty: '/n/fs/scratch/kk2285/motion_folder_fixed/1bc46a21/frames_0_0_0'`
has been resolved by updating `reorganize_old_framesfolder()` to properly handle the new folder structure.

### Expected Behavior After Fix:
1. All frames from the same camera rig go into a single folder (e.g., `frames_0_0_0/`)
2. Optical flow files include both `.npy` and `_vis.png` versions
3. The reorganization function properly detects and handles the new structure
4. No more "Directory not empty" errors during rendering
