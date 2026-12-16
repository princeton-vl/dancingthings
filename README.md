<p align="center">

  <h1 align="center">DancingThings: Procedural Data Generation for Optical Flow with Spline-Based Deformation</h1>
  <p align="center">
    <a href="https://stamatisalex.github.io/"><strong>Stamatis Alexandropoulos</strong></a>
    ·
    <a href="https://kkayan.com/"><strong>Karhan Kayan</strong></a>
    ·
    <a href="https://www.cs.princeton.edu/~jiadeng/"><strong>Jia Deng</strong></a>
  </p>
  <h4 align="center">
  Princeton University
  </h4>
</p>

<h3 align="center"><a href="https://dancingthings.cs.princeton.edu/">Website</a> | <a href="TODO arXiv URL">Paper</a></h3>

<p align="center">
  <img src="docs/images/dancingthings_mosaic_1.png" alt="Examples of generated DancingThings scenes" width="49%">
  <img src="docs/images/dancingthings_mosaic_2.png" alt="More examples of generated DancingThings scenes" width="49%">
</p>

<p align="center">
DancingThings is built on top of the <a href="https://github.com/princeton-vl/infinigen">Infinigen</a> indoor scenes.
Infinigen's own README is kept at <a href="docs/README_infinigen.md">docs/README_infinigen.md</a>.
</p>


## Citation
If you use our benchmark, data, or method in your work, please cite our paper:
```
@misc{dancingthings,
      title={DancingThings: Procedural Data Generation for Optical Flow with Spline-Based Deformation},
      author={Stamatis Alexandropoulos and Karhan Kayan and Jia Deng},
      year={2026},
      eprint={TODO arXiv id},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={TODO arXiv URL},
}
```

## Download the dataset

A fixed DancingThings dataset of 7200 frames (72 scenes of 100 frames, 24 per cell: `closed`,
`sky_onewall`, `sky_allwalls`) with RGB and per-pixel flow labels is available here:
**[Download the 72-scene dataset](https://drive.google.com/drive/folders/1Kj5OC0VGsH7WviPiVj1Ns26VCEGivAN2?usp=drive_link)**. To generate new scenes instead, follow the sections below.

## Generate scenes

### 0. Install (once)

DancingThings uses the Infinigen 1.0 scene pipeline (`infinigen_examples.generate_indoors`) and the
OpenGL ground-truth tool `customgt`, so install with the "Legacy (1.0)" recipe from
`docs/source/Installation.md` plus the `customgt` build flag.

```bash
git clone --recurse-submodules <this repository>
cd <this repository>
conda create -y -n infinigen python=3.11
conda activate infinigen
INFINIGEN_MINIMAL_INSTALL=False INFINIGEN_INSTALL_TERRAIN=True INFINIGEN_INSTALL_CUSTOMGT=True \
  pip install -e ".[infinigen1]"
```

### 1. Download the HDRI set (once)

DancingThings includes scenes with open rooms, where walls are deleted and the room opens to the
sky. These are the categories `sky_onewall` (ceiling and one wall removed) and `sky_allwalls`
(ceiling and all walls removed). To generate these scenes you need HDRI backgrounds. The sky
cells use 299 Poly Haven sky panoramas (CC0): 278 day, 21 night.

```bash
python infinigen_examples/dancing_things/hdri/get_hdri_all.py $DT_DATA
```

This creates `$DT_DATA/hdri_day_all` and `$DT_DATA/hdri_night` (8.6 GB in total).

### 2. Generate a scene

DancingThings is built upon the existing [Infinigen](https://github.com/princeton-vl/infinigen) indoor scenes. Following the Infinigen's generation pipeline,  `manage_jobs.py` runs every
stage of every scene: coarse layout, populate (motion, deformation, textures, sky), mesh export,
flow ground truth, RGB render, masks and the flow labels.

```bash
OUT=/path/to/scenes

python -m infinigen.datagen.manage_jobs --output_folder $OUT --num_scenes 30 \
  --pipeline_configs local_64GB.gin monocular_video.gin rgb_flow_gt.gin dancing_things.gin \
  --pipeline_overrides get_cmd.driver_script=infinigen_examples.generate_indoors \
      iterate_scene_tasks.frame_range=[1,100] iterate_scene_tasks.n_camera_rigs=1 \
  --configs fast_solve singleroom monocular rrt_cam_indoors dynamic_indoors disable/excluded_assets dancing_things \
  -p camera.spawn_camera_rigs.n_camera_rigs=1 compose_indoors.terrain_enabled=0 \
     restrict_solving.solve_max_rooms=1 compose_indoors.restrict_single_supported_roomtype=True \
     configure_blender.motion_blur=True configure_blender.motion_blur_shutter=0.30 \
     execute_tasks.frame_range=[1,100] execute_tasks.camera_id=[0,0] \
     sky.hdri_dir="'$DT_DATA/hdri_day_all'" sky.hdri_night_dir="'$DT_DATA/hdri_night'"
```

DancingThings has three types of scenes:

- `closed`: closed rooms, like the Infinigen indoor rooms, with the assets moving and deforming
  following the settings in `dancing_things.gin`.
- `sky_onewall`: open rooms with one wall and the ceiling removed.
- `sky_allwalls`: open rooms with all walls and the ceiling removed.

The two open types need the HDRI backgrounds from section 1 (the two `sky.*` overrides are
ignored by `closed`). `--num_scenes` sets how many scenes to generate. By default the command
generates all three types in turn, so 30 scenes give 10 of each. To generate one type only,
append its name to `--configs`. For example, 12 open rooms with one wall removed:

```bash
python -m infinigen.datagen.manage_jobs --output_folder $OUT --num_scenes 12 \
  --pipeline_configs local_64GB.gin monocular_video.gin rgb_flow_gt.gin dancing_things.gin \
  --pipeline_overrides get_cmd.driver_script=infinigen_examples.generate_indoors \
      iterate_scene_tasks.frame_range=[1,100] iterate_scene_tasks.n_camera_rigs=1 \
  --configs fast_solve singleroom monocular rrt_cam_indoors dynamic_indoors disable/excluded_assets dancing_things sky_onewall \
  -p camera.spawn_camera_rigs.n_camera_rigs=1 compose_indoors.terrain_enabled=0 \
     restrict_solving.solve_max_rooms=1 compose_indoors.restrict_single_supported_roomtype=True \
     configure_blender.motion_blur=True configure_blender.motion_blur_shutter=0.30 \
     execute_tasks.frame_range=[1,100] execute_tasks.camera_id=[0,0] \
     sky.hdri_dir="'$DT_DATA/hdri_day_all'" sky.hdri_night_dir="'$DT_DATA/hdri_night'"
```

Notes:

- Motion blur is per scene (sharp or its own shutter), assigned once over the run's seed list and
  stored in `$OUT/shutter_table.json`, which the queue writes on the first run and reuses after.
- Output per scene: `frames/Image` (RGB), `frames/Flow3D`, `frames/Flow3DMask`,
  `frames/MaskedFlow2D`, `frames/DenseFlow2D`.

### 3. Generate one asset and deform it

Infinigen's asset script builds a single object. With `--configs dancing_things` the object is
also deformed with the same space-time lattice deformation the scenes use and textured like a
scene mover.

```bash
# one deformed, textured chair, saved as a .blend
python -m infinigen_examples.generate_individual_assets -f ChairFactory -n 1 -s \
  --configs dancing_things --no_ground -o /path/to/assets
```

Play the animation in Blender, or render it with the usual Blender command line.

## Acknowledgements

DancingThings is built on top of [Infinigen](https://github.com/princeton-vl/infinigen) and its indoor
scene generator; the code in this repository is a fork of it. The pattern recipe of the v2
materials follows [SimpleProc](https://github.com/princeton-vl/SimpleProc)'s; see the header of `textures.py`. Sky panoramas are from
[Poly Haven](https://polyhaven.com) (CC0).
