# ct_track

Continuous-time tracking on the [Boreas](https://github.com/utiasASRL/pyboreas) dataset.

`ct_track` takes per-frame 3D bounding-box detections/tracks (e.g. MCTrack output) and fits a
continuous-time trajectory to each track's boxes over time, using `pysteam`'s constant-velocity
trajectory model and nonlinear least-squares.
This gives each tracked object a smooth, queryable pose/velocity estimate at any timestamp rather
than noisy, discrete per-frame detections.

Core pieces:
- `Box` / `Track` / `TrackSet` — data classes for a single detection, one object's boxes over time,
  and all tracks in a sequence, respectively.
- `loaders` (e.g. `MCTrackLoader`) — parse detection CSVs and sensor poses into `TrackSet`s in the
  world (ENU) frame. Boxes may be given in any sensor frame (lidar, camera, radar, ...); a loader
  just needs to supply the poses of that frame, see [Adding a loader](#adding-a-loader).
- `ct_trajectory` — builds and solves the continuous-time optimization problem that fits a
  trajectory to each track's boxes.

## Installation

### Standalone

Clone the repo along with its `pysteam` submodule and install in editable mode:

```bash
git clone --recurse-submodules git@github.com:utiasASRL/ct_track.git
cd ct_track
pip install -r requirements.txt
```

`requirements.txt` installs `ct_track` itself plus the `external/pysteam` submodule in editable
mode, so local changes to either are picked up immediately.

If you already cloned without `--recurse-submodules`, fetch them with:

```bash
git submodule update --init --recursive
```

### As a dependency of another project

`ct_track` declares `pysteam` as a regular git dependency in `pyproject.toml`, so a higher-level
project can depend on it directly without dealing with submodules:

```bash
pip install git+ssh://git@github.com/utiasASRL/ct_track.git
```

or in the consuming project's `pyproject.toml`/`requirements.txt`:

```
ct_track @ git+ssh://git@github.com/utiasASRL/ct_track.git
```

pip will transitively install `pysteam` from its own repository.

## Scripts

`scripts/` contains standalone tools for smoothing and inspecting a sequence's tracks.
`smooth_trajectories.py` and `visualize.py` read their data paths from a shared config file,
`scripts/config.yaml` by default (override with `--config`); `visualize_smoothed.py` instead reads
the config saved into a `smooth_trajectories.py` run folder.

### `scripts/config.yaml`

```yaml
detections_csv: /path/to/final_ps_dict_mctrack.csv   # MCTrack detection/track CSV
sensor_poses: /path/to/applanix/lidar_poses.csv       # poses for the boxes' sensor frame
output_dir: /path/to/output                           # where smooth_trajectories.py writes runs
max_threads: 14                                       # optional; caps smooth_trajectories.py workers
```

`detections_csv` and `sensor_poses` are handed straight to `MCTrackLoader`, so anything documented
in [Adding a loader](#adding-a-loader) about the sensor frame applies here too. Copy this file and
point it at your own sequence, or pass `--config path/to/your.yaml` to any script below.

### `scripts/smooth_trajectories.py`

Loads every track, fits a continuous-time trajectory to each with `ct_track.ct_trajectory`, and
writes the smoothed boxes back out as an MCTrack CSV plus per-track checkpoints, into
`<output_dir>/<detections_csv stem>/`. Runs are resumable: rerunning with the same config picks up
already-checkpointed tracks instead of re-optimizing them.

```bash
python scripts/smooth_trajectories.py
python scripts/smooth_trajectories.py --tracks 4001 4041   # restrict to a subset, for debugging
python scripts/smooth_trajectories.py --config my_config.yaml
```

### `scripts/visualize.py`

Plots the full bird's-eye-view history of every track in `detections_csv` (or a chosen subset),
alongside the sensor trajectory. With `--tracks`, the selected tracks are also optimized and shown
next to their raw detections.

```bash
python scripts/visualize.py                        # all tracks, no optimization
python scripts/visualize.py --tracks 4001 4041      # selected tracks, raw + optimized
python scripts/visualize.py --tracks 4001 --save tracks.png   # save instead of showing a window
```

### `scripts/visualize_smoothed.py`

An interactive browser over a `smooth_trajectories.py` output folder: pages through tracks one at a
time, showing the original boxes, the smoothed boxes, and the local sensor trajectory around that
track's time span.

```bash
python scripts/visualize_smoothed.py <run_dir>
python scripts/visualize_smoothed.py <run_dir> --tracks 4001 4041
```

## Interfacing with the data structs

Once you have a `TrackSet` (e.g. from a loader or `TrackSet.load()`), narrow it down to the tracks
you care about with `subset`/`subset_at_time`, then query each `Track` for a box at any timestamp
with `sample`:

```python
# by track id, warns (doesn't raise) for any id not present
subset = track_set.subset(["4001", "4041"])

# by timestamp, only tracks whose start/end span the given time
subset = track_set.subset_at_time(1733330730809936)

for track in subset.tracks.values():
    box = track.sample(1733330730809936)   # interpolated Box from the fitted trajectory
    print(track.track_id, box.pose)
```

`sample` requires the track to already have a fitted `trajectory` (see `ct_trajectory` below); the
returned `Box` uses the track's mean `(l, w, h)` and a placeholder score of `1.0`, since a sampled
pose/velocity has no associated detection confidence.

## Adding a loader

Detections aren't limited to Boreas/MCTrack or to lidar. A loader just needs to subclass
`ct_track.loaders.BoxLoader` and implement three methods:

- `iter_boxes(self) -> Iterable[Tuple[str, Box]]` — yield `(track_id, Box)` pairs parsed from the
  dataset, with each `Box.pose` already expressed in the world/inertial frame.
- `write_boxes(self, path, pairs, lwh_by_track)` — write ordered `(track_id, Box)` pairs back out
  in the dataset's own format, using `lwh_by_track[track_id]` in place of each box's own size.
- `load_poses(self) -> dict` — return `{timestamp: T_i_s}`, `T_i_s` being the 4x4 SE(3) transform
  from the sensor frame the boxes are given in to the world/inertial frame at that timestamp. The
  sensor frame can be anything (lidar, camera, radar, ...) as long as it's the same frame the boxes
  in `iter_boxes`/`write_boxes` are expressed relative to, and the timestamps line up.

`BoxLoader.load()`/`.save()` (dataset-independent filtering, track assembly, and CSV row ordering)
are provided for you on top of these three. See `ct_track.loaders.MCTrackLoader` for a complete
reference implementation, including `load_sensor_poses()` for parsing a Boreas applanix-style
poses CSV — swap that parser out for your own sensor/dataset's pose source and the rest of
`ct_track` (trajectory optimization, sampling, visualization) works unchanged.

A loader's own tunables (e.g. `MCTrackLoader`'s `min_speed`/`max_side_speed`/`min_score`, see
`src/ct_track/config/mctrack.yaml`) belong in `ct_track/config/` as a packaged YAML file, loaded
through a `DEFAULT_CONFIG_PATH`/`load_config()` pair the same way `mctrack.py` does — this ships a
sensible default with the package (see `[tool.setuptools.package-data]` in `pyproject.toml`) while
still letting callers pass their own `config` dict. Keep these loader-specific and dataset-facing;
they're a different thing from the scripts' `scripts/config.yaml` (data paths, see [Scripts](#scripts))
and from the optimizer's own config (below).

## Optimization config

`ct_track.ct_trajectory` has its own YAML config, `src/ct_track/config/optimization.yaml`, loaded
by default via `load_config()`/`DEFAULT_CONFIG_PATH` and overridable by passing a `config` dict to
`optimize_track()`/`optimize_all_tracks()`:

```yaml
qcd: [2.0, 0.1, 0.1, 0.1, 0.1, 0.1]         # process noise for the constant-velocity motion prior
                                             # (x, y, z, roll, pitch, yaw)
vel_noise: [2.0, 0.5]                       # measurement noise: vx, vy
pose_noise: [0.5, 0.5, 1.0, 1.0, 1.0, 0.5]  # measurement noise: x, y, z, roll, pitch, yaw
cauchy_k: 0.5                               # robust loss scale, to reduce outlier influence

solver:
  type: lev_marq       # one of: gauss_newton, dogleg, lev_marq
  max_iterations: 14
  verbose: true
```

`qcd`/`vel_noise`/`pose_noise` are diagonal noise terms (not full covariance matrices), and `type`
must be one of the solvers registered in `ct_trajectory.SOLVERS`. This config is independent of any
loader's config: it governs the trajectory fit itself, regardless of which loader produced the
`Box`es being fit.