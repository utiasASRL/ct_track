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
  trajectory to each track's boxes, and merges fragmented tracks back together (see
  [Merging fragmented tracks](#merging-fragmented-tracks)).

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
merge_tracks: false                                   # optional; merge fragmented tracks after
                                                       # optimization (smooth_trajectories.py,
                                                       # visualize.py), see Merging fragmented tracks
```

`detections_csv` and `sensor_poses` are handed straight to `MCTrackLoader`, so anything documented
in [Adding a loader](#adding-a-loader) about the sensor frame applies here too. Copy this file and
point it at your own sequence, or pass `--config path/to/your.yaml` to any script below.

### `scripts/smooth_trajectories.py`

Loads every track, fits a continuous-time trajectory to each with `ct_track.ct_trajectory`, and
writes the smoothed boxes back out as an MCTrack CSV plus per-track checkpoints, into
`<output_dir>/<detections_csv stem>/`. Runs are resumable: rerunning with the same config picks up
already-checkpointed tracks instead of re-optimizing them.

With `merge_tracks: true` in the config, fragmented tracks are merged (see
[Merging fragmented tracks](#merging-fragmented-tracks)) as an extra pass after every track is
smoothed and the unmerged `SMOOTHED_`/`smoothed_track_set.npz` are written; the merged result is
saved alongside them as its own `MERGED_<detections_csv name>` / `merged_track_set.npz`, the same
outputs `merge_tracks.py` produces.

```bash
python scripts/smooth_trajectories.py
python scripts/smooth_trajectories.py --tracks 4001 4041   # restrict to a subset, for debugging
python scripts/smooth_trajectories.py --config my_config.yaml
```

### `scripts/visualize.py`

Plots the full bird's-eye-view history of every track in `detections_csv` (or a chosen subset),
alongside the sensor trajectory. With `--tracks`, the selected tracks are also optimized and shown
next to their raw detections. `--merge`/`--no-merge` override the config's `merge_tracks` for this
run (merging only runs when `--tracks` triggers optimization in the first place).

```bash
python scripts/visualize.py                        # all tracks, no optimization
python scripts/visualize.py --tracks 4001 4041      # selected tracks, raw + optimized
python scripts/visualize.py --tracks 4001 --save tracks.png   # save instead of showing a window
python scripts/visualize.py --tracks 4001 4041 --merge   # ... and merge mergeable fragments first
```

### `scripts/visualize_smoothed.py`

An interactive browser over a `smooth_trajectories.py` output folder: pages through tracks one at a
time, showing the original boxes, the smoothed boxes, and the local sensor trajectory around that
track's time span. By default it only browses tracks actually present in `SMOOTHED_`/
`merged_track_set.npz` (not every track in the raw detections CSV, which may cover the whole
sequence even if smoothing itself was restricted via `--tracks`). If the run was also merged
(`merged_track_set.npz` present), each merged track gets an extra page of its own: its original
component tracks (one color each) alongside the final merged track, so you can see how the
fragments got stitched together.

```bash
python scripts/visualize_smoothed.py <run_dir>
python scripts/visualize_smoothed.py <run_dir> --tracks 4001 4041
```

### `scripts/merge_tracks.py`

Merges fragmented tracks in an existing `smooth_trajectories.py` run, without re-optimizing
anything: it rebuilds each track's trajectory straight from `smoothed_track_set.npz`'s boxes
and its saved `qcd` (see [Merging fragmented tracks](#merging-fragmented-tracks)), merges what it
can, and writes `MERGED_<detections_csv name>` and `merged_track_set.npz` into the same run folder.
Useful when you enabled merging after the fact, or want to retry it with different merge thresholds
without re-smoothing.

```bash
python scripts/merge_tracks.py <run_dir>
python scripts/merge_tracks.py <run_dir> --tracks 4001 4041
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

`TrackSet.save()`/`.load()` don't persist trajectories directly (`TrackSet.save(path, qcd=...)`
does persist the `qcd` they were built with though, and `TrackSet.load()` picks it up
automatically as `TrackSet.qcd`). A track's boxes *are* its trajectory's knots, so a trajectory can
be rebuilt from saved boxes without re-optimizing, given that `qcd`:

```python
for track in track_set.tracks.values():
    if len(track) > 0:
        track.rebuild_trajectory(track_set.qcd)   # cheap: no solver involved
```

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

merge:
  max_time_gap: 5.0        # seconds between one track's end and the other's start
  max_position_dist: 3.0   # meters between sampled box centers
  max_yaw_dist: 0.3        # radians between sampled box headings
  max_velocity_dist: 6.0   # m/s between sampled forward (body-x) velocities
```

`qcd`/`vel_noise`/`pose_noise` are diagonal noise terms (not full covariance matrices), and `type`
must be one of the solvers registered in `ct_trajectory.SOLVERS`. This config is independent of any
loader's config: it governs the trajectory fit itself, regardless of which loader produced the
`Box`es being fit. `merge` configures fragment merging, see below.

## Merging fragmented tracks

A single physical object can end up split across multiple track ids (e.g. an occlusion breaks
tracking briefly). `ct_trajectory.merge_all_tracks(track_set, config=None)` repeatedly merges
mergeable fragments in a `TrackSet` until none remain; `merge_track(track, track_set, config=None)`
merges just one track with its closest mergeable candidate. Both need every input track to already
have a fitted `trajectory`.

Two tracks are merge candidates when:
- one track's end and the other's start are within `merge.max_time_gap` seconds of each other, and
- both trajectories, sampled at the midpoint of that gap, land within `max_position_dist`,
  `max_yaw_dist`, and `max_velocity_dist` of each other (`ct_trajectory._box_distance`) — i.e. the
  two fragments' predicted motion agrees at the point they'd join.

Merging two tracks combines their boxes and re-fits a single trajectory over the result (so a
merged track behaves exactly like a track that was never fragmented), printing a line for every
merge as it happens. Chains of fragments (A meets B, then AB meets C) are merged in successive
passes within one `merge_all_tracks` call.

```python
from ct_track.ct_trajectory import merge_all_tracks

merged = merge_all_tracks(track_set)   # all tracks in track_set must already have a trajectory
```

Two scripts drive this:
- `smooth_trajectories.py`, when `merge_tracks: true` is set in `scripts/config.yaml`, merges as a
  final pass after smoothing every track (see [scripts/smooth_trajectories.py](#scriptssmooth_trajectoriespy)).
- `merge_tracks.py` merges an already-smoothed run after the fact, without re-optimizing anything:
  it rebuilds trajectories straight from `smoothed_track_set.npz`'s boxes and its saved `qcd` (see
  [Interfacing with the data structs](#interfacing-with-the-data-structs)) rather than re-running
  the solver, since a track's boxes *are* its trajectory's knots (see
  [scripts/merge_tracks.py](#scriptsmerge_trackspy)).

## TODO

- `ct_trajectory._disambiguated_states`'s +/- pi heading resolution is a heuristic (a slowly-
  adapting reference heading, see the function's docstring) tuned to survive both brief bad-fit
  frames and genuine fast turns on the tracks tested so far. It has no principled way to tell a
  short run of bad detections from the start of a real turn, and can still be fooled by either a
  longer run of bad frames or a very fast/sharp real turn. Worth replacing with something less
  heuristic, e.g. disambiguating against an independent, non-orientation signal (motion direction
  from consecutive box-center deltas, which isn't subject to the same +/- pi box-fit ambiguity) or
  folding the ambiguity directly into the optimizer as a discrete choice rather than resolving it
  upfront. Alternatively, maybe can entirely discard detections for which a heading changes too sharply.