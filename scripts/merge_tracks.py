"""Merge fragmented tracks in an existing smoothed run.

Reads a run folder produced by smooth_trajectories.py -- its
smoothed_track_set.npz and config.yaml -- and rebuilds each track's
trajectory directly from its (already-optimized) boxes, with no re-running
of the solver (see Track.rebuild_trajectory; a saved TrackSet doesn't
persist trajectories, but they're fully recoverable from the boxes plus the
qcd process-noise setting, which smooth_trajectories.py saves alongside the
boxes in smoothed_track_set.npz). Merges mergeable fragments from there (see
ct_trajectory.merge_all_tracks) and writes the result alongside the existing
run outputs:
    MERGED_<detections_csv name> - merged boxes (MCTrack CSV)
    merged_track_set.npz         - merged TrackSet (native snapshot)

Merge thresholds and re-optimization noise models come from ct_track's own
config (src/ct_track/config/optimization.yaml, "merge" key). The qcd used to
rebuild and re-save trajectories, though, comes from smoothed_track_set.npz
itself (see TrackSet.qcd) -- whatever smooth_trajectories.py actually used
to build it -- not from the current optimization.yaml, so a merge stays
faithful to that run even if the default config has since changed.

Usage:
    python scripts/merge_tracks.py <run_dir>
    python scripts/merge_tracks.py <run_dir> --tracks 4001 4041
"""
import argparse
from pathlib import Path

from script_config import load_script_config

from ct_track import MCTrackLoader, TrackSet
from ct_track.ct_trajectory import load_config, merge_all_tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path,
                        help="Output folder from smooth_trajectories.py")
    parser.add_argument("--tracks", nargs="+", default=None,
                        help="Track ids to merge (default: every track)")
    args = parser.parse_args()
    run_dir = args.run_dir

    config = load_script_config(run_dir / "config.yaml")
    smoothed_csv = run_dir / f"SMOOTHED_{config['detections_csv'].name}"
    smoothed_npz = run_dir / "smoothed_track_set.npz"
    for path in (smoothed_csv, smoothed_npz):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found; is {run_dir} an output folder from smooth_trajectories.py?"
            )

    track_set = TrackSet.load(smoothed_npz)
    qcd = track_set.qcd
    if qcd is None:
        raise RuntimeError(
            f"{smoothed_npz} has no saved qcd (from an older smooth_trajectories.py run?); "
            "re-run smoothing to regenerate it."
        )
    if args.tracks is not None:
        track_set = track_set.subset(args.tracks)  # subset() doesn't carry qcd over
    print(f"Loaded {len(track_set)} tracks with trajectories from {smoothed_npz}")

    opt_config = load_config()
    opt_config["qcd"] = qcd.tolist()
    opt_config["solver"]["verbose"] = False  # keep output readable

    merged = merge_all_tracks(track_set, opt_config)
    print(f"Merged {len(track_set)} tracks down to {len(merged)}")

    # An MCTrackLoader is only needed for write_boxes()'s CSV format /
    # load_poses(); smoothed_csv just satisfies its constructor's format
    # check, it is not re-parsed.
    loader = MCTrackLoader(smoothed_csv, config["sensor_poses"])
    out_csv = run_dir / f"MERGED_{config['detections_csv'].name}"
    loader.save(merged, out_csv)
    merged.save(run_dir / "merged_track_set", qcd=qcd)
    n_boxes = sum(len(track) for track in merged.tracks.values())
    print(f"Saved {len(merged)} tracks ({n_boxes} boxes) to {run_dir}")


if __name__ == "__main__":
    main()
