"""Smooth every track's trajectory and save the result as an MCTrack CSV.

Reads data paths from the script config (scripts/config.yaml by default),
optimizes a continuous-time trajectory for every loaded track, and writes the
smoothed boxes to <output_dir>/SMOOTHED_<detections_csv name>.

Usage:
    python scripts/smooth_trajectories.py
    # Restrict to a subset of tracks (for debugging)
    python scripts/smooth_trajectories.py --tracks 4001 4041
"""
import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from script_config import load_script_config

from ct_track import MCTrackLoader, TrackSet
from ct_track.ct_trajectory import load_config, optimize_track


def _smooth_track(track, opt_config):
    """Worker: optimize one track, returned under its original id.

    The pysteam trajectory is dropped because it cannot be pickled back to
    the parent process; only the smoothed boxes are needed for saving.
    """
    opt_track = optimize_track(track, opt_config)
    opt_track.track_id = track.track_id
    opt_track.trajectory = None
    return opt_track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="Script config yaml (default: scripts/config.yaml)")
    parser.add_argument("--tracks", nargs="+", default=None,
                        help="Track ids to smooth (default: every track)")
    args = parser.parse_args()
    config = load_script_config(args.config)

    loader = MCTrackLoader(config["detections_csv"], config["lidar_poses"],
                           track_ids=args.tracks)
    track_set = loader.load()
    opt_config = load_config()
    opt_config["solver"]["verbose"] = False  # keep batch output readable

    smoothed = TrackSet()
    failed = []
    tracks = list(track_set.tracks.values())
    max_workers = config.get("max_threads") or os.cpu_count()
    print(f"Optimizing {len(tracks)} tracks with {max_workers} worker processes")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_smooth_track, track, opt_config): track for track in tracks}
        for i, future in enumerate(as_completed(futures), start=1):
            track = futures[future]
            try:
                opt_track = future.result()
            except Exception as e:
                warnings.warn(f"track {track.track_id}: optimization failed ({e}); keeping original")
                failed.append(track.track_id)
                smoothed.add_track(track)
                continue
            smoothed.add_track(opt_track)
            print(f"[{i}/{len(tracks)}] track {track.track_id} done ({len(track)} boxes)")

    out_path = config["output_dir"] / f"SMOOTHED_{config['detections_csv'].name}"
    config["output_dir"].mkdir(parents=True, exist_ok=True)
    loader.save(smoothed, out_path)
    n_boxes = sum(len(track) for track in smoothed.tracks.values())
    summary = f"Saved {len(smoothed)} tracks ({n_boxes} boxes) to {out_path}"
    if failed:
        summary += f"; {len(failed)} track(s) failed and kept their original boxes: {failed}"
    print(summary)


if __name__ == "__main__":
    main()
