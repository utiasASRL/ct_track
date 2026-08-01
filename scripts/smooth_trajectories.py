"""Smooth every track's trajectory and save the result as an MCTrack CSV.

Reads data paths from the script config (scripts/config.yaml by default),
optimizes a continuous-time trajectory for every loaded track, and writes the
results to <output_dir>/<detections_csv stem>/, containing:
    config.yaml               - the script config used for this run
    optimization_config.yaml  - the ct_track optimization config used for this run
    <detections_csv name>     - a copy of the original detections CSV
    SMOOTHED_<detections_csv name> - the smoothed boxes (MCTrack CSV)
    smoothed_track_set.npz    - the smoothed TrackSet (native snapshot)
    tracks/<track_id>.npz     - per-track checkpoint, written as each track
                                 finishes so the run can be interrupted and
                                 resumed (a <track_id>.failed marker means
                                 that track's checkpoint holds its original,
                                 un-smoothed boxes)

Interrupted runs resume automatically: rerun with the same config and any
track already checkpointed in tracks/ is loaded instead of re-optimized. If
either config file differs from the one saved on the previous run, you are
prompted to either continue (existing checkpoints are kept, only tracks not
yet checkpointed use the new config) or restart smoothing from scratch.

Usage:
    python scripts/smooth_trajectories.py
    # Restrict to a subset of tracks (for debugging)
    python scripts/smooth_trajectories.py --tracks 4001 4041
"""
import argparse
import os

# Cap BLAS threading to 1 per process before numpy (imported by ct_track
# below) picks up its thread pool. Without this, each worker process spawns
# its own OpenBLAS thread per core, so max_threads worker processes end up
# oversubscribing every core instead of just max_threads of them.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import multiprocessing
import shutil
import sys
import warnings
from pathlib import Path

import yaml

from script_config import DEFAULT_CONFIG_PATH, load_script_config

from ct_track import MCTrackLoader, TrackSet
from ct_track.ct_trajectory import DEFAULT_CONFIG_PATH as OPT_DEFAULT_CONFIG_PATH
from ct_track.ct_trajectory import drop_low_scores, load_config, merge_all_tracks, optimize_track


def _smooth_track(args):
    """Worker: optimize one track, returned as (track_id, track, error).

    Exceptions are caught and returned rather than raised so a failure
    doesn't need to be matched back to its track via a futures dict. The
    pysteam trajectory is dropped because it cannot be pickled back to the
    parent process; only the smoothed boxes are needed for saving.
    """
    track, opt_config = args
    try:
        opt_track = optimize_track(track, opt_config)
    except Exception as e:
        return track.track_id, track, str(e)
    opt_track.track_id = track.track_id
    opt_track.trajectory = None
    return track.track_id, opt_track, None


def _checkpoint_path(tracks_dir, track_id):
    return tracks_dir / f"{track_id}.npz"


def _save_checkpoint(tracks_dir, track, failed):
    """Persist one track's boxes as its own TrackSet snapshot."""
    single = TrackSet()
    single.add_track(track)
    single.save(tracks_dir / track.track_id)
    failed_marker = tracks_dir / f"{track.track_id}.failed"
    if failed:
        failed_marker.touch()
    elif failed_marker.exists():
        failed_marker.unlink()


def _load_checkpoint(tracks_dir, track_id):
    single = TrackSet.load(_checkpoint_path(tracks_dir, track_id))
    track = single.tracks[track_id]
    failed = (tracks_dir / f"{track_id}.failed").exists()
    return track, failed


def _read_yaml_if_exists(path):
    path = Path(path)
    if not path.is_file():
        return None
    with open(path) as f:
        return yaml.safe_load(f)


def _confirm_resume_with_changed_config(run_dir):
    """Ask whether to keep existing checkpoints or wipe them and restart.

    Returns True to keep the checkpoints (resume as usual), False to delete
    tracks_dir and start over. Any non-"continue" answer restarts, so an
    unattended/non-interactive run fails closed instead of silently mixing
    checkpoints from two different configs.
    """
    print(f"Config differs from the one saved in {run_dir}/config.yaml "
          f"(or {run_dir}/optimization_config.yaml) on the previous run.")
    answer = input("Continue using existing checkpoints with the new config, "
                    "or restart smoothing from scratch? [continue/restart]: ").strip().lower()
    return answer == "continue"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="Script config yaml (default: scripts/config.yaml)")
    parser.add_argument("--tracks", nargs="+", default=None,
                        help="Track ids to smooth (default: every track)")
    args = parser.parse_args()
    config = load_script_config(args.config)
    opt_config = load_config()
    opt_config["solver"]["verbose"] = False  # keep batch output readable

    run_dir = config["output_dir"] / config["detections_csv"].stem
    tracks_dir = run_dir / "tracks"
    print(f"Saving results to {run_dir}")
    has_checkpoints = tracks_dir.is_dir() and any(tracks_dir.glob("*.npz"))

    if has_checkpoints:
        current_script_config_path = args.config or DEFAULT_CONFIG_PATH
        prev_script_config = _read_yaml_if_exists(run_dir / "config.yaml")
        prev_opt_config = _read_yaml_if_exists(run_dir / "optimization_config.yaml")
        config_changed = (
            prev_script_config != _read_yaml_if_exists(current_script_config_path)
            or prev_opt_config != _read_yaml_if_exists(OPT_DEFAULT_CONFIG_PATH)
        )
        if config_changed and not _confirm_resume_with_changed_config(run_dir):
            print(f"Restarting: deleting existing checkpoints in {tracks_dir}")
            shutil.rmtree(tracks_dir)
            has_checkpoints = False

    tracks_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config or DEFAULT_CONFIG_PATH, run_dir / "config.yaml")
    shutil.copy2(OPT_DEFAULT_CONFIG_PATH, run_dir / "optimization_config.yaml")
    shutil.copy2(config["detections_csv"], run_dir / config["detections_csv"].name)

    loader = MCTrackLoader(config["detections_csv"], config["sensor_poses"],
                           track_ids=args.tracks)
    track_set = loader.load()

    all_tracks = list(track_set.tracks.values())
    done_ids = {p.stem for p in tracks_dir.glob("*.npz")} if has_checkpoints else set()

    smoothed = TrackSet()
    failed = []
    to_run = []
    for track in all_tracks:
        if track.track_id in done_ids:
            checkpointed_track, was_failed = _load_checkpoint(tracks_dir, track.track_id)
            smoothed.add_track(checkpointed_track)
            if was_failed:
                failed.append(track.track_id)
        else:
            to_run.append(track)

    if done_ids:
        print(f"Resuming from {tracks_dir}: {len(done_ids)}/{len(all_tracks)} tracks already checkpointed")

    max_workers = config.get("max_threads") or os.cpu_count()
    print(f"Optimizing {len(to_run)} tracks with {max_workers} worker processes")
    # multiprocessing.Pool rather than ProcessPoolExecutor: its __exit__ always
    # calls terminate(), which kills worker processes immediately. (An
    # executor's __exit__ calls shutdown(wait=True), which on Ctrl+C would
    # block until every already-submitted task across the whole pool finishes.)
    try:
        with multiprocessing.Pool(processes=max_workers) as pool:
            tasks = [(track, opt_config) for track in to_run]
            for i, (track_id, result_track, error) in enumerate(
                pool.imap_unordered(_smooth_track, tasks, chunksize=1), start=1
            ):
                if error is not None:
                    warnings.warn(f"track {track_id}: optimization failed ({error}); keeping original")
                    failed.append(track_id)
                    smoothed.add_track(result_track)
                    _save_checkpoint(tracks_dir, result_track, failed=True)
                    continue
                smoothed.add_track(result_track)
                _save_checkpoint(tracks_dir, result_track, failed=False)
                print(f"[{i}/{len(to_run)}] track {track_id} done ({len(result_track)} boxes)")
    except KeyboardInterrupt:
        print(f"\nInterrupted; {len(smoothed)}/{len(all_tracks)} tracks checkpointed so far in "
              f"{tracks_dir}. Rerun to resume.")
        raise

    refine = opt_config.get("refine_score") or {}
    if refine.get("enabled"):
        smoothed = drop_low_scores(smoothed, refine["min_refined_score"])

    out_path = run_dir / f"SMOOTHED_{config['detections_csv'].name}"
    loader.save(smoothed, out_path)
    smoothed.save(run_dir / "smoothed_track_set", qcd=opt_config["qcd"])
    n_boxes = sum(len(track) for track in smoothed.tracks.values())
    summary = f"Saved {len(smoothed)} tracks ({n_boxes} boxes) to {run_dir}"
    if failed:
        summary += f"; {len(failed)} track(s) failed and kept their original boxes: {failed}"
    print(summary)

    if config["merge_tracks"]:
        print("Merging fragmented tracks...")
        # Rebuild trajectories directly from the (already-optimized) boxes
        # rather than re-running the solver -- _smooth_track drops the
        # trajectory before returning since it can't be pickled back to this
        # process (see its docstring).
        for track in smoothed.tracks.values():
            if len(track) > 0:
                track.rebuild_trajectory(opt_config["qcd"])
        merged = merge_all_tracks(smoothed, opt_config)
        print(f"Merged {len(smoothed)} tracks down to {len(merged)}")

        # Kept separate from SMOOTHED_/smoothed_track_set.npz (same convention
        # as merge_tracks.py): merged track ids like "4001+4041" aren't valid
        # MCTrack track ids (MCTrackLoader.iter_boxes int()s them), so they
        # can't round-trip through the same CSV/npz as the per-track result.
        merged_csv = run_dir / f"MERGED_{config['detections_csv'].name}"
        loader.save(merged, merged_csv)
        merged.save(run_dir / "merged_track_set", qcd=opt_config["qcd"])
        n_merged_boxes = sum(len(track) for track in merged.tracks.values())
        print(f"Saved {len(merged)} tracks ({n_merged_boxes} boxes) to {run_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
