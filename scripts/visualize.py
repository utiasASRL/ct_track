"""Visualize the full BEV history of tracked bounding boxes from a CSV.

Data paths (detections CSV, lidar poses, output directory) come from a
config file, scripts/config.yaml by default.

Usage:
    # All tracks (no optimization)
    python scripts/visualize.py
    # Selected tracks, each plotted alongside its optimized copy
    python scripts/visualize.py --tracks 4001 4041
    # Save into the config's output_dir instead of showing a window
    python scripts/visualize.py --tracks 4001 --save tracks.png
"""
import argparse
from pathlib import Path

from script_config import load_script_config

import numpy as np
from pylgmath import se3op
from pyboreas.utils.odometry import read_traj_file_gt

from ct_track import MCTrackLoader
from ct_track.ct_trajectory import optimize_all_tracks


def box_corners_bev(box):
    """Return the 4 BEV (x, y) corners of an oriented box, closed for plotting."""
    half_l, half_w = box.lwh[0] / 2, box.lwh[1] / 2
    corners = np.array([
        [half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w],
        [half_l, half_w],
    ])
    C_i_b_SO2 = box.pose[:2, :2]  # BEV projection of the box rotation
    return corners @ C_i_b_SO2.T + box.pose[:2, 3]


def plot_tracks(track_set, lidar_poses_path, save=None, crop_lidar_to_tracks=False):
    """Plot the BEV history of every track in a TrackSet.

    With crop_lidar_to_tracks, only the part of the lidar trajectory within
    the tracks' observation time span (plus padding) is drawn.
    """
    import matplotlib.pyplot as plt

    all_timestamps = track_set.timestamps()
    total_elapsed = all_timestamps[-1] - all_timestamps[0]

    fig, ax = plt.subplots(figsize=(10, 10))

    # One fixed categorical color per track id; cycles past 10 tracks.
    cmap = plt.get_cmap("tab10")
    track_colors = {track_id: cmap(i % cmap.N) for i, track_id in enumerate(track_set.tracks)}

    for track_id, track in track_set.tracks.items():
        color = track_colors[track_id]
        boxes = sorted(track.boxes.values(), key=lambda b: b.timestamp)
        centers = np.array([box.pose[:2, 3] for box in boxes])

        ax.plot(centers[:, 0], centers[:, 1], color=color, linewidth=1, zorder=1,
                label=str(track_id))

        for box in boxes:
            corners = box_corners_bev(box)
            ax.plot(corners[:, 0], corners[:, 1], color=color, linewidth=1.5, zorder=2)

        # Visualize velocity as an arrow from the box center, with size scaled to the velocity magnitude.
        for box in boxes:
            center = box.pose[:2, 3]
            # Rotate the body-frame velocity into the inertial frame
            v_bi_ini = (box.pose[:3, :3] @ box.velocity[:3, 0])[:2]
            vel_mag = np.linalg.norm(v_bi_ini)
            if vel_mag > 0.1:  # only plot arrows for significant velocity
                arrow_length = 0.5 * vel_mag  # scale factor for visibility
                arrow_end = center + (v_bi_ini / vel_mag) * arrow_length
                ax.annotate("", xy=arrow_end, xytext=center,
                            arrowprops=dict(arrowstyle="->", color=color, lw=1.5), zorder=3)

        ax.plot(*centers[0], marker="o", color=color, markersize=4, zorder=3)
        ax.plot(*centers[-1], marker="s", color=color, markersize=4, zorder=3)
        ax.annotate(str(track_id), centers[0], textcoords="offset points",
                    xytext=(6, 6), fontsize=9, color="0.3")

    # Also plot the lidar position + orientation
    T_l2_l_vec = np.array([0, 0, 0, 0, 0, np.pi / 4]).reshape(6, 1)  # Rotate poses to direction of motion
    T_l2_l = se3op.vec2tran(T_l2_l_vec)
    lid_poses, lid_times = read_traj_file_gt(str(lidar_poses_path), T_ab=T_l2_l, dim=3)
    if crop_lidar_to_tracks:
        pad = 2.0  # seconds of lidar trajectory to keep around the tracks' time span
        t_min, t_max = all_timestamps[0] - pad, all_timestamps[-1] + pad
        lid_poses = [T for T, t in zip(lid_poses, lid_times) if t_min <= t * 1e-6 <= t_max]
    downsample_factor = 5
    poses = np.array(lid_poses)[::downsample_factor]
    # Invert poses to get lidar trajectory in ENU frame
    T_i_l_poses = np.linalg.inv(poses)
    lidar_positions = np.array([pose[:3, 3] for pose in T_i_l_poses])
    lidar_yaws = np.array([-se3op.tran2vec(pose)[5] for pose in T_i_l_poses])
    ax.plot(lidar_positions[:, 0], lidar_positions[:, 1], color="orange", linewidth=1, zorder=1)
    ax.quiver(lidar_positions[:, 0], lidar_positions[:, 1],
              np.sin(lidar_yaws), np.cos(lidar_yaws),
              color="orange", scale=20, width=0.005, zorder=2, alpha=0.5)

    if len(track_set) <= 20:  # a legend with hundreds of tracks hides the plot
        ax.legend(title="track id", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    n_boxes = sum(len(track) for track in track_set.tracks.values())
    ax.set_title(f"{len(track_set)} tracks, {n_boxes} boxes over {total_elapsed:.1f} s")
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
        print(f"Saved {save}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="Script config yaml (default: scripts/config.yaml)")
    parser.add_argument("--tracks", nargs="+", default=None,
                        help="Track ids to load and optimize "
                             "(default: load all tracks, without optimization)")
    parser.add_argument("--save", type=Path, default=None,
                        help="Save the plot to this file instead of showing it; "
                             "relative paths go into the config's output_dir")
    args = parser.parse_args()
    config = load_script_config(args.config)

    import matplotlib
    matplotlib.use("Agg" if args.save else "QtAgg")

    save = None
    if args.save is not None:
        save = args.save if args.save.is_absolute() else config["output_dir"] / args.save
        save.parent.mkdir(parents=True, exist_ok=True)

    loader = MCTrackLoader(config["detections_csv"], config["lidar_poses"],
                           track_ids=args.tracks)
    track_set = loader.load()
    if args.tracks is None:
        print(f"No --tracks given: loaded all {len(track_set)} tracks; "
              "skipping optimization since it would take a very long time.")
    else:
        track_set = optimize_all_tracks(track_set)
    plot_tracks(track_set, config["lidar_poses"], save=save,
                crop_lidar_to_tracks=args.tracks is not None)


if __name__ == "__main__":
    main()
