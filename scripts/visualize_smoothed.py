"""Interactively browse per-track smoothing results.

Reads the run folder produced by smooth_trajectories.py (the original and
SMOOTHED_ CSVs, and the sensor poses recorded in its config.yaml) and shows a
local BEV plot for one track at a time: the ego (sensor) trajectory around
that track's time span, its original boxes, and its smoothed boxes overlaid.

If the run was also merged (merge_tracks.py, or smooth_trajectories.py with
merge_tracks: true; see merged_track_set.npz), each merged track gets its own
extra page: its original component tracks (one color each) alongside the
final merged track, so you can see how the fragments were stitched together.

Usage:
    python scripts/visualize_smoothed.py <run_dir>
    python scripts/visualize_smoothed.py <run_dir> --tracks 4001 4041

Controls: Prev/Next buttons, or Right/Left/n keys, to page through tracks;
scroll to zoom, click-drag to pan; q/Escape to close.
"""
import argparse
from pathlib import Path

import numpy as np
from pylgmath import se3op

from script_config import load_script_config
from visualize import box_corners_bev

from ct_track import MCTrackLoader, TrackSet

import matplotlib
matplotlib.use("TkAgg")
# The navigation toolbar owns 'left'/'right' (pan/zoom view history), 'p'
# (pan-tool toggle), and a widgetlock while its pan/zoom tools are active,
# all of which fight with our own key/click handling below. Drop it and
# provide our own zoom (scroll wheel) and paging (buttons/keys) instead.
matplotlib.rcParams["toolbar"] = "None"
import matplotlib.pyplot as plt
from matplotlib.widgets import Button


def _load_sensor_trajectory(poses_by_time):
    """Return (times_us, positions[N,2], yaws[N]) for the full sensor trajectory.

    poses_by_time: {timestamp: T_i_s} as returned by BoxLoader.load_poses().
    """
    T_s2_s_vec = np.array([0, 0, 0, 0, 0, np.pi / 4]).reshape(6, 1)  # rotate to direction of motion
    T_s_s2 = se3op.vec2tran(-T_s2_s_vec)
    times = sorted(poses_by_time)
    T_i_s_poses = np.array([poses_by_time[t] @ T_s_s2 for t in times])
    positions = T_i_s_poses[:, :2, 3]
    yaws = -np.array([se3op.tran2vec(pose)[5] for pose in T_i_s_poses])
    return np.array(times, dtype=float), positions, yaws


def _draw_track_boxes(ax, track, color, label):
    """Draw one track's box history: center path, box outlines, endpoints, velocity arrows.

    Each box's outline and velocity arrow is folded into one polyline / one
    quiver call rather than one artist per box. _draw() recreates every
    artist on each track switch, and with ~2000 tracks to page through in a
    full-sequence session, one ax.annotate() (a fairly heavy FancyArrowPatch)
    per box adds up into real GC pressure and the UI stalls after a while.
    """
    boxes = sorted(track.boxes.values(), key=lambda b: b.timestamp)
    centers = np.array([box.pose[:2, 3] for box in boxes])

    ax.plot(centers[:, 0], centers[:, 1], color=color, linewidth=1, zorder=1, label=label)

    outline_segments = []
    for box in boxes:
        outline_segments.append(box_corners_bev(box))
        outline_segments.append(np.full((1, 2), np.nan))  # break the line between boxes
    outlines = np.concatenate(outline_segments)
    ax.plot(outlines[:, 0], outlines[:, 1], color=color, linewidth=1.5, zorder=2)

    vel_inertial = np.array([(box.pose[:3, :3] @ box.velocity[:3, 0])[:2] for box in boxes])
    moving = np.linalg.norm(vel_inertial, axis=1) > 0.1
    if np.any(moving):
        # scale=2.0 with scale_units="xy" makes arrow length == 0.5 * |velocity|,
        # matching the previous per-box annotate() arrows.
        ax.quiver(centers[moving, 0], centers[moving, 1],
                  vel_inertial[moving, 0], vel_inertial[moving, 1],
                  color=color, angles="xy", scale_units="xy", scale=2.0, width=0.004, zorder=3)

    ax.plot(*centers[0], marker="o", color=color, markersize=5, zorder=4)
    ax.plot(*centers[-1], marker="s", color=color, markersize=5, zorder=4)
    return centers


class TrackBrowser:
    """A matplotlib window that pages through original-vs-smoothed comparisons, one track id at a time."""

    def __init__(self, pages, orig_tracks, smoothed_tracks, merged_tracks,
                 sensor_times, sensor_positions, sensor_yaws):
        # pages: [(track_id, is_merged), ...] -- a merged track can share its
        # id with one of its own (pre-merge) component ids, so a page needs
        # both the id and whether it's the merged view to be unambiguous.
        self.pages = pages
        self.orig_tracks = orig_tracks
        self.smoothed_tracks = smoothed_tracks
        self.merged_tracks = merged_tracks
        self.sensor_times = sensor_times
        self.sensor_positions = sensor_positions
        self.sensor_yaws = sensor_yaws
        self.idx = 0
        self._pan_start = None
        self._pan_busy = False
        self._draw_busy = False
        self.fig, self.ax = plt.subplots(figsize=(9, 9))
        self.fig.subplots_adjust(bottom=0.12)
        prev_ax = self.fig.add_axes([0.35, 0.02, 0.12, 0.05])
        next_ax = self.fig.add_axes([0.53, 0.02, 0.12, 0.05])
        self.prev_button = Button(prev_ax, "< Prev")
        self.next_button = Button(next_ax, "Next >")
        self.prev_button.on_clicked(lambda event: self._step(-1))
        self.next_button.on_clicked(lambda event: self._step(1))

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        # Tk doesn't give the canvas keyboard focus just because the window is
        # open, so arrow keys silently go nowhere until the user clicks it.
        # Grab focus on hover, and again on every scroll/click, since some
        # window managers can steal it back after those interactions.
        self.fig.canvas.mpl_connect("figure_enter_event", self._grab_focus)
        self._grab_focus()
        self._draw()

    def _grab_focus(self, event=None):
        get_tk_widget = getattr(self.fig.canvas, "get_tk_widget", None)
        if get_tk_widget is not None:
            get_tk_widget().focus_force()

    def _step(self, direction):
        if self._draw_busy:
            return  # a previous switch is still rendering; drop this one instead of queuing it
        self.idx = (self.idx + direction) % len(self.pages)
        self._draw()

    def _on_key(self, event):
        if event.key in ("right", "n"):
            self._step(1)
        elif event.key == "left":
            self._step(-1)
        elif event.key in ("q", "escape"):
            plt.close(self.fig)

    def _on_scroll(self, event):
        self._grab_focus()
        if event.inaxes is not self.ax or event.xdata is None:
            return
        factor = 0.85 if event.button == "up" else 1 / 0.85
        x_lo, x_hi = self.ax.get_xlim()
        y_lo, y_hi = self.ax.get_ylim()
        self.ax.set_xlim(event.xdata + (x_lo - event.xdata) * factor,
                          event.xdata + (x_hi - event.xdata) * factor)
        self.ax.set_ylim(event.ydata + (y_lo - event.ydata) * factor,
                          event.ydata + (y_hi - event.ydata) * factor)
        self.fig.canvas.draw_idle()

    def _on_press(self, event):
        self._grab_focus()
        if event.inaxes is not self.ax or event.button != 1:
            return
        # Cache the pixel->data transform at drag start and reuse it for every
        # motion event, rather than re-deriving it from the (already shifted)
        # axes each time, which would make the pan drift.
        self._pan_start = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim(),
                            self.ax.transData.inverted())

    def _on_motion(self, event):
        if self._pan_start is None or event.x is None:
            return
        if self._pan_busy:
            return  # a redraw from an earlier motion event is still in flight; drop this one
        self._pan_busy = True
        try:
            x0, y0, xlim0, ylim0, inv = self._pan_start
            x0_data, y0_data = inv.transform((x0, y0))
            x1_data, y1_data = inv.transform((event.x, event.y))
            dx, dy = x0_data - x1_data, y0_data - y1_data
            self.ax.set_xlim(xlim0[0] + dx, xlim0[1] + dx)
            self.ax.set_ylim(ylim0[0] + dy, ylim0[1] + dy)
            # Draw synchronously (not draw_idle) so _pan_busy accurately covers
            # the render time and later motion events queued behind it are
            # dropped instead of piling up faster than the canvas can render.
            self.fig.canvas.draw()
        finally:
            self._pan_busy = False

    def _on_release(self, event):
        self._pan_start = None

    def _draw(self):
        # Draw synchronously (not draw_idle) and hold _draw_busy for the
        # duration, so _step() can drop switches that arrive faster than a
        # real Tk redraw completes (key-repeat while holding an arrow key,
        # or rapid clicking) instead of letting them queue up and stall the
        # UI until it catches up.
        self._draw_busy = True
        try:
            self._draw_impl()
            self.fig.canvas.draw()
        finally:
            self._draw_busy = False

    def _draw_impl(self):
        ax = self.ax
        ax.clear()
        track_id, is_merged = self.pages[self.idx]
        page = f"({self.idx + 1}/{len(self.pages)})"

        if is_merged:
            self._draw_merged_impl(self.merged_tracks.tracks[track_id], page)
            return

        orig_track = self.orig_tracks.tracks.get(track_id)
        smoothed_track = self.smoothed_tracks.tracks.get(track_id)

        all_centers = []
        timestamps = []
        for track, color, label in (
            (orig_track, "tab:blue", "original"),
            (smoothed_track, "tab:red", "smoothed"),
        ):
            if track is None or len(track) == 0:
                continue
            all_centers.append(_draw_track_boxes(ax, track, color, label))
            timestamps.extend(box.timestamp for box in track.boxes.values())

        self._finish(all_centers, timestamps, f"track {track_id} {page}")

    def _draw_merged_impl(self, merged_track, page):
        """Draw a merged track's page: each original component track (one
        color each) alongside the final merged track, on top and in black."""
        ax = self.ax
        cmap = plt.get_cmap("tab10")
        track_id = merged_track.track_id

        all_centers = []
        timestamps = []
        for i, comp_id in enumerate(merged_track.merged_from):
            comp_track = self.orig_tracks.tracks.get(comp_id)
            if comp_track is None or len(comp_track) == 0:
                continue
            color = cmap(i % cmap.N)
            all_centers.append(_draw_track_boxes(ax, comp_track, color, f"{comp_id} (original)"))
            timestamps.extend(box.timestamp for box in comp_track.boxes.values())

        if len(merged_track) > 0:
            all_centers.append(_draw_track_boxes(ax, merged_track, "black", "merged"))
            timestamps.extend(box.timestamp for box in merged_track.boxes.values())

        self._finish(all_centers, timestamps, f"merged track {track_id} {page}")

    def _finish(self, all_centers, timestamps, title):
        """Draw the local ego trajectory, set axis limits/labels, and title
        the plot; shared tail of _draw_impl and _draw_merged_impl."""
        ax = self.ax
        if not timestamps:
            ax.set_title(f"{title}: no boxes found")
            return

        pad = 2.0  # seconds of ego trajectory to keep around the track's time span
        t_min_us = (min(timestamps) - pad) * 1e6
        t_max_us = (max(timestamps) + pad) * 1e6
        lo, hi = np.searchsorted(self.sensor_times, [t_min_us, t_max_us])
        positions, yaws = self.sensor_positions[lo:hi], self.sensor_yaws[lo:hi]
        if len(positions):
            ax.plot(positions[:, 0], positions[:, 1], color="orange", linewidth=1, zorder=0, label="ego")
            ax.quiver(positions[:, 0], positions[:, 1], np.sin(yaws), np.cos(yaws),
                      color="orange", scale=20, width=0.005, zorder=0, alpha=0.5)

        centers = np.concatenate(all_centers)
        margin = 10.0
        x_lo, y_lo = centers.min(axis=0) - margin
        x_hi, y_hi = centers.max(axis=0) + margin
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend(fontsize=9)
        ax.set_title(f"{title} – Left/Right to page, q to quit")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path,
                        help="Output folder from smooth_trajectories.py")
    parser.add_argument("--tracks", nargs="+", default=None,
                        help="Track ids to browse (default: every track present)")
    args = parser.parse_args()
    run_dir = args.run_dir

    config = load_script_config(run_dir / "config.yaml")
    original_csv = run_dir / config["detections_csv"].name
    smoothed_csv = run_dir / f"SMOOTHED_{config['detections_csv'].name}"
    for path in (original_csv, smoothed_csv):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found; is {run_dir} an output folder from smooth_trajectories.py?"
            )

    smoothed_tracks = MCTrackLoader(smoothed_csv, config["sensor_poses"], track_ids=args.tracks).load()

    # Merged tracks (see merge_tracks.py / smooth_trajectories.py's merge_tracks
    # config option) get their own extra browsing page each: a merged track's
    # merged_from records its original (pre-merge) component ids. A merged
    # track's id can coincide with one of its own components' ids (it now
    # keeps the lower of the two ids it was formed from), so pages are kept
    # as (track_id, is_merged) pairs rather than bare ids.
    merged_npz = run_dir / "merged_track_set.npz"
    # qcd=False: this browser only draws raw box polylines, never samples a
    # trajectory, so skip rebuilding one for every track (can be slow across
    # a large merged_track_set.npz, most of which is just passed-through
    # unmerged tracks).
    merged_tracks = TrackSet.load(merged_npz, qcd=False) if merged_npz.is_file() else None
    merged_ids = []
    if merged_tracks is not None:
        for track_id, track in merged_tracks.tracks.items():
            if track.merged_from is None:
                continue  # merge_all_tracks passes untouched fragments through unchanged
            if args.tracks is None or track_id in args.tracks or any(c in args.tracks for c in track.merged_from):
                merged_ids.append(track_id)
        merged_ids.sort(key=lambda tid: min(int(c) for c in merged_tracks.tracks[tid].merged_from))

    track_ids = args.tracks
    if track_ids is None:
        # Only tracks actually present in SMOOTHED_/MERGED, not everything in
        # the (possibly much larger, e.g. --tracks-restricted-run) original
        # detections CSV.
        track_ids = sorted(set(smoothed_tracks.tracks), key=int)
    pages = [(tid, False) for tid in track_ids] + [(tid, True) for tid in merged_ids]
    if not pages:
        raise SystemExit("No tracks found to browse.")

    # Load original boxes only for the ids we're actually going to show,
    # rather than the whole (possibly huge, full-sequence) original CSV: the
    # non-merged track ids being browsed, plus every merged track's components.
    needed_original_ids = sorted(
        set(track_ids) | {c for tid in merged_ids for c in merged_tracks.tracks[tid].merged_from}
    )
    orig_loader = MCTrackLoader(original_csv, config["sensor_poses"], track_ids=needed_original_ids)
    orig_tracks = orig_loader.load()

    sensor_times, sensor_positions, sensor_yaws = _load_sensor_trajectory(orig_loader.load_poses())
    print(f"Browsing {len(pages)} track(s)"
          + (f" ({len(merged_ids)} merged)" if merged_ids else "")
          + "; Left/Right to page, q to quit")
    TrackBrowser(pages, orig_tracks, smoothed_tracks, merged_tracks,
                 sensor_times, sensor_positions, sensor_yaws)
    plt.show()


if __name__ == "__main__":
    main()
