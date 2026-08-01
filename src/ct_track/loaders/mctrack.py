"""Loader for tracked bounding-box CSVs (e.g. final_ps_dict_mctrack.csv) on Boreas."""
import csv
import os
import warnings
from pathlib import Path

import numpy as np
import yaml
from pylgmath import Transformation, so3op, se3op

from ..data_types import Box
from .base import BoxLoader

EXPECTED_COLUMNS = [
    "frame", "track_id", "x", "y", "z",
    "l", "w", "h", "yaw", "cls", "score", "vx", "vy",
]

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "config", "mctrack.yaml"
)

# Rotation by pi about the box z-axis, used to flip a heading that points
# opposite to the measured direction of travel.
_ROT_Z_PI = np.diag([-1.0, -1.0, 1.0, 1.0])


def load_config(path=DEFAULT_CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def _yaw_pitch_roll_to_rot(yaw, pitch, roll):
    """Intrinsic yaw-then-pitch-then-roll rotation matrix (Boreas applanix convention)."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    C_yaw = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    C_pitch = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    C_roll = np.array([[1, 0, 0], [0, cr, sr], [0, -sr, cr]])
    return C_roll @ C_pitch @ C_yaw


def load_sensor_poses(path) -> dict:
    """Parse a Boreas applanix-style sensor-poses CSV into {timestamp_us: T_i_s}.

    Rows (after the header) are comma-separated: time, x, y, z, vx, vy, vz,
    roll, pitch, yaw, ... (trailing columns, e.g. covariance, are ignored).
    T_i_s is the sensor pose in the world/inertial frame.
    """
    poses_by_time = {}
    with open(path) as f:
        next(f)  # header
        for line in f:
            fields = [float(v) for v in line.strip().split(",") if v]
            timestamp_us = int(fields[0])
            T_i_s = np.eye(4)
            T_i_s[:3, 3] = fields[1:4]
            T_i_s[:3, :3] = _yaw_pitch_roll_to_rot(fields[9], fields[8], fields[7])
            poses_by_time[timestamp_us] = T_i_s
    return poses_by_time


class MCTrackLoader(BoxLoader):
    """Parses an MCTrack detection CSV and transforms boxes into the
    world (ENU) frame using the sequence's sensor poses.

    csv_path: detection CSV with EXPECTED_COLUMNS.
    sensor_poses_path: CSV of poses for the sensor frame the boxes are given
        in (e.g. a Boreas applanix lidar_poses.csv), of the same sequence.
    track_ids: optional collection of track ids to keep (default: all).
    config: parameter dict as loaded by load_config() (default: DEFAULT_CONFIG_PATH).
    """

    def __init__(self, csv_path, sensor_poses_path, track_ids=None, config=None):
        print(f"Loading MCTrack CSV {csv_path} with config {config}")
        self.config = load_config() if config is None else config
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"No such CSV file: {csv_path}")
        with open(csv_path, newline="") as f:
            header = next(csv.reader(f), None)
        if header != EXPECTED_COLUMNS:
            raise ValueError(
                f"Unexpected CSV format in {csv_path}: "
                f"expected columns {EXPECTED_COLUMNS}, got {header}"
            )
        sensor_poses_path = Path(sensor_poses_path)
        if not sensor_poses_path.is_file():
            raise FileNotFoundError(f"No such sensor poses file: {sensor_poses_path}")
        self.csv_path = csv_path
        self.sensor_poses_path = sensor_poses_path
        self.track_ids = None if track_ids is None else {str(t) for t in track_ids}

    def load_poses(self) -> dict:
        """Load T_i_s (sensor-to-world) poses, keyed by frame timestamp in microseconds."""
        return load_sensor_poses(self.sensor_poses_path)

    def iter_boxes(self):
        T_i_s_by_time = self.load_poses()
        with open(self.csv_path, newline="") as f:
            for line_num, row in enumerate(csv.DictReader(f), start=2):
                if any(value is None or value == "" for value in row.values()):
                    warnings.warn(f"{self.csv_path}:{line_num}: skipping incomplete row")
                    continue
                if float(row["score"]) < self.config["min_load_score"]:
                    continue
                track_id = str(int(row["track_id"]))
                if self.track_ids is not None and track_id not in self.track_ids:
                    continue
                timestamp_us = int(row["frame"])
                yield track_id, self._make_box(row, timestamp_us, T_i_s_by_time[timestamp_us])

    def write_boxes(self, path, pairs, lwh_by_track):
        """Write (track_id, Box) pairs as an MCTrack CSV in the sensor frame.

        Inverts the load-time transforms. The cls column is not stored in Box,
        so it is written as a constant 1.
        """
        T_s_i_by_time = {
            t: Transformation(T_ba=T_i_s).inverse().matrix()
            for t, T_i_s in self.load_poses().items()
        }
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(EXPECTED_COLUMNS)
            for track_id, box in pairs:
                timestamp_us = round(box.timestamp * 1e6)
                T_s_b = T_s_i_by_time[timestamp_us] @ box.pose
                # Flip yaw back to the CSV's yaw_s_b convention
                yaw = -float(so3op.rot2vec(T_s_b[:3, :3])[2, 0])
                # Rotate velocity from the body frame back into the sensor frame
                # Not doing full Ad because the huge world-frame r yields a large
                # spurious linear velocity if the box is far from the sensor
                w_bi_inb = box.velocity
                v_si_ins = T_s_b[:3, :3] @ w_bi_inb[:3]
                l, w, h = lwh_by_track[track_id]
                writer.writerow([
                    timestamp_us, track_id,
                    float(T_s_b[0, 3]), float(T_s_b[1, 3]), float(T_s_b[2, 3]),
                    l, w, h,
                    yaw, 1, box.score,
                    float(v_si_ins[0]), float(v_si_ins[1]),
                ])

    def _make_box(self, row, timestamp_us, T_i_s):
        """Build a world-frame Box from one CSV row and the sensor pose at its time."""
        # Flip yaw so that it is yaw_b_s (instead of yaw_s_b) to match lgmath convention
        yaw = -float(row["yaw"])
        T_s_b = np.eye(4)
        T_s_b[:3, :3] = so3op.vec2rot(np.array([0, 0, yaw]).reshape(3, 1))
        T_s_b[:3, 3] = [float(row["x"]), float(row["y"]), float(row["z"])]
        T_i_b = T_i_s @ T_s_b

        # Rotate velocity into the body frame
        v_bi_inb = T_s_b[:2, :2].transpose() @ np.array([float(row["vx"]), float(row["vy"])])

        # Zero out small velocities to help optimize
        if np.linalg.norm(v_bi_inb) < self.config["min_speed"]:
            v_bi_inb *= 0.0

        # Zero out side velocities since they are not possible
        if abs(v_bi_inb[1]) > self.config["max_side_speed"]:
            v_bi_inb[1] = 0.0

        return Box(
            timestamp=timestamp_us * 1e-6,
            pose=T_i_b,
            velocity=np.array([v_bi_inb[0], v_bi_inb[1], 0.0, 0.0, 0.0, 0.0]),
            lwh=(float(row["l"]), float(row["w"]), float(row["h"])),
            score=float(row["score"]),
        )
