"""Bounding-box data class."""
import numpy as np


class Box:
    """A single bounding-box detection at one timestamp.

    timestamp: seconds (double precision; resolves ~0.4 us at epoch scale).
    pose: 4x4 SE(3) matrix (T_i_b, box pose in the world/inertial frame).
    velocity: 6x1 body velocity vector.
    lwh: (length, width, height) triple.

    All fields are validated on assignment; the stored arrays are read-only.
    """

    def __init__(self, timestamp, pose, velocity, lwh, score):
        self.timestamp = timestamp
        self.pose = pose
        self.velocity = velocity
        self.lwh = lwh
        self.score = score

    @property
    def timestamp(self) -> float:
        return self._timestamp

    @timestamp.setter
    def timestamp(self, value: float):
        if not np.isfinite(value):
            raise ValueError(f"timestamp must be finite, got {value}")
        self._timestamp = float(value)

    @property
    def pose(self) -> np.ndarray:
        return self._pose

    @pose.setter
    def pose(self, value: np.ndarray):
        value = np.array(value, dtype=float)
        if value.shape != (4, 4):
            raise ValueError(f"pose must be a 4x4 matrix, got shape {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError("pose contains non-finite values")
        if not np.allclose(value[3], [0, 0, 0, 1]):
            raise ValueError(f"pose bottom row must be [0, 0, 0, 1], got {value[3]}")
        C = value[:3, :3]
        if not np.allclose(C @ C.T, np.eye(3), atol=1e-6) or not np.isclose(
            np.linalg.det(C), 1.0, atol=1e-6
        ):
            raise ValueError("pose rotation block is not a valid rotation matrix")
        value.flags.writeable = False
        self._pose = value

    @property
    def velocity(self) -> np.ndarray:
        return self._velocity

    @velocity.setter
    def velocity(self, value: np.ndarray):
        value = np.array(value, dtype=float)
        if value.shape not in ((6,), (6, 1)):
            raise ValueError(f"velocity must be a 6x1 vector, got shape {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError("velocity contains non-finite values")
        value = value.reshape(6, 1)
        value.flags.writeable = False
        self._velocity = value

    @property
    def lwh(self) -> tuple:
        return self._lwh

    @lwh.setter
    def lwh(self, value):
        value = tuple(float(v) for v in value)
        if len(value) != 3:
            raise ValueError(f"lwh must have exactly 3 elements (l, w, h), got {len(value)}")
        for name, v in zip(("l", "w", "h"), value):
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be a positive finite number, got {v}")
        self._lwh = value

    @property
    def score(self) -> float:
        return self._score

    @score.setter
    def score(self, value: float):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {value}")
        self._score = float(value)

    def __repr__(self):
        return f"Box(timestamp={self._timestamp}, lwh={self._lwh}, score={self._score})"
