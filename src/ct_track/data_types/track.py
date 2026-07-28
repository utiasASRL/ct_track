"""Track data class: one object's boxes over time plus its continuous-time trajectory."""
from types import MappingProxyType
from typing import Mapping, Optional

from pysteam.trajectory import Interface as TrajectoryInterface, Time

from .box import Box


class Track:
    """All boxes belonging to one track, keyed by timestamp.

    track_id: unique string identifier of the track.
    boxes: {timestamp: Box}; insert via add_box.
    trajectory: continuous-time trajectory (any pysteam trajectory), or None.

    All fields are validated on assignment; boxes is exposed as a read-only view.
    """

    def __init__(self, track_id, boxes=None, trajectory=None):
        self.track_id = track_id
        self.boxes = {} if boxes is None else boxes
        self.trajectory = trajectory

    @property
    def track_id(self) -> str:
        return self._track_id

    @track_id.setter
    def track_id(self, value: str):
        if not isinstance(value, str):
            raise TypeError(f"track_id must be a string, got {type(value).__name__}")
        if not value:
            raise ValueError("track_id must be a non-empty string")
        self._track_id = value

    @property
    def boxes(self) -> Mapping[float, Box]:
        """Read-only view of {timestamp: Box}; use add_box to insert."""
        return MappingProxyType(self._boxes)

    @boxes.setter
    def boxes(self, value: Mapping[float, Box]):
        items = dict(value)
        for timestamp, box in items.items():
            if not isinstance(box, Box):
                raise TypeError(
                    f"boxes values must be Box instances, got {type(box).__name__}"
                )
            if timestamp != box.timestamp:
                raise ValueError(
                    f"boxes key {timestamp} does not match its Box.timestamp {box.timestamp}"
                )
        self._boxes = items

    @property
    def trajectory(self) -> Optional[TrajectoryInterface]:
        return self._trajectory

    @trajectory.setter
    def trajectory(self, value: Optional[TrajectoryInterface]):
        if value is not None and not isinstance(value, TrajectoryInterface):
            raise TypeError(
                f"trajectory must be a pysteam trajectory Interface or None, "
                f"got {type(value).__name__}"
            )
        self._trajectory = value

    @property
    def start_timestamp(self) -> Optional[float]:
        """Earliest timestamp among the track's boxes, or None if empty."""
        return min(self._boxes) if self._boxes else None

    @property
    def end_timestamp(self) -> Optional[float]:
        """Latest timestamp among the track's boxes, or None if empty."""
        return max(self._boxes) if self._boxes else None

    def add_box(self, box: Box):
        """Insert a box, keyed by its own timestamp."""
        if not isinstance(box, Box):
            raise TypeError(f"expected a Box, got {type(box).__name__}")
        if box.timestamp in self._boxes:
            raise ValueError(
                f"track {self._track_id} already has a box at timestamp {box.timestamp}"
            )
        self._boxes[box.timestamp] = box

    def mean_lwh(self) -> tuple:
        """Mean (l, w, h) over all boxes in the track."""
        if not self._boxes:
            raise ValueError(f"track {self._track_id} has no boxes to average")
        n = len(self._boxes)
        sums = [0.0, 0.0, 0.0]
        for box in self._boxes.values():
            for i, v in enumerate(box.lwh):
                sums[i] += v
        return tuple(s / n for s in sums)

    def sample(self, timestamp: float) -> Box:
        """Sample the trajectory at an arbitrary timestamp, returning a Box.

        The returned box uses this track's mean (l, w, h) and a score of 1.0,
        since a sampled pose/velocity has no associated detection confidence.
        """
        if self._trajectory is None:
            raise ValueError(f"track {self._track_id} has no trajectory to sample")

        time = Time(secs=timestamp)
        T_b_i = self._trajectory.get_pose_interpolator(time).evaluate()
        w_ib_inb = self._trajectory.get_velocity_interpolator(time).evaluate()

        return Box(
            timestamp=timestamp,
            pose=T_b_i.inverse().matrix(),
            velocity=-w_ib_inb,
            lwh=self.mean_lwh(),
            score=1.0,
        )

    def __len__(self):
        return len(self._boxes)

    def __repr__(self):
        return (
            f"Track(track_id={self._track_id!r}, num_boxes={len(self._boxes)}, "
            f"has_trajectory={self._trajectory is not None})"
        )
