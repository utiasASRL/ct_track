"""Abstract base for dataset-specific box loaders."""
import abc
import warnings
from typing import Iterable, Tuple

from ..data_types import Box, TrackSet


class BoxLoader(abc.ABC):
    """Loads detections into a TrackSet.

    Subclasses implement iter_boxes(), yielding (track_id, Box) pairs parsed
    from their specific dataset; the generic load() assembles those into a
    TrackSet and applies dataset-independent filtering.
    """

    def load(self, min_boxes: int = 2) -> TrackSet:
        """Assemble all boxes into a TrackSet.

        Tracks with fewer than min_boxes boxes are dropped (a track needs at
        least two observations to constrain a trajectory).
        """
        track_set = TrackSet()
        for track_id, box in self.iter_boxes():
            try:
                track_set.add_box(track_id, box)
            except ValueError as e:
                warnings.warn(f"skipping duplicate box: {e}")
        if min_boxes > 1:
            track_set = TrackSet(tracks={
                track_id: track
                for track_id, track in track_set.tracks.items()
                if len(track) >= min_boxes
            })
        return track_set

    def save(self, track_set: TrackSet, path) -> None:
        """Write a TrackSet to path in this loader's dataset format.

        Boxes are emitted sorted by timestamp then track id, matching the
        frame-major row order of the original detection files. Each row is
        written with its track's mean (l, w, h) instead of the per-box size,
        since one physical object has a single size; the boxes themselves are
        not modified.
        """
        pairs = sorted(
            (
                (track_id, box)
                for track_id, track in track_set.tracks.items()
                for box in track.boxes.values()
            ),
            key=lambda pair: (pair[1].timestamp, pair[0]),
        )
        lwh_by_track = {
            track_id: track.mean_lwh()
            for track_id, track in track_set.tracks.items()
            if len(track) > 0
        }
        self.write_boxes(path, pairs, lwh_by_track)

    @abc.abstractmethod
    def iter_boxes(self) -> Iterable[Tuple[str, Box]]:
        """Yield (track_id, Box) pairs parsed from the dataset."""

    @abc.abstractmethod
    def write_boxes(self, path, pairs: Iterable[Tuple[str, Box]], lwh_by_track: dict) -> None:
        """Write ordered (track_id, Box) pairs to path in the dataset format,
        using lwh_by_track[track_id] in place of each box's own lwh."""

    @abc.abstractmethod
    def load_poses(self) -> dict:
        """Load the sensor poses backing this loader's boxes.

        Returns {timestamp: T_i_s}, T_i_s being the 4x4 SE(3) transform from
        the sensor frame the boxes are given in (whatever that is for this
        loader) to the world/inertial frame at that timestamp, keyed in the
        same timestamp units used by iter_boxes/write_boxes.
        """
