"""TrackSet data class: all tracks from one input sequence."""
import warnings
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .box import Box
from .track import Track


class TrackSet:
    """A grouping of Tracks, keyed by track_id.

    tracks: {track_id: Track}; insert via add_track.

    All fields are validated on assignment; tracks is exposed as a read-only view.
    """

    def __init__(self, tracks=None):
        self.tracks = {} if tracks is None else tracks

    @property
    def tracks(self) -> Mapping[str, Track]:
        """Read-only view of {track_id: Track}; use add_track to insert."""
        return MappingProxyType(self._tracks)

    @tracks.setter
    def tracks(self, value: Mapping[str, Track]):
        items = dict(value)
        for track_id, track in items.items():
            if not isinstance(track, Track):
                raise TypeError(
                    f"tracks values must be Track instances, got {type(track).__name__}"
                )
            if track_id != track.track_id:
                raise ValueError(
                    f"tracks key {track_id!r} does not match its Track.track_id "
                    f"{track.track_id!r}"
                )
        self._tracks = items

    def add_track(self, track: Track):
        """Insert a track, keyed by its own track_id."""
        if not isinstance(track, Track):
            raise TypeError(f"expected a Track, got {type(track).__name__}")
        if track.track_id in self._tracks:
            raise ValueError(f"track set already has a track with id {track.track_id!r}")
        self._tracks[track.track_id] = track

    def add_box(self, track_id: str, box: Box):
        """Add a box to the track with the given id, creating the track if needed."""
        track = self._tracks.get(track_id)
        if track is None:
            new_track = Track(track_id=track_id)
            new_track.add_box(box)
            self.add_track(new_track)
        else:
            track.add_box(box)

    def subset(self, track_ids) -> "TrackSet":
        """Return a new TrackSet containing only the tracks with the given ids.

        Warns (without raising) for any requested id not present in this set.
        """
        track_set = TrackSet()
        for track_id in track_ids:
            track = self._tracks.get(track_id)
            if track is None:
                warnings.warn(f"track id {track_id!r} not found in track set; skipping")
            else:
                track_set.add_track(track)
        return track_set

    def subset_at_time(self, timestamp: float) -> "TrackSet":
        """Return a new TrackSet with tracks whose start/end span the given timestamp."""
        track_set = TrackSet()
        for track in self._tracks.values():
            if track.start_timestamp is not None and track.start_timestamp <= timestamp <= track.end_timestamp:
                track_set.add_track(track)
        return track_set

    def boxes_at(self, timestamp: float) -> dict:
        """Return all boxes present at an exact timestamp, as {track_id: Box}."""
        return {
            track_id: track.boxes[timestamp]
            for track_id, track in self._tracks.items()
            if timestamp in track.boxes
        }

    def timestamps(self) -> list:
        """Return all timestamps with at least one box, sorted ascending."""
        return sorted({t for track in self._tracks.values() for t in track.boxes})

    def save(self, path) -> Path:
        """Save all tracks and boxes losslessly to a compressed .npz file.

        This is the native TrackSet snapshot format; use a BoxLoader's save()
        to export in a dataset's own format instead. Track trajectories are
        not persisted (re-optimize after loading to rebuild them). Returns the
        actual path written (a .npz suffix is appended if missing).
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        if any(track.trajectory is not None for track in self._tracks.values()):
            warnings.warn("TrackSet.save does not persist trajectories; they are dropped")
        track_ids, timestamps, poses, velocities, lwhs, scores = [], [], [], [], [], []
        for track_id, track in self._tracks.items():
            for box in track.boxes.values():
                track_ids.append(track_id)
                timestamps.append(box.timestamp)
                poses.append(box.pose)
                velocities.append(box.velocity[:, 0])
                lwhs.append(box.lwh)
                scores.append(box.score)
        np.savez_compressed(
            path,
            all_track_ids=np.array(list(self._tracks), dtype=str),
            box_track_id=np.array(track_ids, dtype=str),
            timestamp=np.array(timestamps, dtype=float),
            pose=np.array(poses, dtype=float).reshape(-1, 4, 4),
            velocity=np.array(velocities, dtype=float).reshape(-1, 6),
            lwh=np.array(lwhs, dtype=float).reshape(-1, 3),
            score=np.array(scores, dtype=float),
        )
        return path

    @classmethod
    def load(cls, path) -> "TrackSet":
        """Load a TrackSet previously written by save()."""
        with np.load(Path(path)) as data:
            track_set = cls()
            for track_id in data["all_track_ids"]:
                track_set.add_track(Track(track_id=str(track_id)))
            for i, track_id in enumerate(data["box_track_id"]):
                track_set.add_box(str(track_id), Box(
                    timestamp=float(data["timestamp"][i]),
                    pose=data["pose"][i],
                    velocity=data["velocity"][i],
                    lwh=tuple(data["lwh"][i]),
                    score=float(data["score"][i]),
                ))
        return track_set

    def __len__(self):
        return len(self._tracks)

    def __repr__(self):
        return f"TrackSet(num_tracks={len(self._tracks)})"
