"""TrackSet data class: all tracks from one input sequence."""
from types import MappingProxyType
from typing import Mapping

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

    def __len__(self):
        return len(self._tracks)

    def __repr__(self):
        return f"TrackSet(num_tracks={len(self._tracks)})"
