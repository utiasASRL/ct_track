import numpy as np
import pytest
from pysteam.trajectory.const_vel import Interface as ConstVelInterface

from ct_track import Box, Track, TrackSet


def make_box(timestamp=1.0, **overrides):
    kwargs = dict(
        timestamp=timestamp,
        pose=np.eye(4),
        velocity=np.zeros(6),
        lwh=(4.5, 1.8, 1.6),
        score=0.9,
    )
    kwargs.update(overrides)
    return Box(**kwargs)


def make_set():
    track_set = TrackSet()
    pose = np.eye(4)
    pose[:3, 3] = [1.0, -2.0, 0.5]
    track_set.add_box("4001", make_box(1.0, pose=pose, velocity=np.arange(6.0), score=0.7))
    track_set.add_box("4001", make_box(2.0))
    track_set.add_box("4041", make_box(1.5, lwh=(2.0, 1.0, 1.5)))
    return track_set


class TestSaveLoad:
    def test_round_trip_is_lossless(self, tmp_path):
        original = make_set()
        saved_path = original.save(tmp_path / "tracks.npz")
        loaded = TrackSet.load(saved_path)

        assert sorted(loaded.tracks) == sorted(original.tracks)
        for track_id, track in original.tracks.items():
            loaded_track = loaded.tracks[track_id]
            assert sorted(loaded_track.boxes) == sorted(track.boxes)
            for t, box in track.boxes.items():
                loaded_box = loaded_track.boxes[t]
                assert loaded_box.timestamp == box.timestamp
                assert np.array_equal(loaded_box.pose, box.pose)
                assert np.array_equal(loaded_box.velocity, box.velocity)
                assert loaded_box.lwh == box.lwh
                assert loaded_box.score == box.score

    def test_appends_npz_suffix(self, tmp_path):
        saved_path = make_set().save(tmp_path / "tracks")
        assert saved_path.name == "tracks.npz"
        assert saved_path.is_file()

    def test_empty_track_survives(self, tmp_path):
        track_set = make_set()
        track_set.add_track(Track(track_id="empty"))
        loaded = TrackSet.load(track_set.save(tmp_path / "tracks.npz"))
        assert "empty" in loaded.tracks
        assert len(loaded.tracks["empty"]) == 0

    def test_merged_from_round_trips(self, tmp_path):
        track_set = TrackSet()
        track_set.add_track(Track(track_id="4001", merged_from=("4001", "4002")))
        track_set.add_track(Track(track_id="4041"))

        loaded = TrackSet.load(track_set.save(tmp_path / "tracks.npz"))

        assert loaded.tracks["4001"].merged_from == ("4001", "4002")
        assert loaded.tracks["4041"].merged_from is None

    def test_empty_set_round_trips(self, tmp_path):
        loaded = TrackSet.load(TrackSet().save(tmp_path / "empty.npz"))
        assert len(loaded) == 0

    def test_trajectory_dropped_with_warning(self, tmp_path):
        track_set = make_set()
        track_set.tracks["4001"].trajectory = ConstVelInterface(qcd=np.ones(6))
        with pytest.warns(UserWarning, match="trajectories"):
            saved_path = track_set.save(tmp_path / "tracks.npz")
        loaded = TrackSet.load(saved_path)
        assert loaded.tracks["4001"].trajectory is None
