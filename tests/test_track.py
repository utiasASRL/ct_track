import numpy as np
import pytest
from pylgmath import Transformation
from pysteam.evaluable.se3 import SE3StateVar
from pysteam.evaluable.vspace import VSpaceStateVar
from pysteam.trajectory import Time
from pysteam.trajectory.const_vel import Interface as ConstVelInterface

from ct_track import Box, Track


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


def make_trajectory():
    return ConstVelInterface(qcd=np.ones(6))


class TestConstruction:
    def test_minimal(self):
        track = Track(track_id="4001")
        assert track.track_id == "4001"
        assert len(track) == 0
        assert track.trajectory is None

    def test_with_boxes(self):
        box = make_box(1.0)
        track = Track(track_id="4001", boxes={1.0: box})
        assert track.boxes[1.0] is box
        assert len(track) == 1

    def test_with_trajectory(self):
        traj = make_trajectory()
        track = Track(track_id="4001", trajectory=traj)
        assert track.trajectory is traj

    def test_track_id_required(self):
        with pytest.raises(TypeError):
            Track()


class TestTrackId:
    def test_reassignment(self):
        track = Track(track_id="4001")
        track.track_id = "4001_opt"
        assert track.track_id == "4001_opt"

    @pytest.mark.parametrize("bad", [4001, None, 1.5])
    def test_non_string_rejected(self, bad):
        with pytest.raises(TypeError, match="track_id"):
            Track(track_id=bad)

    def test_empty_string_rejected(self):
        with pytest.raises(ValueError, match="non-empty"):
            Track(track_id="")


class TestBoxes:
    def test_setter_replaces_all(self):
        track = Track(track_id="1", boxes={1.0: make_box(1.0)})
        track.boxes = {2.0: make_box(2.0), 3.0: make_box(3.0)}
        assert sorted(track.boxes) == [2.0, 3.0]

    def test_setter_copies_input(self):
        source = {1.0: make_box(1.0)}
        track = Track(track_id="1", boxes=source)
        source[2.0] = make_box(2.0)
        assert 2.0 not in track.boxes

    def test_key_timestamp_mismatch_rejected(self):
        with pytest.raises(ValueError, match="does not match"):
            Track(track_id="1", boxes={5.0: make_box(6.0)})

    def test_non_box_value_rejected(self):
        with pytest.raises(TypeError, match="Box"):
            Track(track_id="1", boxes={1.0: {"x": 0.0}})

    def test_view_is_read_only(self):
        track = Track(track_id="1")
        with pytest.raises(TypeError):
            track.boxes[1.0] = make_box(1.0)

    def test_view_is_live(self):
        track = Track(track_id="1")
        view = track.boxes
        track.add_box(make_box(1.0))
        assert 1.0 in view


class TestAddBox:
    def test_keyed_by_own_timestamp(self):
        track = Track(track_id="1")
        box = make_box(2.5)
        track.add_box(box)
        assert track.boxes[2.5] is box

    def test_duplicate_timestamp_rejected(self):
        track = Track(track_id="1")
        track.add_box(make_box(1.0))
        with pytest.raises(ValueError, match="already has a box"):
            track.add_box(make_box(1.0))

    def test_non_box_rejected(self):
        with pytest.raises(TypeError, match="Box"):
            Track(track_id="1").add_box("not a box")

    def test_len_tracks_additions(self):
        track = Track(track_id="1")
        for i in range(3):
            track.add_box(make_box(float(i)))
        assert len(track) == 3


class TestMeanLwh:
    def test_averages_over_boxes(self):
        track = Track(track_id="1")
        track.add_box(make_box(1.0, lwh=(4.0, 2.0, 1.0)))
        track.add_box(make_box(2.0, lwh=(6.0, 1.0, 2.0)))
        assert track.mean_lwh() == pytest.approx((5.0, 1.5, 1.5))

    def test_empty_track_raises(self):
        with pytest.raises(ValueError, match="no boxes"):
            Track(track_id="1").mean_lwh()


class TestMeanScore:
    def test_averages_over_boxes(self):
        track = Track(track_id="1")
        track.add_box(make_box(1.0, score=0.4))
        track.add_box(make_box(2.0, score=0.8))
        assert track.mean_score() == pytest.approx(0.6)

    def test_empty_track_raises(self):
        with pytest.raises(ValueError, match="no boxes"):
            Track(track_id="1").mean_score()


class TestSample:
    def test_returns_mean_score(self):
        track = Track(track_id="1")
        track.add_box(make_box(1.0, score=0.4))
        track.add_box(make_box(2.0, score=0.8))
        traj = make_trajectory()
        for t in (1.0, 2.0):
            T_b_i = Transformation()
            traj.add_knot(
                time=Time(secs=t),
                T_k0=SE3StateVar(T_b_i),
                w_0k_ink=VSpaceStateVar(np.zeros((6, 1))),
            )
        track.trajectory = traj
        box = track.sample(1.5)
        assert box.score == pytest.approx(0.6)


class TestMergedFrom:
    def test_defaults_to_none(self):
        assert Track(track_id="1").merged_from is None

    def test_accepts_tuple(self):
        track = Track(track_id="1", merged_from=("a", "b"))
        assert track.merged_from == ("a", "b")

    def test_clearable_with_none(self):
        track = Track(track_id="1", merged_from=("a", "b"))
        track.merged_from = None
        assert track.merged_from is None

    def test_coerces_list_to_tuple(self):
        track = Track(track_id="1", merged_from=["a", "b"])
        assert track.merged_from == ("a", "b")

    def test_single_id_rejected(self):
        with pytest.raises(ValueError, match="merged_from"):
            Track(track_id="1", merged_from=("a",))


class TestTrajectory:
    def test_pysteam_trajectory_accepted(self):
        track = Track(track_id="1")
        track.trajectory = make_trajectory()
        assert track.trajectory is not None

    def test_clearable_with_none(self):
        track = Track(track_id="1", trajectory=make_trajectory())
        track.trajectory = None
        assert track.trajectory is None

    @pytest.mark.parametrize("bad", [42, "traj", object()])
    def test_non_trajectory_rejected(self, bad):
        with pytest.raises(TypeError, match="trajectory"):
            Track(track_id="1", trajectory=bad)


class TestRepr:
    def test_repr_quotes_id_and_counts_boxes(self):
        track = Track(track_id="4001")
        track.add_box(make_box(1.0))
        assert repr(track) == "Track(track_id='4001', num_boxes=1, has_trajectory=False)"
