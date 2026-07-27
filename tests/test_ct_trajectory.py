import numpy as np
import pytest
from pylgmath import se3op, so3op

from ct_track import Box, Track
from ct_track.ct_trajectory import _disambiguated_states, _wrap


def make_pose(yaw, xyz=(0.0, 0.0, 0.0)):
    pose = np.eye(4)
    pose[:3, :3] = so3op.vec2rot(np.array([0.0, 0.0, yaw]).reshape(3, 1))
    pose[:3, 3] = xyz
    return pose


def make_box(timestamp, yaw, velocity=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), xyz=(0.0, 0.0, 0.0)):
    return Box(
        timestamp=timestamp,
        pose=make_pose(yaw, xyz),
        velocity=np.array(velocity, dtype=float),
        lwh=(4.5, 1.8, 1.6),
        score=0.9,
    )


def yaw_of(pose):
    return float(se3op.tran2vec(pose)[5, 0])


class TestVelocityFlipConsistency:
    """A box whose heading gets flipped by pi must also have its body-frame
    velocity flipped, or the pose and velocity measurements handed to the
    optimizer contradict each other (this made optimized tracks collapse to
    near-zero net motion)."""

    def test_flipped_pose_negates_body_velocity(self):
        track = Track(track_id="1")
        track.add_box(make_box(0.0, yaw=0.0, velocity=(1.0, 0.0, 0, 0, 0, 0)))
        track.add_box(make_box(1.0, yaw=np.pi, velocity=(1.0, 0.0, 0, 0, 0, 0)))

        states = list(_disambiguated_states(track))
        assert len(states) == 2

        # both boxes should land on the same heading branch (~0, not ~pi)
        for _, pose, _ in states:
            assert abs(_wrap(yaw_of(pose))) < 0.1

        _, _, vel0 = states[0]
        _, _, vel1 = states[1]
        assert vel0[0, 0] == pytest.approx(1.0)
        # box 1's raw pose was flipped by pi to match box 0's branch, so its
        # body-frame velocity must flip sign too
        assert vel1[0, 0] == pytest.approx(-1.0)


class TestGlobalReferenceDirection:
    """The +/- pi heading ambiguity is a per-frame fit artifact, not
    something a rigid object's true heading can discontinuously do. It
    should be resolved with one reference direction for the whole track
    rather than switching branches mid-track to follow local noise."""

    def test_minority_run_is_folded_to_match_track_majority(self):
        # 6 boxes near yaw=0, then a sustained 4-box run near yaw=pi (e.g. a
        # detector artifact on an object that never actually turns).
        track = Track(track_id="1")
        yaws = [
            0.02, -0.01, 0.03, 0.0, -0.02, 0.01,
            np.pi - 0.02, np.pi + 0.01, -np.pi + 0.02, np.pi - 0.01,
        ]
        for i, yaw in enumerate(yaws):
            track.add_box(make_box(float(i), yaw=yaw, velocity=(1.0, 0, 0, 0, 0, 0)))

        states = list(_disambiguated_states(track))
        disambiguated_yaws = [_wrap(yaw_of(pose)) for _, pose, _ in states]

        # every box lands on the same branch: no two resulting yaws are
        # anywhere near pi apart, even though the raw data flips mid-track
        spread = max(disambiguated_yaws) - min(disambiguated_yaws)
        assert spread < np.pi / 2

    def test_gradual_real_turn_is_left_alone(self):
        track = Track(track_id="1")
        yaws = np.radians([0, 5, 10, 15, 20])  # a real, gradual turn
        for i, yaw in enumerate(yaws):
            track.add_box(make_box(float(i), yaw=yaw))

        states = list(_disambiguated_states(track))
        got = [yaw_of(pose) for _, pose, _ in states]
        assert got == pytest.approx(list(yaws), abs=1e-9)
