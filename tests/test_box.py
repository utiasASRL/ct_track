import numpy as np
import pytest

from ct_track import Box


def make_box(**overrides):
    kwargs = dict(
        timestamp=1733331289.4375,
        pose=np.eye(4),
        velocity=np.zeros(6),
        lwh=(4.5, 1.8, 1.6),
        score=0.9,
    )
    kwargs.update(overrides)
    return Box(**kwargs)


class TestConstruction:
    def test_valid_box(self):
        box = make_box()
        assert box.timestamp == 1733331289.4375
        assert box.pose.shape == (4, 4)
        assert box.velocity.shape == (6, 1)
        assert box.lwh == (4.5, 1.8, 1.6)
        assert box.score == 0.9

    def test_all_fields_required(self):
        with pytest.raises(TypeError):
            Box(timestamp=0.0, pose=np.eye(4), velocity=np.zeros(6), lwh=(1, 1, 1))

    def test_accepts_plain_lists(self):
        box = make_box(
            pose=np.eye(4).tolist(),
            velocity=[0.0] * 6,
            lwh=[4.5, 1.8, 1.6],
        )
        assert isinstance(box.pose, np.ndarray)
        assert isinstance(box.velocity, np.ndarray)
        assert box.lwh == (4.5, 1.8, 1.6)

    def test_velocity_column_vector_accepted(self):
        box = make_box(velocity=np.ones((6, 1)))
        assert box.velocity.shape == (6, 1)

    def test_flat_velocity_normalized_to_column(self):
        box = make_box(velocity=np.arange(6.0))
        assert box.velocity.shape == (6, 1)
        assert np.array_equal(box.velocity[:, 0], np.arange(6.0))


class TestValidation:
    @pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), -float("inf")])
    def test_bad_timestamp(self, timestamp):
        with pytest.raises(ValueError, match="timestamp"):
            make_box(timestamp=timestamp)

    def test_pose_wrong_shape(self):
        with pytest.raises(ValueError, match="4x4"):
            make_box(pose=np.eye(3))

    def test_pose_non_finite(self):
        pose = np.eye(4)
        pose[0, 3] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            make_box(pose=pose)

    def test_pose_bad_bottom_row(self):
        pose = np.eye(4)
        pose[3, 0] = 0.1
        with pytest.raises(ValueError, match="bottom row"):
            make_box(pose=pose)

    def test_pose_scaled_rotation_rejected(self):
        with pytest.raises(ValueError, match="rotation"):
            make_box(pose=np.diag([2.0, 1.0, 1.0, 1.0]))

    def test_pose_reflection_rejected(self):
        # Orthonormal but det = -1, so not a rotation
        with pytest.raises(ValueError, match="rotation"):
            make_box(pose=np.diag([-1.0, 1.0, 1.0, 1.0]))

    @pytest.mark.parametrize("shape", [(5,), (7,), (2, 3), (1, 6), (6, 2)])
    def test_velocity_wrong_shape(self, shape):
        with pytest.raises(ValueError, match="velocity"):
            make_box(velocity=np.zeros(shape))

    def test_velocity_non_finite(self):
        with pytest.raises(ValueError, match="non-finite"):
            make_box(velocity=[0, 0, np.inf, 0, 0, 0])

    @pytest.mark.parametrize("lwh", [(1.0, 1.0), (1.0, 1.0, 1.0, 1.0)])
    def test_lwh_wrong_length(self, lwh):
        with pytest.raises(ValueError, match="3 elements"):
            make_box(lwh=lwh)

    @pytest.mark.parametrize("lwh", [(0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, float("nan"))])
    def test_lwh_non_positive(self, lwh):
        with pytest.raises(ValueError, match="positive finite"):
            make_box(lwh=lwh)

    @pytest.mark.parametrize("score", [-0.1, 1.1, float("nan")])
    def test_bad_score(self, score):
        with pytest.raises(ValueError, match="score"):
            make_box(score=score)


class TestSetters:
    def test_valid_reassignment(self):
        box = make_box()
        box.score = 0.5
        assert box.score == 0.5
        box.lwh = (5.0, 2.0, 1.8)
        assert box.lwh == (5.0, 2.0, 1.8)

    def test_invalid_reassignment_rejected(self):
        box = make_box()
        with pytest.raises(ValueError):
            box.score = 1.5
        with pytest.raises(ValueError):
            box.pose = np.zeros((4, 4))
        # object keeps its previous valid state
        assert box.score == 0.9
        assert np.array_equal(box.pose, np.eye(4))


class TestImmutability:
    def test_pose_readonly_in_place(self):
        box = make_box()
        with pytest.raises(ValueError):
            box.pose[0, 3] = 99.0

    def test_velocity_readonly_in_place(self):
        box = make_box()
        with pytest.raises(ValueError):
            box.velocity[0, 0] = 99.0

    def test_stored_arrays_are_copies(self):
        pose = np.eye(4)
        box = make_box(pose=pose)
        pose[0, 3] = 1.0  # caller's array stays writable and detached
        assert box.pose[0, 3] == 0.0
