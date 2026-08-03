import numpy as np
import pytest
from pylgmath import Transformation, se3op, so3op
from pysteam.evaluable.se3 import SE3StateVar
from pysteam.evaluable.vspace import VSpaceStateVar
from pysteam.trajectory import Time
from pysteam.trajectory.const_vel import Interface as TrajectoryInterface

from ct_track import Box, Track, TrackSet
from ct_track.ct_trajectory import (
    _box_distance,
    _disambiguated_states,
    drop_low_scores,
    _merge_pair,
    _ordered_pair,
    _tracks_mergeable,
    _wrap,
    load_config,
    merge_all_tracks,
    merge_track,
    optimize_track,
)


def make_pose(yaw, xyz=(0.0, 0.0, 0.0)):
    pose = np.eye(4)
    pose[:3, :3] = so3op.vec2rot(np.array([0.0, 0.0, yaw]).reshape(3, 1))
    pose[:3, 3] = xyz
    return pose


def make_box(timestamp, yaw, velocity=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), xyz=(0.0, 0.0, 0.0), score=0.9):
    return Box(
        timestamp=timestamp,
        pose=make_pose(yaw, xyz),
        velocity=np.array(velocity, dtype=float),
        lwh=(4.5, 1.8, 1.6),
        score=score,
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


class TestSequentialDisambiguation:
    """The +/- pi heading ambiguity is a per-frame fit artifact, not
    something a rigid object's true heading can discontinuously do between
    consecutive (close in time) frames. Each frame is resolved against its
    *previous* frame's already-resolved heading (not one fixed reference for
    the whole track), so this correctly handles both a sustained flip-run
    artifact and a genuine turn exceeding 90 degrees from the track's
    overall majority heading -- a fixed whole-track reference can't tell
    those apart and incorrectly folds the far side of a large turn back."""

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

    def test_large_turn_past_90_degrees_stays_smooth(self):
        # A genuine turn sweeping past 90 degrees from the track's overall
        # majority heading (most samples sit near 25 degrees, like a car
        # turning a corner then driving straight) -- a fixed whole-track
        # reference would fold the far side of this turn back, producing a
        # ~180 degree jump right at the sharpest part of the turn.
        track = Track(track_id="1")
        yaws = np.radians([165, 165, 165, 148, 112, 65, 27, 25, 26, 28, 27, 26])
        for i, yaw in enumerate(yaws):
            track.add_box(make_box(float(i), yaw=yaw))

        states = list(_disambiguated_states(track))
        got = np.array([_wrap(yaw_of(pose)) for _, pose, _ in states])

        # matches the raw turn exactly: no frame needed flipping
        assert got == pytest.approx(yaws, abs=1e-9)
        # and no frame-to-frame jump is anywhere near a pi-flip artifact
        jumps = np.abs(_wrap(np.diff(got)))
        assert jumps.max() < np.pi / 2

    def test_brief_near_90_degree_bad_fit_doesnt_cause_lasting_flip(self):
        # Regression test for a real track (id 2232 in a Boreas sequence): a
        # short run of raw yaws that are ~90 degrees off from the track's
        # true heading -- a bad box fit, not the usual +/- pi ambiguity --
        # sits at a near coin-flip distance from *either* candidate relative
        # to the single preceding frame. A naive "compare only to the last
        # resolved frame" scheme can guess the wrong branch there and then
        # never recover, since every later frame only ever compares against
        # the (now permanently wrong) frame right before it -- producing a
        # lasting ~180 degree heading flip for the rest of the track instead
        # of a brief, local blip.
        track = Track(track_id="1")
        # Many frames on the true branch (~150 degrees), then 3 bad frames
        # ~90 degrees off (~-118), then many more frames back on the true
        # branch's other raw representation (~-28, i.e. 150 - 180) -- the
        # exact pattern observed in the real track's raw detections.
        yaws_deg = (
            [154.9, 154.1, 153.7, 156.0, 154.7, 153.6, 151.8, 151.7, 151.2, 151.3]
            + [-118.3, -118.3, -118.3]
            + [-27.8, -27.8, -27.8, -27.8, -27.8, -27.8, -27.8, -27.8, -27.8, -27.8]
        )
        for i, yaw_d in enumerate(yaws_deg):
            track.add_box(make_box(float(i), yaw=np.radians(yaw_d)))

        states = list(_disambiguated_states(track))
        got_deg = np.degrees([_wrap(yaw_of(pose)) for _, pose, _ in states])

        # every frame outside the 3-frame bad-fit run lands on the same
        # branch -- no lasting flip carried past the bad frames
        before, after = got_deg[:10], got_deg[13:]
        assert np.ptp(np.concatenate([before, after])) < 30
        # the bad frames themselves are a local blip, not a match for either
        # neighboring branch
        assert np.all(np.abs(got_deg[10:13] - before[-1]) > 30)


def make_straight_line_track(track_id, start_t, start_x, speed=1.0, duration=1.0):
    """A track moving at constant `speed` along world x, with a matching
    hand-built constant-velocity trajectory (no solver involved) so
    Track.sample() extrapolates predictably in tests."""
    end_t = start_t + duration
    end_x = start_x + speed * duration

    track = Track(track_id=track_id)
    track.add_box(make_box(start_t, yaw=0.0, velocity=(speed, 0, 0, 0, 0, 0), xyz=(start_x, 0, 0)))
    track.add_box(make_box(end_t, yaw=0.0, velocity=(speed, 0, 0, 0, 0, 0), xyz=(end_x, 0, 0)))

    traj = TrajectoryInterface(qcd=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
    for t, x in ((start_t, start_x), (end_t, end_x)):
        T_i_b = make_pose(0.0, xyz=(x, 0, 0))
        T_b_i = Transformation(T_ba=T_i_b).inverse()
        traj.add_knot(
            time=Time(secs=t),
            T_k0=SE3StateVar(T_b_i),
            w_0k_ink=VSpaceStateVar(np.array([-speed, 0, 0, 0, 0, 0]).reshape(6, 1)),
        )
    track.trajectory = traj
    return track


class TestBoxDistance:
    def test_identical_boxes_zero_distance(self):
        box = make_box(0.0, yaw=0.1, velocity=(2.0, 0, 0, 0, 0, 0), xyz=(1, 2, 0))
        position, yaw, velocity = _box_distance(box, box)
        assert position == pytest.approx(0.0)
        assert yaw == pytest.approx(0.0)
        assert velocity == pytest.approx(0.0)

    def test_position_yaw_and_velocity_differences(self):
        box_a = make_box(0.0, yaw=0.0, velocity=(1.0, 0, 0, 0, 0, 0), xyz=(0, 0, 0))
        box_b = make_box(0.0, yaw=0.2, velocity=(3.0, 0, 0, 0, 0, 0), xyz=(3, 4, 0))
        position, yaw, velocity = _box_distance(box_a, box_b)
        assert position == pytest.approx(5.0)
        assert yaw == pytest.approx(0.2)
        assert velocity == pytest.approx(2.0)

    def test_yaw_distance_wraps(self):
        box_a = make_box(0.0, yaw=np.pi - 0.05, velocity=(0, 0, 0, 0, 0, 0))
        box_b = make_box(0.0, yaw=-np.pi + 0.05, velocity=(0, 0, 0, 0, 0, 0))
        _, yaw, _ = _box_distance(box_a, box_b)
        assert yaw == pytest.approx(0.1)


class TestOrderedPair:
    def test_non_overlapping_returns_earlier_later(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        b = make_straight_line_track("b", start_t=2.0, start_x=2.0)
        assert _ordered_pair(a, b) == (a, b)
        assert _ordered_pair(b, a) == (a, b)

    def test_overlapping_returns_none(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0, duration=2.0)
        b = make_straight_line_track("b", start_t=1.0, start_x=1.0, duration=2.0)
        assert _ordered_pair(a, b) is None

    def test_shared_boundary_timestamp_counts_as_adjacent(self):
        # a ends and b starts at the exact same timestamp (e.g. an id switch
        # within one frame) -- adjacent, not overlapping; _merge_pair resolves
        # the one shared timestamp by keeping the earlier track's box.
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0, duration=1.0)
        b = make_straight_line_track("b", start_t=1.0, start_x=1.0, duration=1.0)
        assert _ordered_pair(a, b) == (a, b)
        assert _ordered_pair(b, a) == (a, b)


class TestTracksMergeable:
    def test_consistent_continuation_is_mergeable(self):
        # a: x=0->1 over t=0->1 at 1 m/s; b continues from x=1.5 at t=1.5,
        # consistent with the same constant-velocity motion.
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        b = make_straight_line_track("b", start_t=1.5, start_x=1.5)
        config = load_config()
        assert _tracks_mergeable(a, b, config)
        assert _tracks_mergeable(b, a, config)

    def test_position_jump_is_not_mergeable(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        b = make_straight_line_track("b", start_t=1.5, start_x=50.0)
        config = load_config()
        assert not _tracks_mergeable(a, b, config)

    def test_large_time_gap_is_not_mergeable(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        b = make_straight_line_track("b", start_t=10.0, start_x=10.0)
        config = load_config()
        assert not _tracks_mergeable(a, b, config)

    def test_missing_trajectory_is_not_mergeable(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        b = make_straight_line_track("b", start_t=1.5, start_x=1.5)
        b.trajectory = None
        config = load_config()
        assert not _tracks_mergeable(a, b, config)


class TestMergeTrack:
    def test_merges_closest_candidate(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        b = make_straight_line_track("b", start_t=1.5, start_x=1.5)
        far = make_straight_line_track("far", start_t=50.0, start_x=50.0)
        track_set = TrackSet()
        track_set.add_track(a)
        track_set.add_track(b)
        track_set.add_track(far)

        merged = merge_track(a, track_set)
        assert merged.track_id == "a"
        assert merged.merged_from == ("a", "b")
        assert set(merged.boxes) == set(a.boxes) | set(b.boxes)

    def test_no_candidate_returns_original(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        far = make_straight_line_track("far", start_t=50.0, start_x=50.0)
        track_set = TrackSet()
        track_set.add_track(a)
        track_set.add_track(far)

        assert merge_track(a, track_set) is a

    def test_shared_boundary_timestamp_is_deduped_not_a_crash(self):
        # a ends and b starts at the exact same timestamp (e.g. an id switch
        # within one frame): merging must not raise on the shared timestamp.
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0, duration=1.0)
        b = make_straight_line_track("b", start_t=1.0, start_x=1.0, duration=1.0)
        track_set = TrackSet()
        track_set.add_track(a)
        track_set.add_track(b)

        merged = merge_track(a, track_set)
        assert set(merged.boxes) == {0.0, 1.0, 2.0}


class TestOptimizeTrack:
    def test_boxes_get_mean_score_not_one(self):
        track = Track(track_id="1")
        track.add_box(make_box(0.0, yaw=0.0, velocity=(1.0, 0, 0, 0, 0, 0), xyz=(0, 0, 0), score=0.2))
        track.add_box(make_box(1.0, yaw=0.0, velocity=(1.0, 0, 0, 0, 0, 0), xyz=(1, 0, 0), score=0.6))

        opt_track = optimize_track(track, load_config())

        assert opt_track.mean_score() == pytest.approx(0.4)
        for box in opt_track.boxes.values():
            assert box.score == pytest.approx(0.4)


class TestMergeAllTracks:
    def test_chain_of_fragments_merges_into_one(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        b = make_straight_line_track("b", start_t=1.5, start_x=1.5)
        c = make_straight_line_track("c", start_t=3.0, start_x=3.0)
        track_set = TrackSet()
        for track in (a, b, c):
            track_set.add_track(track)

        result = merge_all_tracks(track_set)
        assert len(result) == 1
        (merged,) = result.tracks.values()
        assert set(merged.boxes) == set(a.boxes) | set(b.boxes) | set(c.boxes)
        # id stays a plain (lowest) input id, not a stitched-together string;
        # the full lineage still lives in merged_from for tools that need it
        assert merged.track_id == "a"
        assert set(merged.merged_from) == {"a", "b", "c"}

    def test_unrelated_tracks_stay_separate(self):
        a = make_straight_line_track("a", start_t=0.0, start_x=0.0)
        far = make_straight_line_track("far", start_t=50.0, start_x=50.0)
        track_set = TrackSet()
        track_set.add_track(a)
        track_set.add_track(far)

        result = merge_all_tracks(track_set)
        assert set(result.tracks) == {"a", "far"}


def make_fit_track(track_id, n_boxes=12, score=0.5, jitter=0.0, speed=1.0,
                   start_t=0.0, start_x=0.0, seed=0):
    """A constant-velocity track, optionally with position noise on each box.

    `jitter` is the standard deviation [m] of independent noise added to every
    box's x/y. It is what score refinement reacts to: with no jitter the boxes
    sit almost exactly on the trajectory the solver fits them, and with a lot
    of it they do not.
    """
    rng = np.random.default_rng(seed)
    track = Track(track_id=track_id)
    for i in range(n_boxes):
        t = start_t + i
        xyz = (start_x + speed * i + jitter * rng.standard_normal(),
               jitter * rng.standard_normal(), 0.0)
        track.add_box(make_box(t, yaw=0.0, velocity=(speed, 0, 0, 0, 0, 0),
                               xyz=xyz, score=score))
    return track


class TestScoreRefinement:
    """refine_score adjusts a track's score by how well its boxes fit the
    trajectory solved for them (see ct_trajectory._refined_score)."""

    def test_absent_config_block_keeps_previous_behaviour(self):
        config = load_config()
        del config["refine_score"]
        opt_track = optimize_track(make_fit_track("1", score=0.5), config)
        assert opt_track.mean_score() == pytest.approx(0.5)

    def test_disabled_keeps_input_score(self):
        config = load_config()
        config["refine_score"]["enabled"] = False
        opt_track = optimize_track(make_fit_track("1", score=0.5), config)
        assert opt_track.mean_score() == pytest.approx(0.5)

    def test_refine_score_argument_overrides_an_enabled_config(self):
        config = load_config()
        config["refine_score"]["enabled"] = True
        opt_track = optimize_track(make_fit_track("1", score=0.5), config, refine_score=False)
        assert opt_track.mean_score() == pytest.approx(0.5)

    def test_track_shorter_than_min_boxes_keeps_input_score(self):
        config = load_config()
        min_boxes = config["refine_score"]["min_boxes"]
        short = optimize_track(make_fit_track("1", n_boxes=min_boxes - 1, score=0.5), config)
        long = optimize_track(make_fit_track("2", n_boxes=min_boxes, score=0.5), config)
        assert short.mean_score() == pytest.approx(0.5)
        assert long.mean_score() != pytest.approx(0.5)

    def test_well_fit_track_is_promoted(self):
        # Boxes exactly on a constant-velocity line fit better than pose_noise
        # declares, which is evidence for the track.
        opt_track = optimize_track(make_fit_track("1", jitter=0.0, score=0.5), load_config())
        assert opt_track.mean_score() > 0.5

    def test_poorly_fit_track_is_demoted(self):
        # Boxes scattered well beyond the declared measurement noise.
        opt_track = optimize_track(make_fit_track("1", jitter=2.0, score=0.5), load_config())
        assert opt_track.mean_score() < 0.5

    def test_a_better_fit_scores_higher_than_a_worse_one(self):
        config = load_config()
        clean = optimize_track(make_fit_track("1", jitter=0.0, score=0.5), config)
        noisy = optimize_track(make_fit_track("2", jitter=1.0, score=0.5), config)
        assert clean.mean_score() > noisy.mean_score()

    def test_score_stays_in_the_unit_interval(self):
        config = load_config()
        for score in (0.0, 1.0):
            for jitter in (0.0, 5.0):
                opt_track = optimize_track(
                    make_fit_track("1", jitter=jitter, score=score), config)
                assert 0.0 <= opt_track.mean_score() <= 1.0

    def test_every_box_carries_the_same_refined_score(self):
        opt_track = optimize_track(make_fit_track("1", jitter=0.5), load_config())
        scores = {box.score for box in opt_track.boxes.values()}
        assert len(scores) == 1

    def test_refinement_does_not_move_boxes(self):
        # Refinement only reads the fit, so the geometry must be untouched.
        config = load_config()
        off = dict(config, refine_score=dict(config["refine_score"], enabled=False))
        track = make_fit_track("1", jitter=0.5)
        refined = optimize_track(track, config)
        plain = optimize_track(track, off)

        assert set(refined.boxes) == set(plain.boxes)
        for t, box in refined.boxes.items():
            assert np.array_equal(box.pose, plain.boxes[t].pose)
            assert np.array_equal(box.velocity, plain.boxes[t].velocity)

    def test_merging_does_not_reapply_refinement(self):
        # _merge_pair's input boxes were already refined against their own
        # fits; the merged track must inherit their box-count-weighted mean
        # rather than pick up a second adjustment.
        config = load_config()
        a = optimize_track(make_fit_track("a", n_boxes=12, jitter=0.3, seed=1), config)
        b = optimize_track(make_fit_track("b", n_boxes=12, jitter=0.3, seed=2,
                                          start_t=20.0, start_x=20.0), config)
        merged = _merge_pair(a, b, config)

        expected = (a.mean_score() * len(a) + b.mean_score() * len(b)) / (len(a) + len(b))
        assert merged.mean_score() == pytest.approx(expected)


class TestDropLowScores:
    """The final cut, applied once refinement has settled every score."""

    def test_keeps_only_tracks_at_or_above_the_cutoff(self):
        track_set = TrackSet()
        for name, score in (("low", 0.4), ("edge", 0.8), ("high", 0.95)):
            track = Track(track_id=name)
            track.add_box(make_box(0.0, yaw=0.0, score=score))
            track_set.add_track(track)

        assert set(drop_low_scores(track_set, 0.8).tracks) == {"edge", "high"}

    def test_empty_result_is_allowed(self):
        track_set = TrackSet()
        track = Track(track_id="low")
        track.add_box(make_box(0.0, yaw=0.0, score=0.1))
        track_set.add_track(track)

        assert len(drop_low_scores(track_set, 0.8)) == 0
