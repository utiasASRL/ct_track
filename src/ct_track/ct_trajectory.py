"""Continuous-time trajectory optimization over Track objects."""
import bisect
import os
from collections import deque

import numpy as np
import yaml
from pylgmath import Transformation, se3op, so3op
from pysteam.evaluable import vspace as vspaceev
from pysteam.evaluable.se3 import SE3StateVar, se3_error
from pysteam.evaluable.vspace import VSpaceStateVar
from pysteam.problem import (
    OptimizationProblem,
    StaticNoiseModel,
    L2LossFunc,
    CauchyLossFunc,
    WeightedLeastSquareCostTerm,
)
from pysteam.solver import (
    GaussNewtonSolver,
    DoglegGaussNewtonSolver,
    LevMarqGaussNewtonSolver,
)
from pysteam.trajectory import Time
from pysteam.trajectory.const_vel import Interface as TrajectoryInterface

from .data_types import Box, Track, TrackSet

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "optimization.yaml")

SOLVERS = {
    "gauss_newton": GaussNewtonSolver,
    "dogleg": DoglegGaussNewtonSolver,
    "lev_marq": LevMarqGaussNewtonSolver,
}

# Rotation by pi about the box z-axis, used to flip an ambiguous heading.
_ROT_Z_PI = np.diag([-1.0, -1.0, 1.0, 1.0])


def load_config(path=DEFAULT_CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def optimize_all_tracks(track_set, config=None):
    """Return a TrackSet holding every input track plus its optimized copy."""
    if config is None:
        config = load_config()
    result = TrackSet()
    for track in track_set.tracks.values():
        result.add_track(track)
        result.add_track(optimize_track(track, config))
    return result


def drop_low_scores(track_set, min_score):
    """Return a TrackSet without the tracks scoring below min_score."""
    result = TrackSet()
    for track in track_set.tracks.values():
        if track.mean_score() >= min_score:
            result.add_track(track)
    return result


def _wrap(angle):
    """Wrap an angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


_DISAMBIGUATION_REF_GAIN = 0.5


def _disambiguated_states(track):
    """Yield (timestamp, T_i_b, velocity) per box, with +/- pi heading
    ambiguity resolved sequentially against a slowly-adapting reference
    heading.

    A box's yaw is only known up to +/- pi (a rectangular box fit is
    symmetric under a pi rotation about its own z-axis) -- a per-frame
    fitting artifact, not something the tracked object actually does: a
    rigid body's true heading can't discontinuously flip by pi between
    consecutive (close in time) frames. So each frame's two candidates (its
    raw yaw, or that yaw + pi) are resolved by keeping whichever lands
    closer to a reference heading, which then adapts halfway towards that
    resolved value (an exponential moving average) -- the first frame has no
    reference, so it's kept as-is and seeds the reference. This also
    correctly tracks a genuine large turn (which a single fixed reference for
    the whole track cannot: once the turn exceeds ~90 degrees from that
    reference, folding against it would incorrectly snap the far side of the
    turn back, creating a fake jump at the point of sharpest turning) -- a
    real turn keeps moving further away frame after frame, dragging the
    adapting reference along with it just as fast as the turn itself.

    The reference adapts instead of snapping straight to the last resolved
    frame (as a naive sequential comparison would) because a raw yaw that's a
    fitting artifact isn't always cleanly ~pi off from the truth --
    occasionally it's closer to ~pi/2 off (a bad box fit, not just a
    symmetric-box ambiguity), which is a near coin-flip against a single
    previous frame. A reference that snaps fully to whatever a single frame
    resolved to lets one such coin-flip frame drag the reference onto the
    wrong branch, which then permanently drags every later frame onto that
    wrong branch too, since each one only ever compares against that (now
    wrong) reference. A reference that only adapts halfway per frame needs
    several consecutive frames pulling the same direction before it crosses
    onto a new branch, so an isolated bad frame or two is absorbed as a local
    blip instead of contaminating everything downstream.
    """
    boxes = sorted(track.boxes.values(), key=lambda b: b.timestamp)
    if not boxes:
        return

    poses = [np.array(box.pose) for box in boxes]
    yaws = [float(se3op.tran2vec(pose)[5, 0]) for pose in poses]

    ref = yaws[0]
    resolved_yaws = [yaws[0]]
    for yaw in yaws[1:]:
        flipped = yaw + np.pi
        resolved = yaw if abs(_wrap(yaw - ref)) <= abs(_wrap(flipped - ref)) else flipped
        resolved_yaws.append(resolved)
        ref = ref + _DISAMBIGUATION_REF_GAIN * _wrap(resolved - ref)

    for box, pose, yaw, resolved_yaw in zip(boxes, poses, yaws, resolved_yaws):
        velocity = np.array(box.velocity)
        if abs(_wrap(resolved_yaw - yaw)) > 1e-9:
            pose = pose @ _ROT_Z_PI
            # Flipping the heading by pi flips the body x/y axes, so the
            # body-frame velocity must flip sign to stay consistent with pose.
            velocity = -velocity
        yield box.timestamp, pose, velocity


def _shift_pose(pose, offset):
    """Return a copy of a 4x4 pose with offset added to its translation."""
    shifted = np.array(pose, dtype=float)
    shifted[:3, 3] += offset
    return shifted


def _refined_score(track, smoothed_poses, config):
    """Refine a track's detection score by how well its boxes fit its smoothed
    trajectory.

    A real rigid object moves smoothly, so its boxes sit close to the smoothed
    trajectory; clutter and badly localized boxes do not. Each residual becomes
    a z-score against the pose measurement noise, goes through the solver's own
    Cauchy penalty, and is compared against `break_even`, so fitting better
    than the noise model expects raises the score and fitting worse lowers it:

        e^2 = (dxy / sigma_xy)^2 + (dyaw / sigma_yaw)^2
        L   = log(1 + e^2 / cauchy_k^2)
        logit(score_i) = logit(score) + weight * (L_break_even - L_i)

    Log-odds keeps the result inside (0, 1) and scales the adjustment by the
    room the score has left. dyaw is folded modulo pi since a box is symmetric
    under a pi rotation about its own z-axis. Returns one score for the whole
    track, the mean of its per-box refined scores.
    """
    settings = config.get("refine_score") or {}
    score = track.mean_score()
    if not settings.get("enabled", False) or len(smoothed_poses) < settings["min_boxes"]:
        return score

    sigma_xy = np.sqrt(config["pose_noise"][0])
    sigma_yaw = np.sqrt(config["pose_noise"][5])
    k_squared = config["cauchy_k"] ** 2

    penalties = []
    for t, T_i_b_smooth in smoothed_poses.items():
        T_i_b_meas = track.boxes[t].pose
        dxy = float(np.linalg.norm(T_i_b_meas[:2, 3] - T_i_b_smooth[:2, 3]))
        # Yaw between the two boxes on SO(3); rot2vec needs no wrapping.
        # Folded modulo pi, since a box rotated by pi is the same box.
        C_meas_smooth = T_i_b_meas[:3, :3].transpose() @ T_i_b_smooth[:3, :3]
        dyaw = abs(float(so3op.rot2vec(C_meas_smooth)[2, 0]))
        dyaw = min(dyaw, np.pi - dyaw)
        penalties.append(
            np.log(1.0 + ((dxy / sigma_xy) ** 2 + (dyaw / sigma_yaw) ** 2) / k_squared)
        )

    break_even = np.log(1.0 + settings["break_even"] / k_squared)
    # Clamped only to keep logit finite at a score of exactly 0 or 1.
    clamped = min(max(score, 1e-4), 1.0 - 1e-4)
    logit = np.log(clamped / (1.0 - clamped))
    adjusted = logit + settings["weight"] * (break_even - np.asarray(penalties))
    return float(np.mean(1.0 / (1.0 + np.exp(-adjusted))))


def optimize_track(track, config=None, refine_score=True):
    """Optimize one track; returns a new '<id>_opt' Track with its trajectory.

    refine_score: whether the smoothed trajectory may adjust the output score (see
    _refined_score); has no effect unless refine_score.enabled is set. Pass
    False during the optimize trajectory after merging tracks so that
    adjustment is not applied to them a second time.
    """
    if config is None:
        config = load_config()

    disambiguated = list(_disambiguated_states(track))

    # SE3StateVar perturbs with a LEFT (global-frame) Lie update
    # (exp(xi) @ T), which is numerically ill-conditioned when a pose's
    # translation is far from the origin: a tiny rotational perturbation
    # gets amplified by that lever arm into a huge translation error. Boxes
    # here carry large absolute coordinates (Boreas ENU-ish, ~1e4-1e5 m), so
    # this could send short/weakly-constrained tracks to a wildly wrong (but
    # still low-residual) solution. Anchor the problem near the origin for
    # the solve, and shift back when building the output boxes below.
    anchor = np.mean([T_i_b[:3, 3] for _, T_i_b, _ in disambiguated], axis=0)
    disambiguated = [
        (t, _shift_pose(T_i_b, -anchor), velocity) for t, T_i_b, velocity in disambiguated
    ]

    # States are seeded directly at each knot's own measurement; a separate
    # copy of the measurements is kept so they aren't modified by the solver.
    states = []
    states_measurements = []
    for t, T_i_b, velocity in disambiguated:
        T_b_i = Transformation(T_ba=T_i_b).inverse()
        w_ib_inb_state = -velocity
        states.append((t, T_b_i, w_ib_inb_state))
        T_b_i_meas = Transformation(T_ba=T_i_b).inverse()
        w_bi_inb_meas = velocity[:2]
        states_measurements.append((t, T_b_i_meas, w_bi_inb_meas))

    # wrap states with corresponding steam state variables (no copy!)
    state_vars = [
        (t, SE3StateVar(T_b_i), VSpaceStateVar(w_ib_inb)) for t, T_b_i, w_ib_inb in states
    ]

    # construct a trajectory
    qcd = np.array(config["qcd"])  # process noise for constant velocity model
    traj = TrajectoryInterface(qcd=qcd)
    for t, T_b_i, w_ib_inb in state_vars:
        traj.add_knot(time=Time(secs=t), T_k0=T_b_i, w_0k_ink=w_ib_inb)

    # measurements -> cost terms
    vel_noise_model = StaticNoiseModel(np.diag(np.array(config["vel_noise"])))
    pose_noise_model = StaticNoiseModel(np.diag(np.array(config["pose_noise"])))
    loss_func = CauchyLossFunc(config["cauchy_k"])  # robust loss to reduce outlier influence
    cost_terms = []
    for t, T_b_i_meas, w_bi_inb_meas in states_measurements:
        # Add velocity cost
        intp_vel = traj.get_velocity_interpolator(Time(secs=t))
        D = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]])
        error_func = vspaceev.add(VSpaceStateVar(w_bi_inb_meas, locked=True), vspaceev.mmult(intp_vel, D))
        cost_terms.append(WeightedLeastSquareCostTerm(error_func, vel_noise_model, loss_func))

        # Add pose cost term
        intp_pose = traj.get_pose_interpolator(Time(secs=t))
        error_func = se3_error(intp_pose, T_b_i_meas)
        cost_terms.append(WeightedLeastSquareCostTerm(error_func, pose_noise_model, loss_func))

    opt_prob = OptimizationProblem()
    opt_prob.add_state_var(*[v for state_var in state_vars for v in state_var[1:]])
    opt_prob.add_cost_term(*traj.get_prior_cost_terms())
    opt_prob.add_cost_term(*cost_terms)

    solver_cfg = config["solver"]
    solver = SOLVERS[solver_cfg["type"]](
        opt_prob,
        verbose=solver_cfg["verbose"],
        max_iterations=solver_cfg["max_iterations"],
    )
    solver.optimize()

    # Shift the solved knots back to the true absolute frame, undoing the
    # anchor subtracted above -- in place, since SE3StateVar wraps these
    # Transformation objects by reference ("no copy!" above), so this also
    # fixes what a later Track.sample() on `traj` returns, not just the
    # boxes built from `states` below. A uniform translation of every knot
    # doesn't change their *relative* geometry, so this can't disturb
    # anything the solve already converged on -- velocity is a body-frame
    # quantity and needs no adjustment.
    for _, T_b_i, _ in states:
        T_i_b = T_b_i.inverse().matrix()
        T_i_b[:3, 3] += anchor
        T_b_i.assign(T_ba=Transformation(T_ba=T_i_b).inverse().matrix())

    # Build the optimized track from the solved states
    smoothed_poses = {t: T_b_i.inverse().matrix() for t, T_b_i, _ in states}
    score = _refined_score(track, smoothed_poses, config) if refine_score else track.mean_score()

    opt_track = Track(track_id=f"{track.track_id}_opt", trajectory=traj)
    for t, _, w_ib_inb in states:
        w_bi_inb = -w_ib_inb
        opt_track.add_box(Box(
            timestamp=t,
            pose=smoothed_poses[t],
            velocity=w_bi_inb,
            lwh=track.mean_lwh(),
            score=score,
        ))
    return opt_track


def _ordered_pair(track_a, track_b):
    """Return (earlier, later) if the tracks don't temporally overlap, else None.

    Equal boundary timestamps (earlier.end == later.start) count as adjacent,
    not overlapping -- e.g. an id switch within one frame, where the two
    tracks share a box at that exact instant. Since each track's own
    timestamps are already unique, that shared instant is the only timestamp
    that can ever collide between them; _merge_pair resolves it by keeping
    the earlier track's box.
    """
    if track_a.end_timestamp <= track_b.start_timestamp:
        return track_a, track_b
    if track_b.end_timestamp <= track_a.start_timestamp:
        return track_b, track_a
    return None


def _box_distance(box_a, box_b):
    """(position, yaw, forward-velocity) distances between two boxes' poses."""
    position = float(np.linalg.norm(box_a.pose[:3, 3] - box_b.pose[:3, 3]))
    yaw_a = float(se3op.tran2vec(box_a.pose)[5, 0])
    yaw_b = float(se3op.tran2vec(box_b.pose)[5, 0])
    yaw = abs(_wrap(yaw_a - yaw_b))
    velocity = abs(float(box_a.velocity[0, 0]) - float(box_b.velocity[0, 0]))
    return position, yaw, velocity


def _tracks_mergeable(track_a, track_b, config):
    """Whether two tracks are close enough in time and predicted pose to merge.

    Requires both tracks to already be optimized (have a trajectory); a track
    missing one is treated as not mergeable rather than raising, so a
    TrackSet mixing raw and optimized tracks can be passed through as-is.
    """
    ordered = _ordered_pair(track_a, track_b)
    if ordered is None:
        return False
    earlier, later = ordered
    if earlier.trajectory is None or later.trajectory is None:
        return False
    gap = later.start_timestamp - earlier.end_timestamp
    if gap > config["merge"]["max_time_gap"]:
        return False

    t = 0.5 * (earlier.end_timestamp + later.start_timestamp)
    position, yaw, velocity = _box_distance(earlier.sample(t), later.sample(t))
    return (
        position <= config["merge"]["max_position_dist"]
        and yaw <= config["merge"]["max_yaw_dist"]
        and velocity <= config["merge"]["max_velocity_dist"]
    )


def _sort_key(track_id):
    """Sort key for a track_id: numeric ids sort by value, others fall back to string order."""
    return (0, int(track_id)) if track_id.isdigit() else (1, track_id)


def _merge_pair(track_a, track_b, config):
    """Combine two tracks' boxes into one and re-optimize the result.

    If the two tracks share a box at the exact same timestamp (an id switch
    within one frame -- see _ordered_pair), the earlier track's box for that
    timestamp is kept and the later one's is dropped.

    The merged track keeps the lower of the two input ids (rather than
    stitching both together, e.g. "4001+4002") so ids stay clean in the final
    output; the full lineage is instead recorded in merged_from, letting
    tools like visualize_smoothed.py still show a merge's original
    components without the id itself spelling them out.
    """
    earlier, later = _ordered_pair(track_a, track_b)
    merged_id = min(track_a.track_id, track_b.track_id, key=_sort_key)
    components = (track_a.merged_from or (track_a.track_id,)) + (track_b.merged_from or (track_b.track_id,))
    merged = Track(track_id=merged_id)
    for box in earlier.boxes.values():
        merged.add_box(box)
    for box in later.boxes.values():
        if box.timestamp in merged.boxes:
            continue
        merged.add_box(box)
    print(f"Merging tracks {track_a.track_id!r} + {track_b.track_id!r} -> {merged_id!r}; "
          f"re-optimizing ({len(merged)} boxes)...")
    # These boxes are already refined, so the merged track inherits the mean
    # of its fragments' scores rather than a second adjustment.
    optimized = optimize_track(merged, config, refine_score=False)
    optimized.track_id = merged_id  # drop optimize_track's "_opt" suffix
    optimized.merged_from = components
    return optimized


def _best_merge_candidate(track, candidates, config):
    """Closest (smallest time gap) mergeable track in candidates, or None.

    candidates is an iterable of Track; track itself (by identity) is skipped.
    """
    best, best_gap = None, None
    for candidate in candidates:
        if candidate is track or not _tracks_mergeable(track, candidate, config):
            continue
        earlier, later = _ordered_pair(track, candidate)
        gap = later.start_timestamp - earlier.end_timestamp
        if best_gap is None or gap < best_gap:
            best, best_gap = candidate, gap
    return best


_MIN_ID = ""  # track_id is always non-empty, so this sorts before every real id
_MAX_ID = "￿"  # sorts after every realistic track_id


def _windowed_ids(sorted_pairs, lo_ts, hi_ts):
    """track_ids from a [(timestamp, track_id), ...] list (sorted by timestamp)
    with lo_ts <= timestamp <= hi_ts, found by binary search instead of a scan.
    """
    lo = bisect.bisect_left(sorted_pairs, (lo_ts, _MIN_ID))
    hi = bisect.bisect_right(sorted_pairs, (hi_ts, _MAX_ID))
    return (track_id for _, track_id in sorted_pairs[lo:hi])


def _remove_sorted(sorted_pairs, timestamp, track_id):
    """Remove the (timestamp, track_id) entry from a list kept sorted by timestamp."""
    idx = bisect.bisect_left(sorted_pairs, (timestamp, track_id))
    del sorted_pairs[idx]


def _nearby_candidates(track, remaining, starts, ends, max_gap):
    """Tracks in `remaining` close enough in time to `track` to possibly merge with it.

    _tracks_mergeable rejects any pair whose time gap exceeds max_gap
    regardless of pose, so the only tracks worth checking are those starting
    shortly after `track` ends, or ending shortly before `track` starts --
    found via binary search on `starts`/`ends` rather than scanning every
    remaining track.
    """
    later_ids = _windowed_ids(starts, track.end_timestamp, track.end_timestamp + max_gap)
    earlier_ids = _windowed_ids(ends, track.start_timestamp - max_gap, track.start_timestamp)
    seen = set()
    for track_id in later_ids:
        seen.add(track_id)
    for track_id in earlier_ids:
        seen.add(track_id)
    seen.discard(track.track_id)
    return (remaining[track_id] for track_id in seen)


def merge_track(track_to_merge, track_set, config=None):
    """Merge one track with its closest mergeable candidate from track_set.

    Returns a new, re-optimized Track combining the two if a candidate is
    found; otherwise returns track_to_merge unchanged.
    """
    if config is None:
        config = load_config()
    candidate = _best_merge_candidate(track_to_merge, track_set.tracks.values(), config)
    if candidate is None:
        return track_to_merge
    return _merge_pair(track_to_merge, candidate, config)


def merge_all_tracks(track_set, config=None):
    """Repeatedly merge mergeable track fragments in a TrackSet until none remain.

    All input tracks must already be optimized (have a trajectory); see
    optimize_all_tracks. Each merge re-optimizes the combined track, so newly
    formed tracks can go on to merge further in later passes.

    Candidates are narrowed to nearby tracks via _nearby_candidates rather than
    scanning the full remaining set, and only newly merged tracks are
    re-queued for a fresh check (see _best_merge_candidate) instead of
    restarting a full pass after every merge -- both are what keep this
    roughly O(n log n) instead of O(n^3) on large track sets. Since
    _tracks_mergeable is symmetric, a pair only needs one of its two tracks to
    be (re-)queued for the merge to be found; every original track starts in
    the queue, and every merge queues the track it produced, so no mergeable
    pair is ever missed.
    """
    if config is None:
        config = load_config()
    max_gap = config["merge"]["max_time_gap"]
    remaining = dict(track_set.tracks)
    starts = sorted((track.start_timestamp, track.track_id) for track in remaining.values())
    ends = sorted((track.end_timestamp, track.track_id) for track in remaining.values())
    queue = deque(remaining)

    while queue:
        track_id = queue.popleft()
        track = remaining.get(track_id)
        if track is None:
            continue
        candidate = _best_merge_candidate(
            track, _nearby_candidates(track, remaining, starts, ends, max_gap), config
        )
        if candidate is None:
            continue
        for merging in (track, candidate):
            _remove_sorted(starts, merging.start_timestamp, merging.track_id)
            _remove_sorted(ends, merging.end_timestamp, merging.track_id)
        del remaining[track.track_id]
        del remaining[candidate.track_id]
        merged = _merge_pair(track, candidate, config)
        remaining[merged.track_id] = merged
        bisect.insort(starts, (merged.start_timestamp, merged.track_id))
        bisect.insort(ends, (merged.end_timestamp, merged.track_id))
        queue.append(merged.track_id)

    result = TrackSet()
    for track in remaining.values():
        result.add_track(track)
    return result
