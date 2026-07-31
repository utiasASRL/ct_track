"""Continuous-time trajectory optimization over Track objects."""
import os

import numpy as np
import yaml
from pylgmath import Transformation, se3op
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

# Keeps logit() finite for a score of exactly 0 or 1 (see _refined_score).
_SCORE_EPS = 1e-4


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


def _wrap(angle):
    """Wrap an angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _disambiguated_states(track):
    """Yield (timestamp, T_i_b, velocity) per box, with +/- pi heading
    ambiguity resolved sequentially against each previous frame.

    A box's yaw is only known up to +/- pi (a rectangular box fit is
    symmetric under a pi rotation about its own z-axis) -- a per-frame
    fitting artifact, not something the tracked object actually does: a
    rigid body's true heading can't discontinuously flip by pi between
    consecutive (close in time) frames. So each frame's two candidates (its
    raw yaw, or that yaw + pi) are resolved by keeping whichever lands
    closer to the *previous* frame's already-resolved heading -- the first
    frame has no previous frame, so it's kept as-is. This also correctly
    tracks a genuine large turn (which a single fixed reference for the
    whole track cannot: once the turn exceeds ~90 degrees from that
    reference, folding against it would incorrectly snap the far side of
    the turn back, creating a fake jump at the point of sharpest turning).
    """
    boxes = sorted(track.boxes.values(), key=lambda b: b.timestamp)
    if not boxes:
        return

    poses = [np.array(box.pose) for box in boxes]
    yaws = [float(se3op.tran2vec(pose)[5, 0]) for pose in poses]

    resolved_yaws = [yaws[0]]
    for yaw in yaws[1:]:
        prev = resolved_yaws[-1]
        flipped = yaw + np.pi
        resolved_yaws.append(yaw if abs(_wrap(yaw - prev)) <= abs(_wrap(flipped - prev)) else flipped)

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


def _world_yaw(pose):
    """Heading of a pose about the world z-axis, i.e. its yaw seen from above.

    Taken from the rotation block directly rather than via se3op.tran2vec,
    whose z-component is an axis-angle coordinate that mixes in roll and
    pitch. Boxes here are placed by a sensor pose carrying real roll/pitch, so
    the two disagree; the projected heading is the one a bird's-eye box
    actually points along.
    """
    return float(np.arctan2(pose[1, 0], pose[0, 0]))


def _refined_score(track, fitted_poses, config):
    """Refine a track's detection score by how well its boxes fit its trajectory.

    The fit is a second opinion the tracker's own score does not have. A real
    rigid object moves smoothly, so its per-frame boxes sit close to the
    fitted continuous-time trajectory; a track stitched out of clutter, or one
    whose boxes are poorly localized, does not. Each box's residual against
    the fit is whitened by the pose measurement noise and pushed through the
    same Cauchy penalty the solver itself uses,

        e^2 = (dxy / sigma_xy)^2 + (dyaw / sigma_yaw)^2
        L   = log(1 + e^2 / cauchy_k^2)

    and compared against `break_even`, the penalty the noise model expects of
    a box that is exactly as good as declared. Fitting better than that is
    evidence for the track and raises its score, fitting worse lowers it:

        logit(score_i) = logit(score) + weight * (L_break_even - L_i)

    Working in log-odds keeps the result inside (0, 1) with no clipping and
    scales the adjustment by how much room the score has left, so a confident
    track needs far stronger evidence to be talked down than a marginal one.

    dyaw is folded modulo pi: a rectangular box fit is symmetric under a pi
    rotation about its own z-axis, so a heading disagreeing by pi describes
    the same box and must not be charged as a large error.

    Returns a single score for the whole track -- the mean of its per-box
    refined scores -- since Box scores are per-track everywhere else here.
    """
    settings = config.get("score_refine") or {}
    score = track.mean_score()
    if not settings.get("enabled", False) or len(fitted_poses) < settings["min_boxes"]:
        return score

    sigma_xy = np.sqrt(config["pose_noise"][0])
    sigma_yaw = np.sqrt(config["pose_noise"][5])
    k_squared = config["cauchy_k"] ** 2

    penalties = []
    for t, T_i_b_fit in fitted_poses.items():
        T_i_b_meas = track.boxes[t].pose
        dxy = float(np.linalg.norm(T_i_b_meas[:2, 3] - T_i_b_fit[:2, 3]))
        dyaw = abs(_wrap(_world_yaw(T_i_b_meas) - _world_yaw(T_i_b_fit)))
        dyaw = min(dyaw, np.pi - dyaw)
        penalties.append(
            np.log(1.0 + ((dxy / sigma_xy) ** 2 + (dyaw / sigma_yaw) ** 2) / k_squared)
        )

    break_even = np.log(1.0 + settings["break_even"] / k_squared)
    # Clamped only to keep logit finite at a score of exactly 0 or 1.
    clamped = min(max(score, _SCORE_EPS), 1.0 - _SCORE_EPS)
    logit = np.log(clamped / (1.0 - clamped))
    adjusted = logit + settings["weight"] * (break_even - np.asarray(penalties))
    return float(np.mean(1.0 / (1.0 + np.exp(-adjusted))))


def optimize_track(track, config=None, refine_score=True):
    """Optimize one track; returns a new '<id>_opt' Track with its trajectory.

    refine_score: whether the fit may adjust the output score (see
    _refined_score); has no effect unless score_refine.enabled is set. Pass
    False to re-optimize boxes whose scores were already refined, so the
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
    fitted_poses = {t: T_b_i.inverse().matrix() for t, T_b_i, _ in states}
    score = _refined_score(track, fitted_poses, config) if refine_score else track.mean_score()

    opt_track = Track(track_id=f"{track.track_id}_opt", trajectory=traj)
    for t, _, w_ib_inb in states:
        w_bi_inb = -w_ib_inb
        opt_track.add_box(Box(
            timestamp=t,
            pose=fitted_poses[t],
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


def _merge_pair(track_a, track_b, config):
    """Combine two tracks' boxes into one and re-optimize the result.

    If the two tracks share a box at the exact same timestamp (an id switch
    within one frame -- see _ordered_pair), the earlier track's box for that
    timestamp is kept and the later one's is dropped.
    """
    earlier, later = _ordered_pair(track_a, track_b)
    merged_id = f"{track_a.track_id}+{track_b.track_id}"
    merged = Track(track_id=merged_id)
    for box in earlier.boxes.values():
        merged.add_box(box)
    for box in later.boxes.values():
        if box.timestamp in merged.boxes:
            continue
        merged.add_box(box)
    print(f"Merging tracks {track_a.track_id!r} + {track_b.track_id!r} -> {merged_id!r}; "
          f"re-optimizing ({len(merged)} boxes)...")
    # The boxes being merged come from already-optimized tracks, so their
    # scores have already been refined against their own fits; refining again
    # here would compound the adjustment once per merge. The merged track
    # instead inherits the box-count-weighted mean of its fragments' scores.
    optimized = optimize_track(merged, config, refine_score=False)
    optimized.track_id = merged_id  # drop optimize_track's "_opt" suffix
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
    """
    if config is None:
        config = load_config()
    remaining = dict(track_set.tracks)
    merged_any = True
    while merged_any:
        merged_any = False
        for track_id in list(remaining):
            track = remaining.get(track_id)
            if track is None:
                continue
            candidate = _best_merge_candidate(track, remaining.values(), config)
            if candidate is not None:
                del remaining[track_id]
                del remaining[candidate.track_id]
                merged = _merge_pair(track, candidate, config)
                remaining[merged.track_id] = merged
                merged_any = True
                break
    result = TrackSet()
    for track in remaining.values():
        result.add_track(track)
    return result
