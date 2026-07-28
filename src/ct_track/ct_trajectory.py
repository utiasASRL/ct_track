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
    ambiguity resolved with a single reference direction per track.

    A box's yaw is only known up to +/- pi (a rectangular box fit is
    symmetric under a pi rotation about its own z-axis) -- a per-frame
    fitting artifact, not something the tracked object actually does: a
    rigid body's true heading can't discontinuously flip by pi between
    frames. So the ambiguity is resolved with one fixed reference direction
    for the whole track (no per-frame switching): each yaw is folded into
    its unambiguous "axis" via the doubled-angle trick (2*yaw is the same
    for yaw and yaw+pi, since 2*(yaw+pi) = 2*yaw + 2*pi), a robust circular
    estimate of that axis over the track gives the reference, and each
    frame keeps whichever of its two candidates lands closer to it.
    """
    boxes = sorted(track.boxes.values(), key=lambda b: b.timestamp)
    if not boxes:
        return

    poses = [np.array(box.pose) for box in boxes]
    yaws = [float(se3op.tran2vec(pose)[5, 0]) for pose in poses]

    doubled = np.array([2 * yaw for yaw in yaws])
    reference = 0.5 * np.arctan2(np.median(np.sin(doubled)), np.median(np.cos(doubled)))
    states = [
        0 if abs(_wrap(yaw - reference)) <= abs(_wrap(yaw + np.pi - reference)) else 1
        for yaw in yaws
    ]

    for box, pose, state in zip(boxes, poses, states):
        velocity = np.array(box.velocity)
        if state == 1:
            pose = pose @ _ROT_Z_PI
            # Flipping the heading by pi flips the body x/y axes, so the
            # body-frame velocity must flip sign to stay consistent with pose.
            velocity = -velocity
        yield box.timestamp, pose, velocity


def _rolling_median(values, window):
    """Centered rolling median along axis 0, with shrinking windows at the edges."""
    n = len(values)
    half = window // 2
    return np.array([
        np.median(values[max(0, i - half):min(n, i + half + 1)], axis=0) for i in range(n)
    ])


def _circular_rolling_median(angles, window):
    """Centered rolling median of angles (radians), wrap-aware via sin/cos."""
    n = len(angles)
    half = window // 2
    return np.array([
        np.arctan2(
            np.median(np.sin(angles[max(0, i - half):min(n, i + half + 1)])),
            np.median(np.cos(angles[max(0, i - half):min(n, i + half + 1)])),
        )
        for i in range(n)
    ])


def optimize_track(track, config=None):
    """Optimize one track; returns a new '<id>_opt' Track with its trajectory."""
    if config is None:
        config = load_config()

    disambiguated = list(_disambiguated_states(track))

    # Robust (median-smoothed) pose/velocity, used only to seed each knot's
    # initial state so a single outlier measurement doesn't become that
    # knot's initial guess -- the actual cost terms below still use the raw
    # per-frame measurements. Yaw is smoothed circularly since it wraps.
    window = config["init_median_window"]
    vecs = np.array([se3op.tran2vec(T_i_b).flatten() for _, T_i_b, _ in disambiguated])
    velocities = np.array([velocity for _, _, velocity in disambiguated])
    init_translations = _rolling_median(vecs[:, :3], window)
    init_yaws = _circular_rolling_median(vecs[:, 5], window)
    init_velocities = _rolling_median(velocities, window)

    # states with initial conditions, and a separate copy of the measurements
    # to prevent them being modified by the solver
    states = []
    states_measurements = []
    for (t, T_i_b, velocity), vec, init_translation, init_yaw, init_velocity in zip(
        disambiguated, vecs, init_translations, init_yaws, init_velocities
    ):
        init_vec = vec.copy()
        init_vec[:3] = init_translation
        init_vec[5] = init_yaw
        T_i_b_init = se3op.vec2tran(init_vec.reshape(6, 1))
        T_b_i = Transformation(T_ba=T_i_b_init).inverse()
        w_ib_inb_state = -init_velocity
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

    # Build the optimized track from the solved states
    mean_lwh = track.mean_lwh()
    opt_track = Track(track_id=f"{track.track_id}_opt", trajectory=traj)
    for t, T_b_i, w_ib_inb in states:
        T_i_b = T_b_i.inverse().matrix()
        w_bi_inb = -w_ib_inb
        opt_track.add_box(Box(
            timestamp=t,
            pose=T_i_b,
            velocity=w_bi_inb,
            lwh=mean_lwh,
            score=1.0,
        ))
    return opt_track


def merge_all_tracks(track_set):
    """WIP stub: merge fragmented tracks in a TrackSet."""
    merged = TrackSet()
    for track in track_set.tracks.values():
        merged.add_track(merge_track(track, track_set))
        break
    return merged


def merge_track(track_to_merge, track_set):
    """WIP stub: merge one track with candidates from the rest of the set."""
    for track in track_set.tracks.values():
        if track is track_to_merge:
            continue
    return track_to_merge
