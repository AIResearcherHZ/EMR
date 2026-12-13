"""Tracking-error inertia (``solver.lag_keep``): each frame's FrameTask targets keep a share of the tracking error left
at the end of the frame before, so a link a constraint held back catches up over a few frames instead of in one."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr import params, paths
from emr.tasks.locomotion.config import LocomotionConfig, SolverSpec, load_locomotion_config

G1_URDF = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.urdf"
needs_g1 = pytest.mark.skipif(not G1_URDF.is_file(), reason="G1 assets not fetched (scripts/setup/fetch_assets.py)")
CONFIG = params.task_config_path("locomotion", "smplx", "unitree_g1")
HUMANOIDS = (
    "unitree_g1",
    "unitree_h2",
    "tienkung",
    "agibot_x2",
    "agibot_a3",
    "booster_k1",
    "booster_t1",
    "roboparty_rp1",
    "limx_oli",
    "fourier_n1",
    "engineai_pm01",
    "engineai_t800",
    "unitree_r1",
    "unitree_r1_air",
)


def _poses(rng, n):
    tfs = np.tile(np.eye(4), (n, 1, 1))
    tfs[:, :3, :3] = Rotation.random(n, random_state=rng).as_matrix()
    tfs[:, :3, 3] = rng.normal(size=(n, 3))
    return tfs


def test_lag_targets_keep_the_share_of_the_error():
    """Position ``tgt + keep (p - prev_tgt)``, rotation ``exp(keep log(R prev_R^T)) R_tgt``: keep 0 gives the targets,
    keep 1 the targets moved by the whole error, a half keep half the rotation angle; ``keep`` may be per frame."""
    import jax.numpy as jnp

    from emr.tasks.locomotion.constraints import lag_targets

    rng = np.random.default_rng(3)
    cur, prev, new = _poses(rng, 4), _poses(rng, 4), _poses(rng, 4)
    args = (jnp.asarray(cur), jnp.asarray(prev[:, :3, 3]), jnp.asarray(prev[:, :3, :3]))
    tgt = (jnp.asarray(new[:, :3, 3]), jnp.asarray(new[:, :3, :3]))
    p0, r0 = lag_targets(*args, *tgt, 0.0)
    np.testing.assert_allclose(p0, new[:, :3, 3], atol=1e-12)
    np.testing.assert_allclose(r0, new[:, :3, :3], atol=1e-12)
    err = cur[:, :3, :3] @ np.swapaxes(prev[:, :3, :3], -1, -2)
    p1, r1 = lag_targets(*args, *tgt, 1.0)
    np.testing.assert_allclose(p1, new[:, :3, 3] + cur[:, :3, 3] - prev[:, :3, 3], atol=1e-12)
    np.testing.assert_allclose(r1, err @ new[:, :3, :3], atol=1e-9)
    keep = np.array([0.0, 0.5, 1.0, 0.25])
    ph, rh = lag_targets(*args, *tgt, jnp.asarray(keep))
    np.testing.assert_allclose(ph, new[:, :3, 3] + keep[:, None] * (cur[:, :3, 3] - prev[:, :3, 3]), atol=1e-12)
    shift = Rotation.from_matrix(np.asarray(rh) @ np.swapaxes(new[:, :3, :3], -1, -2)).as_rotvec()
    np.testing.assert_allclose(shift, keep[:, None] * Rotation.from_matrix(err).as_rotvec(), atol=1e-9)


def test_lag_keep_frames_fade_out_on_the_chains_of_planted_feet():
    """Each frame keeps ``keep`` times one minus the largest contact weight of the feet below it: a frame above no
    foot (an arm) keeps it all, the root (above both) none while either foot is down."""
    import jax.numpy as jnp

    from emr.tasks.locomotion.constraints import lag_keep_frames

    feet = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])  # root, left leg, right leg, arm
    np.testing.assert_allclose(lag_keep_frames(0.5, feet, None), [0.5] * 4)
    np.testing.assert_allclose(lag_keep_frames(0.5, feet, jnp.array([0.0, 0.0])), [0.5] * 4)
    np.testing.assert_allclose(lag_keep_frames(0.5, feet, jnp.array([1.0, 0.0])), [0.0, 0.0, 0.5, 0.5])
    np.testing.assert_allclose(lag_keep_frames(0.5, feet, jnp.array([0.4, 1.3])), [0.0, 0.3, 0.0, 0.5])
    np.testing.assert_allclose(lag_keep_frames(0.5, np.zeros((3, 0)), jnp.zeros(0)), [0.5] * 3)


def test_lag_keep_is_off_by_default_on_in_the_registered_configs_and_off_in_the_hoi_body_pass():
    """``SolverSpec.lag_keep`` defaults to frax's one-frame catch-up (0); every registered locomotion config (SMPL-X
    and SOMA) sets 0.5; HOI's body pass keeps 0 (``HOI_BODY_SOLVER``)."""
    from emr.tasks.hoi.config import load_body_config

    assert SolverSpec().lag_keep == 0.0
    for robot in HUMANOIDS:
        for human in ("smplx", "soma"):
            assert load_locomotion_config(human, robot).solver.lag_keep == 0.5, (human, robot)
    assert load_body_config("smplx_to_unitree_g1").solver.lag_keep == 0.0


@pytest.fixture(scope="module")
def g1():
    from emr.robots.humanoid import load_humanoid

    return load_humanoid("unitree_g1")


def _config(lag_keep):
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    data["solver"] = {**data["solver"], "lag_keep": lag_keep}
    return LocomotionConfig.from_dict(data)


@needs_g1
def test_stance_chains_of_the_tracked_frames(g1):
    """The root frame is above both feet, a leg's frames above their own foot, the torso and arms above none."""
    from emr.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(g1, _config(0.5), self_collision=False)
    rows = {f.robot: tuple(eng._lag_feet[i]) for i, f in enumerate(eng.config.frames)}
    assert rows["pelvis"] == (1.0, 1.0)
    assert rows["left_knee_link"] == rows["left_ankle_roll_link"] == (1.0, 0.0)
    assert rows["right_hip_yaw_link"] == rows["right_ankle_roll_link"] == (0.0, 1.0)
    assert rows["torso_link"] == rows["left_wrist_yaw_link"] == rows["right_elbow_link"] == (0.0, 0.0)


@needs_g1
def test_lag_keep_changes_the_motion_and_both_solve_paths_agree(g1):
    """``lag_keep`` 0 is the former solve (bit for bit, packed one-device solve); 0.5 changes the motion; frax's
    retargeter (the multi-device path) gives the packed solve's trajectory with and without it (from the same first
    frame: the two paths converge it alike, not bit for bit)."""
    import jax
    import jax.numpy as jnp
    from test_locomotion import synthetic_motion

    from emr.tasks.locomotion.engine import LocomotionRetargeter

    m = synthetic_motion(24, speed=0.02, swing=0.6)
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    data["solver"].pop("lag_keep", None)
    q_default = (
        LocomotionRetargeter(g1, LocomotionConfig.from_dict(data), self_collision=False).retarget(m, bucket=32).q
    )
    out, gap = {}, {}
    for lag in (0.0, 0.5):
        eng = LocomotionRetargeter(g1, _config(lag), self_collision=False)
        assert (eng.retargeter.lag is not None) == (lag > 0)
        packed = eng.retarget(m, bucket=32).q
        frames = eng.frames(m)
        state, _ = eng.retargeter.init({k: jnp.asarray(v[0]) for k, v in frames.items()})
        state = state._replace(q=jnp.asarray(packed[0]))
        step = jax.jit(lambda s, f, eng=eng: eng.retargeter.step(s, f, 1.0 / m.fps)[0])
        qs = [np.asarray(state.q)]
        for t in range(1, m.num_frames):
            state = step(state, {k: jnp.asarray(v[t]) for k, v in frames.items()})
            qs.append(np.asarray(state.q))
        gap[lag] = float(np.abs(np.stack(qs) - packed).max())
        out[lag] = packed
    assert np.array_equal(out[0.0], q_default)
    assert gap[0.0] < 1e-9 and gap[0.5] < 1e-9
    assert np.isfinite(out[0.5]).all() and np.abs(out[0.5] - out[0.0]).max() > 1e-3
