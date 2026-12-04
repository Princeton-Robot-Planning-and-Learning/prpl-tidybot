"""scripts/run_trajectory.py's session, on fake hardware: segments in, one result per segment, the arm always resumed."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("kinder")
pytest.importorskip("kortex_api")

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_trajectory.py"


@pytest.fixture(name="session")
def _session():
    spec = importlib.util.spec_from_file_location("run_trajectory", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.argparse.Namespace(
        fake=True, reset_arm=False, max_seconds=30.0, advance_radius=0.4,
        arrival_tolerance=0.4, max_arm_ticks=100, gripper_dwell_ticks=3,
    )
    return module, module.Session(args)


def _step(base, joints, action):
    state = {"pos_base_x": base[0], "pos_base_y": base[1], "pos_base_rot": base[2],
             **{f"joint_{i + 1}": joints[i] for i in range(7)}, "finger_state": 0.0,
             "grasp_active": 0.0, "grasp_tf_x": 0.0, "grasp_tf_y": 0.0, "grasp_tf_z": 0.0,
             "grasp_tf_qx": 0.0, "grasp_tf_qy": 0.0, "grasp_tf_qz": 0.0, "grasp_tf_qw": 1.0}
    return {"s": state, "a": action}


def test_angular_moves_and_gripper_in_one_release(session):
    _, s = session
    goal = [0.1] * 7
    result = s.handle({"kind": "angular", "moves": [{"joints": goal}, {"gripper": 0.6}]})
    assert result["ok"] and result["moves"][1]["gripper_reached"] == pytest.approx(0.6)
    assert result["final"]["joints"] == pytest.approx(goal)
    assert not s.interface.arm_interface.released  # the torque loop is back


def test_angular_move_that_stops_short_fails_and_still_resumes(session):
    _, s = session
    s.interface.arm_interface.angular_offset = 0.05  # 2.9 deg
    result = s.handle({"kind": "angular", "moves": [{"joints": [0.1] * 7, "tol_deg": 1.0}, {"gripper": 1.0}]})
    assert not result["ok"] and "short" in result["why"]
    assert len(result["moves"]) == 1  # the gripper was not closed
    assert not s.interface.arm_interface.released


def test_streamed_segment_and_read(session):
    _, s = session
    start = s.final()
    steps = [_step(start["base"], start["joints"], [0.0] * 3 + [0.05] + [0.0] * 7)]
    assert s.handle({"kind": "streamed", "steps": steps})["ok"]
    assert s.handle({"kind": "read"})["ok"]
    assert not s.handle({"kind": "bogus"})["ok"]


def test_serve_answers_each_line(session, capsys):
    module, s = session
    module.serve(s, [json.dumps({"kind": "read"}), "", json.dumps({"kind": "angular", "moves": [{"gripper": 0.0}]})])
    marked = [l for l in capsys.readouterr().out.splitlines() if l.startswith(module.RESULT_MARK)]
    assert len(marked) == 2 and all(json.loads(l[len(module.RESULT_MARK):])["ok"] for l in marked)
