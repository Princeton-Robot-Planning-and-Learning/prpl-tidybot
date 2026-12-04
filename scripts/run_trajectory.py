"""Play a planned (state, action) trajectory on the TidyBot with the repo's plan
executor.

Run on the NUC, with the base server and arm server up and the marker detector running
on the laptop:

    python scripts/run_trajectory.py [--reset-arm] < trajectory.json
    python scripts/run_trajectory.py --fake        < trajectory.json    # fake hardware:
    nothing moves

stdin is {"steps": [{"s": {robot features}, "a": [11 floats]}, ...]}: per step the
planned robot state (base pose in
the map frame, 7 arm joints, gripper) and the kinder action taken from it (base delta, 7
joint deltas, gripper
command), as the planner in a kinder environment produced them. The log goes to stderr;
the result is the stdout line
starting "@@RESULT " followed by JSON {"ok", "why", "ticks", "final": {"base", "joints",
"gripper"}}.

Safety:
  * Connecting the arm with --reset-arm OPENS the gripper and retracts the arm. Leave it
  off while the hand holds
    something (a place): the arm then holds where it is.
  * Nothing moves unless the robot is where the plan started (base within 0.15 m / 0.2
  rad, arm joints within
    0.25 rad of the first planned state).
  * A wall-clock limit (--max-seconds), and the arm and base are always released at the
  end, also on Ctrl-C, SIGTERM or
    SIGHUP. To stop it from anywhere:  ssh tidybot-nuc-prpl "pkill -TERM -f
    '[r]un_trajectory.py'". If its commands stop for
    0.25 s (2.5 control periods) the base and arm controllers hold their pose by
    themselves.
"""

# pylint: disable=line-too-long

import argparse
import dataclasses
import json
import math
import signal
import sys
import time

import numpy as np
from kinder.envs.kinematic3d.object_types import (
    Kinematic3DEnvTypeFeatures,
    Kinematic3DRobotType,
)
from kinder.envs.kinematic3d.prpl3d import PrplLab3DObjectCentricState
from relational_structs import Object
from relational_structs.utils import create_state_from_dict

from prpl_tidybot.interfaces.base_interface import RealBaseInterface
from prpl_tidybot.interfaces.camera_interface import FakeCameraInterface
from prpl_tidybot.interfaces.interface import FakeInterface, RealInterface
from prpl_tidybot.interfaces.real_arm_interface import RealArmInterface
from prpl_tidybot.real_env import RealTidyBotEnv
from prpl_tidybot.real_sim.perceivers.kinematic3d import PrplLab3DPerceiver
from prpl_tidybot.real_sim.plan_executors.arm_motion3d import (
    StreamingArmMotion3DPlanExecutor,
)
from prpl_tidybot.real_sim.plan_executors.base_motion3d import (
    PurePursuitBaseMotion3DPlanExecutor,
)
from prpl_tidybot.real_sim.plan_executors.distance_factories import (
    create_kinova_distance_fn,
)
from prpl_tidybot.real_sim.plan_executors.failures import ExecutionFailure
from prpl_tidybot.real_sim.plan_executors.kinematic3d import (
    Kinematic3DPlanExecutor,
)
from prpl_tidybot.structs import TidyBotAction

RESULT_MARK = "@@RESULT "
START_BASE_TOLERANCE = (0.15, 0.2)  # m, rad
START_ARM_TOLERANCE = 0.25  # rad per joint


def log(*args: object) -> None:
    """Log line to stderr (stdout carries only the result)."""
    print(*args, file=sys.stderr, flush=True)


def build_trajectory(steps: list[dict]) -> list:
    """The (state, action) pairs the executor takes, from the JSON steps."""
    robot = Object("robot", Kinematic3DRobotType)
    out = []
    for step in steps:
        state = create_state_from_dict(
            {robot: step["s"]},
            Kinematic3DEnvTypeFeatures,
            state_cls=PrplLab3DObjectCentricState,
        )
        out.append((state, np.array(step["a"], dtype=np.float64)))
    return out


def start_problem(trajectory: list, obs) -> str | None:
    """Why the robot is not where the plan started, or None."""
    state = trajectory[0][0]
    robot = state.get_object_from_name("robot")
    dx = obs.map_base_pose.x - state.get(robot, "pos_base_x")
    dy = obs.map_base_pose.y - state.get(robot, "pos_base_y")
    dr = (obs.map_base_pose.theta() - state.get(robot, "pos_base_rot") + math.pi) % (
        2 * math.pi
    ) - math.pi
    if (
        math.hypot(dx, dy) > START_BASE_TOLERANCE[0]
        or abs(dr) > START_BASE_TOLERANCE[1]
    ):
        return (
            f"the base is {math.hypot(dx, dy):.2f} m and {abs(dr):.2f} rad from where the plan started "
            f"(map pose now {obs.map_base_pose.x:+.2f}, {obs.map_base_pose.y:+.2f}, {obs.map_base_pose.theta():+.2f})"
        )
    for j in range(7):
        err = abs(
            (obs.arm_conf[j] - state.get(robot, f"joint_{j + 1}") + math.pi)
            % (2 * math.pi)
            - math.pi
        )
        if err > START_ARM_TOLERANCE:
            return f"arm joint {j + 1} is {err:.2f} rad from where the plan started"
    return None


def log_close(planned, obs) -> dict:
    """At the first close command: how far the robot is from the planned grasp state
    (base m / rad, joints rad)."""
    robot = planned.get_object_from_name("robot")
    dx = obs.map_base_pose.x - planned.get(robot, "pos_base_x")
    dy = obs.map_base_pose.y - planned.get(robot, "pos_base_y")
    dr = (obs.map_base_pose.theta() - planned.get(robot, "pos_base_rot") + math.pi) % (
        2 * math.pi
    ) - math.pi
    dj = [
        (obs.arm_conf[j] - planned.get(robot, f"joint_{j + 1}") + math.pi)
        % (2 * math.pi)
        - math.pi
        for j in range(7)
    ]  # wrapped: +-2 pi is the same angle
    log(
        f"GRASP CHECK base off by ({dx:+.3f}, {dy:+.3f}) m, {dr:+.3f} rad; joints off by "
        + " ".join(f"{d:+.2f}" for d in dj)
        + f" (max {max(abs(d) for d in dj):.2f} rad). Small = the arm got where planned."
    )
    return {"base_off_m": [dx, dy], "base_off_rad": dr, "joints_off_rad": dj}


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def set_marker(env: RealTidyBotEnv, on: bool) -> None:
    """Whether the next observations ask the marker detector (on the laptop, and slow
    when the laptop is busy) for the base's map pose.

    Off while only the arm moves: the arm's control loop then does not wait for the
    laptop.
    """
    base = getattr(getattr(env, "_interface", None), "base_interface", None)
    if base is not None and hasattr(base, "use_marker"):
        base.use_marker = on


def settle_at_grasp(
    env: RealTidyBotEnv,
    obs,
    planned: list[float],
    args: argparse.Namespace,
    gripper_goal: float = 0.0,
) -> dict:
    """Hold the arm at the planned grasp joints with the gripper OPEN until it has
    settled there, so the fingers close on the object and not on the air in front of it.

    Settled: every joint within --settle-tol of the plan and not moving.
    The arm's compliant controller can stop a few hundredths of a rad short for good, so
    it also ends when the arm has
    stood still for 10 ticks, and at --settle-seconds; either way the result says how
    far off it was. Nothing is
    compensated: the target stays the planned pose.
    """
    # Per joint, the planned angle on the branch the arm is on now (never a 2 pi swing).
    goal = [obs.arm_conf[j] + _wrap(planned[j] - obs.arm_conf[j]) for j in range(7)]
    t0, still, prev = time.time(), 0, list(obs.arm_conf)
    while True:
        err = max(abs(obs.arm_conf[j] - goal[j]) for j in range(7))
        moved = max(abs(obs.arm_conf[j] - prev[j]) for j in range(7))
        still = still + 1 if moved < args.settle_still else 0
        waited = time.time() - t0
        if err <= args.settle_tol and still >= 3:
            how = "within tolerance"
        elif still >= 10:
            how = "stopped moving short of the pose"
        elif waited > args.settle_seconds:
            how = "time limit"
        else:
            prev = list(obs.arm_conf)
            set_marker(
                env, False
            )  # the base stands still: no need to wait for the marker detector
            obs = env.step(
                TidyBotAction(
                    arm_goal=goal,
                    base_pose_target_map=obs.map_base_pose,
                    gripper_goal=gripper_goal,
                )
            )[0]
            continue
        log(
            f"SETTLE at the grasp pose: {how} after {waited:.1f} s; worst joint {err:.3f} rad off (tolerance {args.settle_tol})"
        )
        return {
            "settled": how == "within tolerance",
            "how": how,
            "seconds": round(waited, 2),
            "worst_joint_rad": round(err, 4),
            "obs": obs,
        }


def play(args: argparse.Namespace, trajectory: list) -> dict:
    """Bring up the env, check the start, run the executor.

    Returns the result dict.
    """
    interface: FakeInterface | RealInterface
    if args.fake:
        interface = FakeInterface()
    else:
        interface = RealInterface(
            arm_interface=RealArmInterface(reset_arm=args.reset_arm),
            base_interface=RealBaseInterface(),
            camera_interface=FakeCameraInterface(),
        )
    env = RealTidyBotEnv(interface)
    perceiver = PrplLab3DPerceiver(num_cubes=0)
    result: dict = {"ok": False, "why": "not started", "ticks": 0}
    try:
        obs, info = env.reset()
        state = perceiver.reset(obs, info)
        problem = None if args.fake else start_problem(trajectory, obs)
        if problem:
            return {"ok": False, "why": "not moved: " + problem, "ticks": 0}
        distance_fn = create_kinova_distance_fn()

        def make_executor(radius: float) -> Kinematic3DPlanExecutor:
            return Kinematic3DPlanExecutor(
                base_executor=PurePursuitBaseMotion3DPlanExecutor(),
                arm_executor=StreamingArmMotion3DPlanExecutor(
                    distance_fn=distance_fn,
                    max_iter_total=args.max_arm_ticks,
                    gripper_dwell_ticks=args.gripper_dwell_ticks,
                    gripper_close_position=args.close_position,
                    advance_radius=radius,
                    arrival_tolerance=args.arrival_tolerance,
                ),
            )

        # The executor starts the close as soon as the arm is within advance_radius of
        # the grasp pose (several cm at the
        # hand), and the arm arrives while the fingers are already closing. So the
        # trajectory is played in two parts, split
        # at the first close: the approach, then a hold at the planned grasp pose with
        # the gripper OPEN until the arm has
        # settled there, then the close, lift and retreat.
        split = next((i for i, (_, a) in enumerate(trajectory) if a[10] < -0.5), None)
        parts = (
            [trajectory]
            if split is None or split == 0
            else [trajectory[:split], trajectory[split:]]
        )
        # The hand's planned absolute pose at the close step, the executor's own target
        # for the approach's last waypoint.
        grasp_state = trajectory[split][0] if split else None
        # The repo's executors hold the gripper at its MEASURED opening during base
        # moves and after an arm segment ends
        # (a closed gripper on a can reads, say, 0.5, and commanding 0.5 removes the
        # squeeze, so the object can slip out).
        # So: once a close is commanded, keep commanding "closed" until an open.
        # --holding: the hand already holds something.
        holding = args.holding
        prev_map, base_ticks, stale_ticks = (
            None,
            0,
            0,
        )  # base diagnostics: is the marker pose fresh each tick?
        t0, ticks = time.time(), 0
        for n_part, part in enumerate(parts):
            if n_part == 1:
                assert grasp_state is not None
                robot = grasp_state.get_object_from_name("robot")
                settle = settle_at_grasp(
                    env,
                    obs,
                    [grasp_state.get(robot, f"joint_{j + 1}") for j in range(7)],
                    args,
                )
                obs = settle.pop("obs")
                result["grasp_settle"] = settle
                set_marker(env, True)  # one fresh look at the base for the check
                fresh = interface.get_observation()
                result["grasp_check"] = log_close(grasp_state, fresh)
                state = perceiver.step(obs, info)
            executor = make_executor(
                args.advance_radius if n_part == 0 else args.advance_radius_after_close
            )  # a small radius is for the approach only: the lift stalls at 0.2
            executor.set_trajectory(part)
            while not executor.done(state):
                if time.time() - t0 > args.max_seconds:
                    raise ExecutionFailure(
                        f"stopped: more than {args.max_seconds:.0f} s"
                    )
                real_action, sim_action = executor.step(state)
                assert isinstance(real_action, TidyBotAction)
                assert isinstance(sim_action, np.ndarray)
                if float(sim_action[10]) < -0.5:
                    holding = True
                elif float(sim_action[10]) > 0.5:
                    holding = False
                if holding:
                    real_action = dataclasses.replace(
                        real_action, gripper_goal=args.close_position
                    )
                obs, _, _, _, info = env.step(real_action)
                state = perceiver.step(obs, info)
                ticks += 1
                tgt0 = (
                    real_action.base_pose_target_map
                )  # decides the next tick: ask the marker detector only while the base is driven
                driven = (
                    math.hypot(
                        tgt0.x - obs.map_base_pose.x, tgt0.y - obs.map_base_pose.y
                    )
                    > 0.02
                    or abs(_wrap(tgt0.theta() - obs.map_base_pose.theta())) > 0.03
                )
                set_marker(env, driven or ticks % 25 == 0)
                result["ticks"] = ticks
                now_map = (
                    obs.map_base_pose.x,
                    obs.map_base_pose.y,
                    obs.map_base_pose.theta(),
                )
                tgt = real_action.base_pose_target_map
                if (
                    math.hypot(tgt.x - now_map[0], tgt.y - now_map[1]) > 0.01
                ):  # the base is being driven: one line per tick
                    base_ticks += 1
                    stale = (
                        prev_map == now_map
                    )  # identical to the last tick: the marker detector gave no new pose
                    stale_ticks += stale
                    log(
                        f"  base tick {ticks:4d} map ({now_map[0]:+.3f}, {now_map[1]:+.3f}, {now_map[2]:+.2f}) odom "
                        f"({obs.base_pose.x:+.3f}, {obs.base_pose.y:+.3f}, {obs.base_pose.theta():+.2f}) target ({tgt.x:+.3f}, {tgt.y:+.3f})"
                        + ("  STALE map pose" if stale else "")
                    )
                prev_map = now_map
                if ticks % 10 == 1:  # progress, every second
                    log(
                        f"tick {ticks:4d}  {time.time() - t0:5.1f}s  base ({obs.map_base_pose.x:+.2f}, {obs.map_base_pose.y:+.2f}, "
                        f"{obs.map_base_pose.theta():+.2f})  gripper {obs.gripper:.2f} (commanded {real_action.gripper_goal:.2f})  joints "
                        + " ".join(f"{j:+.2f}" for j in obs.arm_conf)
                    )
        if (
            args.settle_end
        ):  # stand still at the plan's last pose (a wrist camera image is taken now)
            last_state, last_action = trajectory[-1]
            robot = last_state.get_object_from_name("robot")
            goal = [
                last_state.get(robot, f"joint_{j + 1}") + float(last_action[3 + j])
                for j in range(7)
            ]
            settle = settle_at_grasp(
                env,
                obs,
                goal,
                args,
                gripper_goal=args.close_position if holding else 0.0,
            )
            obs = settle.pop("obs")
            result["end_settle"] = settle
        log(
            f"done after {ticks} ticks; base driven on {base_ticks}, map pose unchanged (stale) on {stale_ticks} of them"
        )
        result.update({"ok": True, "why": None, "ticks": ticks})
    except (ExecutionFailure, KeyboardInterrupt) as ex:
        result.update({"ok": False, "why": f"{type(ex).__name__}: {ex}"})
    finally:
        try:
            set_marker(env, True)
            obs = interface.get_observation()
            result["final"] = {
                "base": [
                    obs.map_base_pose.x,
                    obs.map_base_pose.y,
                    obs.map_base_pose.theta(),
                ],
                "joints": [float(j) for j in obs.arm_conf],
                "gripper": float(obs.gripper),
            }
        except Exception as ex:  # pylint: disable=broad-except
            result["final_error"] = str(ex)
        if not args.fake:  # release the arm's torque loop and the base's control loop
            interface.arm_interface.close()
            interface.base_interface.close()
    return result


def main() -> int:
    """Read the trajectory from stdin, play it, print the result."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="fake hardware: nothing moves, no servers needed",
    )
    parser.add_argument(
        "--reset-arm",
        action="store_true",
        help="open the gripper and retract the arm first (NOT while holding)",
    )
    parser.add_argument(
        "--holding",
        action="store_true",
        help="the hand already holds something (a place): keep it closed until the plan opens it",
    )
    parser.add_argument("--max-seconds", type=float, default=240.0)
    parser.add_argument(
        "--advance-radius-after-close",
        type=float,
        default=0.4,
        help="the advance radius for the lift and retreat after the first close (the approach uses --advance-radius)",
    )
    parser.add_argument(
        "--advance-radius",
        type=float,
        default=0.4,
        help="how close to a waypoint before the next, weighted joint distance. 0.4 is the repo's real-pipeline value (conf/env/kinematic-shelf3d-o1.yaml): the arm's compliant controller settles short of its target, and 0.2 stalled at waypoint 3 on this robot",
    )
    parser.add_argument(
        "--arrival-tolerance",
        type=float,
        default=0.4,
        help="how close to the last waypoint to be done (the repo's real-pipeline value)",
    )
    parser.add_argument(
        "--max-arm-ticks", type=int, default=600, help="per arm segment, at 10 Hz"
    )
    parser.add_argument(
        "--gripper-dwell-ticks",
        type=int,
        default=30,
        help="ticks the arm waits at the grasp while the gripper closes (and the loose arm settles)",
    )
    parser.add_argument(
        "--settle-end",
        action="store_true",
        help="after the last step, hold the arm at the plan's final joints until it has settled (for a camera image)",
    )
    parser.add_argument(
        "--settle-tol",
        type=float,
        default=0.03,
        help="before closing: every joint within this many rad of the planned grasp pose (the compliant arm controller's steady-state error is a few hundredths)",
    )
    parser.add_argument(
        "--settle-still",
        type=float,
        default=0.002,
        help="rad per tick below which a joint counts as not moving",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=8.0,
        help="longest wait at the grasp pose before closing anyway",
    )
    parser.add_argument(
        "--close-position",
        type=float,
        default=1.0,
        help="gripper close command in (0, 1]",
    )
    args = parser.parse_args()
    for sig in (
        signal.SIGTERM,
        signal.SIGHUP,
    ):  # `pkill run_trajectory.py`, or the ssh session dropping
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    steps = json.load(sys.stdin)["steps"]
    trajectory = build_trajectory(steps)
    acts = np.array([a for _, a in trajectory])
    log(
        f"{len(trajectory)} steps; base moves in {int((np.abs(acts[:, :3]) > 1e-4).any(1).sum())}, "
        f"arm/gripper in {int((np.abs(acts[:, 3:]) > 1e-4).any(1).sum())}; mode: "
        f"{'FAKE' if args.fake else 'REAL'}{' (arm reset first)' if args.reset_arm else ''}"
    )
    result = play(args, trajectory)
    print(
        "\n" + RESULT_MARK + json.dumps(result), flush=True
    )  # libraries print to stdout too: mark our line
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
