"""Play a planned (state, action) trajectory on the TidyBot with the repo's plan executor.

Run on the NUC, with the base server and arm server up and the marker detector running on the laptop:

    python scripts/run_trajectory.py [--reset-arm] < trajectory.json
    python scripts/run_trajectory.py --fake        < trajectory.json    # fake hardware: nothing moves

stdin is {"steps": [{"s": {robot features}, "a": [11 floats]}, ...]}: per step the planned robot state (base pose in
the map frame, 7 arm joints, gripper) and the kinder action taken from it (base delta, 7 joint deltas, gripper
command), as the planner in a kinder environment produced them. The log goes to stderr; the result is the stdout line
starting "@@RESULT " followed by JSON {"ok", "why", "ticks", "final": {"base", "joints", "gripper"}}.

Safety:
  * Connecting the arm with --reset-arm OPENS the gripper and retracts the arm. Leave it off while the hand holds
    something (a place): the arm then holds where it is.
  * Nothing moves unless the robot is where the plan started (base within 0.15 m / 0.2 rad, arm joints within
    0.25 rad of the first planned state).
  * A wall-clock limit (--max-seconds), and the arm and base are always released at the end, also on Ctrl-C, SIGTERM or
    SIGHUP. To stop it from anywhere:  ssh tidybot-nuc-prpl "pkill -TERM -f '[r]un_trajectory.py'". If its commands stop for
    0.25 s (2.5 control periods) the base and arm controllers hold their pose by themselves.
"""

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
            {robot: step["s"]}, Kinematic3DEnvTypeFeatures, state_cls=PrplLab3DObjectCentricState
        )
        out.append((state, np.array(step["a"], dtype=np.float64)))
    return out


def start_problem(trajectory: list, obs) -> str | None:
    """Why the robot is not where the plan started, or None."""
    state = trajectory[0][0]
    robot = state.get_object_from_name("robot")
    dx = obs.map_base_pose.x - state.get(robot, "pos_base_x")
    dy = obs.map_base_pose.y - state.get(robot, "pos_base_y")
    dr = (obs.map_base_pose.theta() - state.get(robot, "pos_base_rot") + math.pi) % (2 * math.pi) - math.pi
    if math.hypot(dx, dy) > START_BASE_TOLERANCE[0] or abs(dr) > START_BASE_TOLERANCE[1]:
        return (f"the base is {math.hypot(dx, dy):.2f} m and {abs(dr):.2f} rad from where the plan started "
                f"(map pose now {obs.map_base_pose.x:+.2f}, {obs.map_base_pose.y:+.2f}, {obs.map_base_pose.theta():+.2f})")
    for j in range(7):
        err = abs((obs.arm_conf[j] - state.get(robot, f"joint_{j + 1}") + math.pi) % (2 * math.pi) - math.pi)
        if err > START_ARM_TOLERANCE:
            return f"arm joint {j + 1} is {err:.2f} rad from where the plan started"
    return None


def log_close(planned, obs) -> None:
    """At the first close command: how far the robot is from the planned grasp state (base m / rad, joints rad)."""
    robot = planned.get_object_from_name("robot")
    dx = obs.map_base_pose.x - planned.get(robot, "pos_base_x")
    dy = obs.map_base_pose.y - planned.get(robot, "pos_base_y")
    dr = (obs.map_base_pose.theta() - planned.get(robot, "pos_base_rot") + math.pi) % (2 * math.pi) - math.pi
    dj = [(obs.arm_conf[j] - planned.get(robot, f"joint_{j + 1}") + math.pi) % (2 * math.pi) - math.pi for j in range(7)]  # wrapped: +-2 pi is the same angle
    log(f"GRASP CHECK base off by ({dx:+.3f}, {dy:+.3f}) m, {dr:+.3f} rad; joints off by " + " ".join(f"{d:+.2f}" for d in dj)
        + f" (max {max(abs(d) for d in dj):.2f} rad). Small = the arm got where planned, so a miss is perception.")


def play(args: argparse.Namespace, trajectory: list) -> dict:
    """Bring up the env, check the start, run the executor. Returns the result dict."""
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
        executor = Kinematic3DPlanExecutor(
            base_executor=PurePursuitBaseMotion3DPlanExecutor(),
            arm_executor=StreamingArmMotion3DPlanExecutor(
                distance_fn=create_kinova_distance_fn(),
                max_iter_total=args.max_arm_ticks,
                gripper_dwell_ticks=args.gripper_dwell_ticks,
                gripper_close_position=args.close_position,
                advance_radius=args.advance_radius,
                arrival_tolerance=args.arrival_tolerance,
            ),
        )
        executor.set_trajectory(trajectory)
        # The repo's executors hold the gripper at its MEASURED opening during base moves and after an arm segment ends
        # (a closed gripper on a can reads, say, 0.5, and commanding 0.5 removes the squeeze, so the object can slip out).
        # So: once a close is commanded, keep commanding "closed" until an open. --holding: the hand already holds something.
        holding = args.holding
        close_plan = next((st for st, a in trajectory if a[10] < -0.5), None)  # planned robot state at the first close
        logged_close = False
        prev_map, base_ticks, stale_ticks = None, 0, 0  # base diagnostics: is the marker pose fresh each tick?
        t0, ticks = time.time(), 0
        while not executor.done(state):
            if time.time() - t0 > args.max_seconds:
                raise ExecutionFailure(f"stopped: more than {args.max_seconds:.0f} s")
            real_action, sim_action = executor.step(state)
            if float(sim_action[10]) < -0.5:
                if not logged_close and close_plan is not None:  # planned vs measured where the grasp happens: perception or tracking?
                    logged_close = True
                    log_close(close_plan, obs)
                holding = True
            elif float(sim_action[10]) > 0.5:
                holding = False
            if holding:
                real_action = dataclasses.replace(real_action, gripper_goal=args.close_position)
            obs, _, _, _, info = env.step(real_action)
            state = perceiver.step(obs, info)
            ticks += 1
            now_map = (obs.map_base_pose.x, obs.map_base_pose.y, obs.map_base_pose.theta())
            tgt = real_action.base_pose_target_map
            if math.hypot(tgt.x - now_map[0], tgt.y - now_map[1]) > 0.01:  # the base is being driven: one line per tick
                base_ticks += 1
                stale = prev_map == now_map  # identical to the last tick: the marker detector gave no new pose
                stale_ticks += stale
                log(f"  base tick {ticks:4d} map ({now_map[0]:+.3f}, {now_map[1]:+.3f}, {now_map[2]:+.2f}) odom "
                    f"({obs.base_pose.x:+.3f}, {obs.base_pose.y:+.3f}, {obs.base_pose.theta():+.2f}) target ({tgt.x:+.3f}, {tgt.y:+.3f})"
                    + ("  STALE map pose" if stale else ""))
            prev_map = now_map
            if ticks % 10 == 1:  # progress, every second
                log(f"tick {ticks:4d}  {time.time() - t0:5.1f}s  base ({obs.map_base_pose.x:+.2f}, {obs.map_base_pose.y:+.2f}, "
                    f"{obs.map_base_pose.theta():+.2f})  gripper {obs.gripper:.2f} (commanded {real_action.gripper_goal:.2f})  joints "
                    + " ".join(f"{j:+.2f}" for j in obs.arm_conf))
        log(f"done after {ticks} ticks; base driven on {base_ticks}, map pose unchanged (stale) on {stale_ticks} of them")
        result = {"ok": True, "why": None, "ticks": ticks}
    except (ExecutionFailure, KeyboardInterrupt) as ex:
        result = {"ok": False, "why": f"{type(ex).__name__}: {ex}", "ticks": result["ticks"]}
    finally:
        try:
            obs = interface.get_observation()
            result["final"] = {
                "base": [obs.map_base_pose.x, obs.map_base_pose.y, obs.map_base_pose.theta()],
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true", help="fake hardware: nothing moves, no servers needed")
    parser.add_argument("--reset-arm", action="store_true", help="open the gripper and retract the arm first (NOT while holding)")
    parser.add_argument("--holding", action="store_true", help="the hand already holds something (a place): keep it closed until the plan opens it")
    parser.add_argument("--max-seconds", type=float, default=240.0)
    parser.add_argument("--advance-radius", type=float, default=0.4, help="how close to a waypoint before the next, weighted joint distance. 0.4 is the repo's real-pipeline value (conf/env/kinematic-shelf3d-o1.yaml): the arm's compliant controller settles short of its target, and 0.2 stalled at waypoint 3 on this robot")
    parser.add_argument("--arrival-tolerance", type=float, default=0.4, help="how close to the last waypoint to be done (the repo's real-pipeline value)")
    parser.add_argument("--max-arm-ticks", type=int, default=600, help="per arm segment, at 10 Hz")
    parser.add_argument("--gripper-dwell-ticks", type=int, default=30, help="ticks the arm waits at the grasp while the gripper closes (and the loose arm settles)")
    parser.add_argument("--close-position", type=float, default=1.0, help="gripper close command in (0, 1]")
    args = parser.parse_args()
    for sig in (signal.SIGTERM, signal.SIGHUP):  # `pkill run_trajectory.py`, or the ssh session dropping
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    steps = json.load(sys.stdin)["steps"]
    trajectory = build_trajectory(steps)
    acts = np.array([a for _, a in trajectory])
    log(f"{len(trajectory)} steps; base moves in {int((np.abs(acts[:, :3]) > 1e-4).any(1).sum())}, "
        f"arm/gripper in {int((np.abs(acts[:, 3:]) > 1e-4).any(1).sum())}; mode: "
        f"{'FAKE' if args.fake else 'REAL'}{' (arm reset first)' if args.reset_arm else ''}")
    result = play(args, trajectory)
    print("\n" + RESULT_MARK + json.dumps(result), flush=True)  # libraries print to stdout too: mark our line
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
