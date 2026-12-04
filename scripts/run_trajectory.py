"""Play planned segments on the TidyBot: a thin player, the skill decides what the segments are.

Run on the NUC, with the base server and arm server up and the marker detector running on the laptop:

    python scripts/run_trajectory.py --serve [--reset-arm]      < segments.jsonl    # a session: one segment per line
    python scripts/run_trajectory.py [--reset-arm]              < trajectory.json   # one streamed segment: {"steps": [...]}
    python scripts/run_trajectory.py --fake --serve ...                             # fake hardware: nothing moves

A session connects to the arm and base once, then plays the segments it reads, one JSON object per stdin line, and answers
each with a stdout line "@@RESULT " + JSON {"ok", "why", "seconds", "final": {"base", "joints", "gripper"}, ...}. The log goes
to stderr. Segment kinds:

  {"kind": "streamed", "steps": [{"s": {robot features}, "a": [11 floats]}, ...], "hold": null | 1.0, "settle": false}
      The steps (the planned robot state and the kinder action taken from it) played with the repo's Kinematic3DPlanExecutor:
      pure-pursuit base, streamed arm waypoints through the compliant 1 kHz loop. The arm stops a few hundredths of a rad short
      of its last waypoint. "hold": the hand holds something, so keep commanding that close value until the plan opens.
      "settle": afterwards, stand still at the last pose until the arm has stopped moving (a camera image is taken then).
  {"kind": "angular", "moves": [{"joints": [7 rad], "tol_deg": 1.0} | {"gripper": 0..1}, ...]}
      Moves under the arm's onboard position controller (lands within ~0.1 deg), in order, in one release/resume of the torque
      loop. A joints move that ends more than tol_deg from its goal stops the segment (ok false), and so does any failure.
      A gripper move reports where the fingers stopped in "gripper_reached".
  {"kind": "read"}     only the "final" state.

Safety:
  * Connecting the arm with --reset-arm OPENS the gripper and retracts the arm. Leave it off while the hand holds
    something (a place): the arm then holds where it is.
  * A streamed segment moves nothing unless the robot is where its plan started (base within 0.15 m / 0.2 rad, arm joints
    within 0.25 rad of the first planned state).
  * A wall-clock limit per streamed segment (--max-seconds), and the arm and base are always released at the end, also on
    Ctrl-C, SIGTERM, SIGHUP or the input closing. To stop it from anywhere:  ssh tidybot-nuc-prpl "pkill -TERM -f '[r]un_trajectory.py'".
    An angular move under the onboard controller is stopped with a Stop command on SIGTERM. If streamed commands stop for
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
from prpl_tidybot.structs import TidyBotAction
from prpl_tidybot.real_sim.plan_executors.kinematic3d import (
    Kinematic3DPlanExecutor,
)

RESULT_MARK = "@@RESULT "
START_BASE_TOLERANCE = (0.15, 0.2)  # m, rad
START_ARM_TOLERANCE = 0.25  # rad per joint
SETTLE_STILL, SETTLE_SECONDS = 0.002, 8.0  # a settle ends when no joint moves more than this (rad per tick), or after this long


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


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def set_marker(env: RealTidyBotEnv, on: bool) -> None:
    """Whether the next observations ask the marker detector (on the laptop, and slow when the laptop is busy) for the base's map
    pose. Off while only the arm moves: the arm's control loop then does not wait for the laptop."""
    base = getattr(getattr(env, "_interface", None), "base_interface", None)
    if base is not None and hasattr(base, "use_marker"):
        base.use_marker = on


def hold_until_still(env: RealTidyBotEnv, obs, goal_joints: list[float], gripper_goal: float) -> dict:
    """Stand at `goal_joints` until the arm has stopped moving (the compliant controller stops a few hundredths of a rad short of
    them for good), at most SETTLE_SECONDS. Nothing is compensated: the target stays the planned pose. -> {"obs", "seconds"}"""
    goal = [obs.arm_conf[j] + _wrap(goal_joints[j] - obs.arm_conf[j]) for j in range(7)]  # the branch the arm is on: never a 2 pi swing
    t0, still, prev = time.time(), 0, list(obs.arm_conf)
    while still < 10 and time.time() - t0 < SETTLE_SECONDS:
        still = still + 1 if max(abs(obs.arm_conf[j] - prev[j]) for j in range(7)) < SETTLE_STILL else 0
        prev = list(obs.arm_conf)
        set_marker(env, False)  # the base stands still: no need to wait for the marker detector
        obs = env.step(TidyBotAction(arm_goal=goal, base_pose_target_map=obs.map_base_pose, gripper_goal=gripper_goal))[0]
    err = max(abs(obs.arm_conf[j] - goal[j]) for j in range(7))
    log(f"SETTLE: {'stopped moving' if still >= 10 else 'time limit'} after {time.time() - t0:.1f} s; worst joint {err:.3f} rad off the plan")
    return {"obs": obs, "seconds": time.time() - t0}


class Session:
    """The robot connection, and the three things a segment can do with it."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        if args.fake:
            self.interface = FakeInterface()
        else:
            self.interface = RealInterface(
                arm_interface=RealArmInterface(reset_arm=args.reset_arm),
                base_interface=RealBaseInterface(),
                camera_interface=FakeCameraInterface(),
            )
        self.env = RealTidyBotEnv(self.interface)
        self.perceiver = PrplLab3DPerceiver(num_cubes=0)
        self.distance_fn = create_kinova_distance_fn()
        self.loop_idle = False  # True after an angular segment: the torque loop was resumed and has sat idle since

    def close(self) -> None:
        """Release the arm's torque loop and the base's control loop."""
        if not self.args.fake:
            self.interface.arm_interface.close()
            self.interface.base_interface.close()

    def final(self) -> dict:
        """Where the robot is now (a fresh look at the base's map pose)."""
        set_marker(self.env, True)
        obs = self.interface.get_observation()
        return {"base": [obs.map_base_pose.x, obs.map_base_pose.y, obs.map_base_pose.theta()],
                "joints": [float(j) for j in obs.arm_conf], "gripper": float(obs.gripper)}

    def handle(self, seg: dict) -> dict:
        """Play one segment -> its result. Ctrl-C / SIGTERM is not caught here: it ends the session."""
        t0, kind = time.time(), seg.get("kind")
        try:
            if kind == "streamed":
                result = self.streamed(build_trajectory(seg["steps"]), seg.get("hold"), bool(seg.get("settle")))
            elif kind == "angular":
                result = self.angular(seg["moves"])
            elif kind == "read":
                result = {"ok": True, "why": None}
            else:
                result = {"ok": False, "why": f"unknown segment kind {kind!r}"}
        except ExecutionFailure as ex:
            result = {"ok": False, "why": f"ExecutionFailure: {ex}"}
        try:
            result["final"] = self.final()
        except Exception as ex:  # pylint: disable=broad-except
            result["final_error"] = str(ex)
        result["seconds"] = round(time.time() - t0, 1)
        return result

    def angular(self, moves: list[dict]) -> dict:
        """Moves under the arm's onboard position controller, in one release/resume of the torque loop. The arm lands within
        about 0.1 deg of a joints goal; more than tol_deg off stops the segment (an arm that is blocked or in a fault)."""
        arm = self.interface.arm_interface
        done: list[dict] = []
        arm.release()
        try:
            for move in moves:
                if "joints" in move:
                    goal = [float(v) for v in move["joints"]]
                    reached = arm.move_angular(goal)
                    off = max(abs(_wrap(reached[j] - goal[j])) for j in range(7))
                    done.append({"joints_reached": [round(float(v), 4) for v in reached], "worst_off_deg": round(math.degrees(off), 2)})
                    log(f"ANGULAR move: worst joint {math.degrees(off):.2f} deg off the goal")
                    if math.degrees(off) > float(move.get("tol_deg", 1.0)):
                        return {"ok": False, "why": f"the arm stopped {math.degrees(off):.1f} deg short of an angular goal", "moves": done}
                else:
                    reached = arm.set_gripper_angular(float(move["gripper"]))
                    done.append({"gripper_reached": round(float(reached), 3)})
                    log(f"GRIPPER to {float(move['gripper']):.2f}: the fingers stopped at {float(reached):.3f}")
        finally:
            arm.resume()  # the torque loop again, from where the arm is: it holds there
            self.loop_idle = True
        return {"ok": True, "why": None, "moves": done}

    def streamed(self, trajectory: list, hold: float | None, settle: bool) -> dict:
        """The planned steps through the repo's plan executor (base: pure pursuit; arm: streamed waypoints)."""
        args, env = self.args, self.env
        if self.loop_idle and hold is None and not args.fake:
            # A loop resumed after an angular segment and left idle through the wrist look and the replan once ignored every command
            # (joints frozen for 591 ticks). A fresh loop (release, clear faults, resume: ~1.5 s) is what a new process always had.
            # Not while the hand holds something: the release/resume relaxes the squeeze until the commands ask for it again.
            log("restarting the arm's torque loop before the segment")
            self.interface.arm_interface.arm.reset(reset_arm=False)
        self.loop_idle = False
        set_marker(env, True)
        obs, info = env.reset()
        state = self.perceiver.reset(obs, info)
        problem = None if args.fake else start_problem(trajectory, obs)
        if problem:
            return {"ok": False, "why": "not moved: " + problem, "ticks": 0}
        executor = Kinematic3DPlanExecutor(
            base_executor=PurePursuitBaseMotion3DPlanExecutor(),
            arm_executor=StreamingArmMotion3DPlanExecutor(
                distance_fn=self.distance_fn,
                max_iter_total=args.max_arm_ticks,
                gripper_dwell_ticks=args.gripper_dwell_ticks,
                gripper_close_position=hold or 1.0,
                advance_radius=args.advance_radius,
                arrival_tolerance=args.arrival_tolerance,
            ),
        )
        executor.set_trajectory(trajectory)
        # The repo's executors hold the gripper at its MEASURED opening during base moves and after an arm segment ends (a closed
        # gripper on a can reads, say, 0.5, and commanding 0.5 removes the squeeze, so the object can slip out). So: while the hand
        # holds something keep commanding "closed", until the plan opens it.
        holding = hold is not None
        prev_map, base_ticks, stale_ticks, ticks, t0 = None, 0, 0, 0, time.time()
        while not executor.done(state):
            if time.time() - t0 > args.max_seconds:
                raise ExecutionFailure(f"stopped: more than {args.max_seconds:.0f} s")
            real_action, sim_action = executor.step(state)
            if float(sim_action[10]) < -0.5:
                holding = True
            elif float(sim_action[10]) > 0.5:
                holding = False
            if holding:
                real_action = dataclasses.replace(real_action, gripper_goal=hold or 1.0)
            obs, _, _, _, info = env.step(real_action)
            state = self.perceiver.step(obs, info)
            ticks += 1
            tgt = real_action.base_pose_target_map  # decides the next tick: ask the marker detector only while the base is driven
            driven = (math.hypot(tgt.x - obs.map_base_pose.x, tgt.y - obs.map_base_pose.y) > 0.02
                      or abs(_wrap(tgt.theta() - obs.map_base_pose.theta())) > 0.03)
            set_marker(env, driven or ticks % 25 == 0)
            now_map = (obs.map_base_pose.x, obs.map_base_pose.y, obs.map_base_pose.theta())
            if math.hypot(tgt.x - now_map[0], tgt.y - now_map[1]) > 0.01:  # the base is being driven: one line per tick
                base_ticks += 1
                stale = prev_map == now_map  # identical to the last tick: the marker detector gave no new pose
                stale_ticks += stale
                log(f"  base tick {ticks:4d} map ({now_map[0]:+.3f}, {now_map[1]:+.3f}, {now_map[2]:+.2f}) odom "
                    f"({obs.base_pose.x:+.3f}, {obs.base_pose.y:+.3f}, {obs.base_pose.theta():+.2f}) target ({tgt.x:+.3f}, {tgt.y:+.3f})"
                    + ("  STALE map pose" if stale else ""))
            prev_map = now_map
            if ticks % 10 == 1:  # progress, every second
                log(f"tick {ticks:4d}  {time.time() - t0:5.1f}s  base ({now_map[0]:+.2f}, {now_map[1]:+.2f}, {now_map[2]:+.2f})  gripper "
                    f"{obs.gripper:.2f} (commanded {real_action.gripper_goal:.2f})  joints " + " ".join(f"{j:+.2f}" for j in obs.arm_conf))
        if settle:  # stand still at the plan's last pose
            last_state, last_action = trajectory[-1]
            robot = last_state.get_object_from_name("robot")
            hold_until_still(env, obs, [last_state.get(robot, f"joint_{j + 1}") + float(last_action[3 + j]) for j in range(7)],
                             (hold or 1.0) if holding else 0.0)
        log(f"done after {ticks} ticks; base driven on {base_ticks}, map pose unchanged (stale) on {stale_ticks} of them")
        return {"ok": True, "why": None, "ticks": ticks}


def serve(session: Session, lines) -> None:
    """Play the segments read from `lines` (one JSON object each), print each result; stop at the end of the input."""
    for line in lines:
        if not line.strip():
            continue
        result = session.handle(json.loads(line))
        print("\n" + RESULT_MARK + json.dumps(result), flush=True)  # libraries print to stdout too: mark our line


def main() -> int:
    """Open a session, play what stdin gives, always release the robot."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serve", action="store_true", help="stdin is one segment per line (else: one {\"steps\": ...} document, played as a streamed segment)")
    parser.add_argument("--fake", action="store_true", help="fake hardware: nothing moves, no servers needed")
    parser.add_argument("--reset-arm", action="store_true", help="open the gripper and retract the arm first (NOT while holding)")
    parser.add_argument("--max-seconds", type=float, default=240.0, help="per streamed segment")
    parser.add_argument("--advance-radius", type=float, default=0.4, help="how close to a waypoint before the next, weighted joint distance. 0.4 is the repo's real-pipeline value (conf/env/kinematic-shelf3d-o1.yaml): the arm's compliant controller settles short of its target, and 0.2 stalled at waypoint 3 on this robot")
    parser.add_argument("--arrival-tolerance", type=float, default=0.4, help="how close to the last waypoint to be done (the repo's real-pipeline value)")
    parser.add_argument("--max-arm-ticks", type=int, default=600, help="per arm segment, at 10 Hz")
    parser.add_argument("--gripper-dwell-ticks", type=int, default=30, help="ticks the arm waits at a gripper command inside a streamed plan (a place's release)")
    args = parser.parse_args()
    for sig in (signal.SIGTERM, signal.SIGHUP):  # `pkill run_trajectory.py`, or the ssh session dropping
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    session = Session(args)
    ok = True
    try:
        if args.serve:
            log(f"session open ({'FAKE' if args.fake else 'REAL'}{', arm reset first' if args.reset_arm else ''}): waiting for segments")
            serve(session, sys.stdin)
        else:
            serve(session, [json.dumps({"kind": "streamed", "steps": json.load(sys.stdin)["steps"], "hold": None})])
    except KeyboardInterrupt:
        ok = False
        log("interrupted: the session ends, the robot is released")
        print("\n" + RESULT_MARK + json.dumps({"ok": False, "why": "KeyboardInterrupt: stopped"}), flush=True)
    finally:
        session.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
