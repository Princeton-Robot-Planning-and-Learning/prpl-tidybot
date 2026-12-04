"""Hand-eye calibration of the Kinova wrist camera: the camera's pose in the gripper's
tool frame, and its intrinsics.

Same method as tamp-vla's tiptop/scripts/calibrate_wrist_cam.py (itself from DROID): a
fixed charuco board in view, the arm
sweeps small motions, every pose gives (board seen by the camera, hand pose from forward
kinematics), and
cv2.calibrateHandEye solves the fixed camera-to-hand transform. Differences: the arm is
moved with joint offsets around
where it starts (no motion planner), the intrinsics of this camera are not known so they
are calibrated from the same
views, and the hand pose is the tool frame of the kinder twin's Kinova+Robotiq model,
the frame the pick planner aims,
so the result can be used in the twin's frame directly.

Run on the robot computer (NUC), with the arm server up and the image server running (it
serves the wrist camera):

    1. Tape the board flat on a table in reach, not moving. Aim the wrist at it by hand
    (gamepad / teleop) so that the
       whole board is in the wrist image, 25-40 cm away, and leave the arm there. The
       sweep moves each joint by up to
       --amplitude rad around that pose.
    2. python scripts/calibrate_wrist_camera.py --out wrist_camera.json      (clear
    space, someone at the emergency stop)
    3. scp the file to tidybot_experiments/perception/calib/wrist.json

The board defaults are DROID's (14 x 9 squares of 20 mm, 15 mm markers, DICT_5X5_100):
CHECK them against the board you
print; a wrong size gives a wrong scale and nothing complains. --check-only grabs a
frame and says whether the board is
seen, without moving anything. The result is only written when the board, mapped into
the base frame through the result,
stays put across views to within --max-std-mm / --max-std-deg (the quality measure
printed at the end).
"""

# pylint: disable=line-too-long

import argparse
import json
import sys
import time
import urllib.request

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R  # type: ignore[import-untyped]

IMAGE_URL = "http://localhost:8600/wrist"


def make_board(args: argparse.Namespace) -> cv2.aruco.CharucoBoard:
    """The charuco board being looked at."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dictionary))
    return cv2.aruco.CharucoBoard(
        (args.squares_x, args.squares_y), args.square, args.marker, dictionary
    )


def detect_board(board: cv2.aruco.CharucoBoard, image: np.ndarray, min_corners: int):
    """(object points, image points) of the charuco corners found, or None if fewer than
    min_corners."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    charuco = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), params)
    corners, ids, _, _ = charuco.detectBoard(gray)
    if corners is None or len(corners) < min_corners:
        return None
    obj, img = board.matchImagePoints(corners, ids)  # type: ignore[call-overload]
    return obj.reshape(-1, 3).astype(np.float32), img.reshape(-1, 2).astype(np.float32)


def _mat(rot: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rot, np.asarray(t).reshape(3)
    return out


def solve(
    views: list[tuple[np.ndarray, np.ndarray]],
    hand_poses: list[np.ndarray],
    image_size: tuple[int, int],
    intrinsics: tuple[np.ndarray, np.ndarray] | None = None,
    max_view_error_px: float = 3.0,
) -> dict:
    """Intrinsics + hand-eye from the views.

    views: per view (object points (N, 3) on the board, image points (N, 2)).
    hand_poses: per view the 4x4 pose of the hand's
    tool frame in the robot base frame. image_size: (width, height). intrinsics: (K,
    dist) if known (then they stay fixed),
    else they are calibrated from the views. Returns K, dist, T_hand_cam (the camera's
    pose in the hand frame, OpenCV
    optical frame: x right, y down, z forward), and the quality numbers.
    """
    w, h = image_size
    obj = [v[0].reshape(-1, 1, 3) for v in views]
    img = [v[1].reshape(-1, 1, 2) for v in views]
    if intrinsics is None:
        k0, d0 = np.array(
            [[0.8 * w, 0, w / 2], [0, 0.8 * w, h / 2], [0, 0, 1.0]]
        ), np.zeros(5)
        flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3
    else:
        k0, d0 = intrinsics
        flags = (
            cv2.CALIB_USE_INTRINSIC_GUESS
            | cv2.CALIB_FIX_PRINCIPAL_POINT
            | cv2.CALIB_FIX_FOCAL_LENGTH
            | cv2.CALIB_FIX_K1
            | cv2.CALIB_FIX_K2
            | cv2.CALIB_FIX_K3
            | cv2.CALIB_FIX_TANGENT_DIST
        )
    keep = list(range(len(views)))
    for _ in range(2):  # the second pass without the views that fit badly
        rms, k, dist, rvecs, tvecs, _, _, per_view = cv2.calibrateCameraExtended(
            [obj[i] for i in keep],
            [img[i] for i in keep],
            (w, h),
            k0.copy(),
            np.array(d0, dtype=np.float64).copy(),
            flags=flags,
        )
        good = [i for i, e in zip(keep, per_view.flatten()) if e <= max_view_error_px]
        if len(good) == len(keep) or len(good) < 10:
            break
        keep = good
    r_t2c, t_t2c = [cv2.Rodrigues(r)[0] for r in rvecs], [t.reshape(3) for t in tvecs]
    r_g2b = [hand_poses[i][:3, :3] for i in keep]
    t_g2b = [hand_poses[i][:3, 3] for i in keep]
    methods = {
        "tsai": cv2.CALIB_HAND_EYE_TSAI,
        "park": cv2.CALIB_HAND_EYE_PARK,
        "horaud": cv2.CALIB_HAND_EYE_HORAUD,
        "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
        "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    out, spread = {}, {}
    for name, method in methods.items():
        rot, t = cv2.calibrateHandEye(r_g2b, t_g2b, r_t2c, t_t2c, method=method)
        out[name] = _mat(rot, t)
        # Quality: the board is fixed, so base <- hand <- camera <- board must give the
        # same pose in every view.
        boards = [
            hand_poses[i] @ out[name] @ _mat(r, t_)
            for i, r, t_ in zip(keep, r_t2c, t_t2c)
        ]
        pos = np.array([b[:3, 3] for b in boards])
        mean_rot = R.from_matrix([b[:3, :3] for b in boards]).mean()
        rot_dev = np.array(
            [(R.from_matrix(b[:3, :3]) * mean_rot.inv()).magnitude() for b in boards]
        )
        spread[name] = (
            float(np.sqrt((pos.std(axis=0) ** 2).sum()) * 1000),
            float(np.degrees(np.sqrt((rot_dev**2).mean()))),
        )
    best = min(
        ("park", "horaud", "daniilidis"),
        key=lambda n: spread[n][0] / 3.0 + spread[n][1],
    )  # of these, the solver whose board stays most still
    t_hand_cam = out[best]
    # How much the solvers disagree with each other: a well-determined problem gives the
    # same answer from all of them.
    diffs = {
        n: (
            float(np.linalg.norm(t[:3, 3] - t_hand_cam[:3, 3]) * 1000),
            float(
                np.degrees(
                    (
                        R.from_matrix(t[:3, :3])
                        * R.from_matrix(t_hand_cam[:3, :3]).inv()
                    ).magnitude()
                )
            ),
        )
        for n, t in out.items()
    }
    # Tsai and Andreff are known to go wrong on noisy data even when the problem is
    # fine, so they are reported but do not
    # count; the others should agree with each other when the motion is rich enough.
    robust = ["park", "horaud", "daniilidis"]
    dr = max(diffs[n][1] for n in robust)
    dt = max(diffs[n][0] for n in robust)
    return {
        "K": k,
        "dist": dist.flatten(),
        "T_hand_cam": t_hand_cam,
        "n_views_used": len(keep),
        "n_views": len(views),
        "reprojection_rms_px": float(rms),
        "board_position_std_mm": spread[best][0],
        "board_rotation_std_deg": spread[best][1],
        "method": best,
        "per_method": {
            n: {
                "board_spread_mm_deg": [round(v, 2) for v in spread[n]],
                "differs_from_chosen_mm_deg": [round(v, 1) for v in diffs[n]],
            }
            for n in out
        },
        "methods_differ_mm_deg": [dt, dr],
    }


# ---------------------------------------------------------------- the robot side


def fetch_wrist_image() -> np.ndarray:
    """The newest wrist frame from the image server on this computer."""
    with urllib.request.urlopen(IMAGE_URL, timeout=5) as resp:
        return cv2.imdecode(np.frombuffer(resp.read(), np.uint8), cv2.IMREAD_COLOR)


class HandKinematics:
    """The hand's tool-frame pose in the base frame from arm joints: the kinder twin's
    Kinova + Robotiq model."""

    def __init__(self) -> None:
        # pylint: disable=import-outside-toplevel
        import pybullet as p
        from pybullet_helpers.robots.kinova import KinovaGen3RobotiqGripperPyBulletRobot

        self.robot = KinovaGen3RobotiqGripperPyBulletRobot(
            physics_client_id=p.connect(p.DIRECT)
        )

    def limits(self) -> tuple[list[float], list[float]]:
        """Joint limits of the model (lower, upper); infinite for the continuous
        joints."""
        return list(self.robot.joint_lower_limits), list(self.robot.joint_upper_limits)

    def pose(self, joints: list[float]) -> np.ndarray:
        """The hand's tool-frame pose (4x4, base frame) with the arm at `joints`."""
        q = (
            list(self.robot.arm.get_joint_positions())
            if hasattr(self.robot, "arm")
            else list(self.robot.get_joint_positions())
        )
        q[:7] = [float(j) for j in joints]
        self.robot.set_joints(q)
        ee = self.robot.get_end_effector_pose()
        return _mat(R.from_quat(ee.orientation).as_matrix(), np.array(ee.position))


def sweep_goals(
    q0: list[float],
    n: int,
    amplitude: float,
    limits: tuple[list[float], list[float]] | None = None,
    margin: float = 0.15,
) -> list[list[float]]:
    """N joint configurations around q0: every joint oscillates with its own period, so
    positions and orientations both vary (hand-eye needs at least two different rotation
    axes).

    Starts and ends at q0. With joint `limits` (lower, upper), no goal goes within
    `margin` rad of a limit, and none goes past q0 toward a limit that q0 is already
    that close to (the home pose has joint 4 at -2.55 against a limit of about -2.6).
    """
    periods = np.array(
        [1.0, 2.0, 3.0, 4.0, 5.0, 3.0, 2.0]
    )  # cycles per sweep, per joint
    weight = np.array(
        [1.0, 0.7, 0.7, 0.7, 1.2, 1.2, 1.5]
    )  # the wrist joints turn the camera most for the least hand motion
    goals = np.array(
        [
            [
                q0[j] + amplitude * weight[j] * np.sin(2 * np.pi * periods[j] * i / n)
                for j in range(7)
            ]
            for i in range(n)
        ]
    )
    if limits is not None:
        lo = np.minimum(np.array(q0), np.array(limits[0][:7]) + margin)
        hi = np.maximum(np.array(q0), np.array(limits[1][:7]) - margin)
        goals = np.clip(goals, lo, hi)
    return goals.tolist()


def move_and_wait(
    arm, goal: list[float], seconds: float, still_tol: float = 0.002
) -> list[float]:
    """Command the joint goal at 10 Hz (the arm's controller holds only while commands
    keep coming) until the arm stands still near it, or `seconds` pass.

    Returns the measured joints.
    """
    t0, prev, still = time.time(), None, 0
    while time.time() - t0 < seconds:
        arm.execute_action(list(goal), 0.0)
        time.sleep(0.1)
        q = [float(j) for j in arm.get_arm_state()]
        if prev is not None and max(abs(a - b) for a, b in zip(q, prev)) < still_tol:
            still += 1
            if still >= 4:
                break
        else:
            still = 0
        prev = q
    return [float(j) for j in arm.get_arm_state()]


def main() -> int:
    """Parse the options and run the capture or the solve."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default="wrist_camera.json")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="grab one frame, say whether the board is seen; move nothing",
    )
    parser.add_argument("--squares-x", type=int, default=14)
    parser.add_argument("--squares-y", type=int, default=9)
    parser.add_argument(
        "--square", type=float, default=0.020, help="checker square side, m"
    )
    parser.add_argument(
        "--marker", type=float, default=0.015, help="aruco marker side, m"
    )
    parser.add_argument("--dictionary", default="DICT_5X5_100")
    parser.add_argument("--views", type=int, default=40, help="poses in the sweep")
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.15,
        help="joint offset around the start pose, rad",
    )
    parser.add_argument(
        "--min-corners",
        type=int,
        default=12,
        help="charuco corners needed for a view to count",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=4.0,
        help="longest wait for the arm to stand still at each pose",
    )
    parser.add_argument(
        "--intrinsics",
        help="JSON with K and dist if known: kept fixed (default: calibrated from the views)",
    )
    parser.add_argument(
        "--max-std-mm",
        type=float,
        default=8.0,
        help="board position spread across views that still counts as a good result",
    )
    parser.add_argument("--max-std-deg", type=float, default=1.0)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="skip the confirmation question (you are at the robot with the emergency stop in reach)",
    )
    parser.add_argument(
        "--max-method-mm",
        type=float,
        default=10.0,
        help="largest disagreement between the hand-eye solvers that still counts as a good result",
    )
    parser.add_argument("--max-method-deg", type=float, default=3.0)
    parser.add_argument(
        "--from-views",
        help="solve from views saved with --save-views: no robot, no camera",
    )
    parser.add_argument(
        "--save-views",
        help="also save the views and hand poses (npz) for offline analysis",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="write the file even if the quality check fails",
    )
    args = parser.parse_args()

    if args.from_views:
        d = np.load(args.from_views, allow_pickle=True)
        views, poses, size = (
            list(zip(d["obj"], d["img"])),
            list(d["poses"]),
            (int(d["size"][0]), int(d["size"][1])),
        )
        return finish(args, views, poses, size)
    board = make_board(args)
    image = fetch_wrist_image()
    seen = detect_board(board, image, args.min_corners)
    print(
        f"wrist image {image.shape[1]}x{image.shape[0]}; board "
        f"{f'seen: {len(seen[0])} corners' if seen else 'NOT seen'}",
        flush=True,
    )
    if args.check_only or seen is None:
        if seen is None:
            print(
                "aim the wrist camera at the board by hand so that all of it is in the image, then run again"
            )
        return 0 if seen else 1

    # pylint: disable-next=import-outside-toplevel
    from prpl_tidybot.interfaces.real_arm_interface import (  # only on the robot computer
        RealArmInterface,
    )

    kin = HandKinematics()
    question = (
        f"The arm will move up to {args.amplitude * 1.5:.2f} rad per joint around where it is, {args.views} poses. "
        "Clear space, someone at the emergency stop. Run it? [y/N] "
    )
    if not args.yes and (
        not sys.stdin.isatty() or input(question).strip().lower() != "y"
    ):
        print(
            question
            + "-> not confirmed (needs a terminal: ssh -t ..., or pass --yes if you are standing at the robot)"
        )
        return 1
    arm = RealArmInterface(reset_arm=False)  # leave the arm where it is
    views, poses = [], []
    try:
        q0 = [float(j) for j in arm.get_arm_state()]
        for i, goal in enumerate(
            sweep_goals(q0, args.views, args.amplitude, kin.limits())
        ):
            q = move_and_wait(arm, goal, args.settle_seconds)
            found = detect_board(board, fetch_wrist_image(), args.min_corners)
            if found is not None:
                views.append(found)
                poses.append(kin.pose(q))
            print(
                f"  pose {i + 1}/{args.views}: board "
                f"{f'seen ({len(found[0])} corners)' if found else 'not seen, skipped'}",
                flush=True,
            )
        move_and_wait(arm, q0, 8.0)  # back where it started
    finally:
        arm.close()
    if len(views) < 15:
        print(
            f"only {len(views)} usable views, need 15 or more: aim at the board from a pose where the sweep keeps it in view"
        )
        return 1
    return finish(args, views, poses, (image.shape[1], image.shape[0]))


def finish(
    args: argparse.Namespace, views: list, poses: list, size: tuple[int, int]
) -> int:
    """Solve from the views, print the quality, write the file if it is good."""
    known = None
    if args.intrinsics:
        d = json.load(open(args.intrinsics, encoding="utf-8"))
        known = (np.array(d["K"]), np.array(d["dist"]))
    if args.save_views:
        np.savez(
            args.save_views,
            obj=np.array([v[0] for v in views], dtype=object),
            img=np.array([v[1] for v in views], dtype=object),
            poses=np.array(poses),
            size=np.array([size[0], size[1]]),
        )
    res = solve(views, poses, size, known)
    for n, v in res["per_method"].items():
        print(
            f"  {n:11s} board spread {v['board_spread_mm_deg'][0]:6.1f} mm {v['board_spread_mm_deg'][1]:5.2f} deg; differs from the chosen ({res['method']}) by {v['differs_from_chosen_mm_deg'][0]:6.1f} mm {v['differs_from_chosen_mm_deg'][1]:5.1f} deg"
        )
    print(
        f"views used {res['n_views_used']}/{res['n_views']}; reprojection {res['reprojection_rms_px']:.2f} px; board spread across "
        f"views {res['board_position_std_mm']:.1f} mm, {res['board_rotation_std_deg']:.2f} deg; the robust solvers differ by "
        f"{res['methods_differ_mm_deg'][0]:.1f} mm, {res['methods_differ_mm_deg'][1]:.2f} deg"
    )
    # The board check alone is weak for small motions (any camera pose looks fine if the
    # arm hardly moves), so the solvers must
    # also agree with each other.
    agree = (
        res["methods_differ_mm_deg"][0] <= args.max_method_mm
        and res["methods_differ_mm_deg"][1] <= args.max_method_deg
    )
    if not agree:
        print(
            f"Park, Horaud and Daniilidis disagree by up to {res['methods_differ_mm_deg'][0]:.0f} mm / {res['methods_differ_mm_deg'][1]:.0f} deg: the hand-eye is not well determined (too little motion? "
            "joint readings not in step with the images? try a bigger --amplitude)"
        )
    good = (
        res["board_position_std_mm"] <= args.max_std_mm
        and res["board_rotation_std_deg"] <= args.max_std_deg
        and agree
    )
    if not good and not args.force:
        print(
            "NOT written: the board does not stay put across views, so the result is not trustworthy "
            "(wrong board size? board moved? too little motion?). --force writes it anyway."
        )
        return 1
    out = {
        "image_size": [size[0], size[1]],
        "K": res["K"].tolist(),
        "dist": res["dist"].tolist(),
        "T_hand_cam": res["T_hand_cam"].tolist(),
        "hand_frame": "tool_frame of pybullet_helpers KinovaGen3RobotiqGripperPyBulletRobot (the kinder twin's end effector)",
        "camera_frame": "OpenCV optical: x right, y down, z forward",
        "quality": {
            k: res[k]
            for k in (
                "n_views_used",
                "reprojection_rms_px",
                "board_position_std_mm",
                "board_rotation_std_deg",
            )
        },
        "board": {
            "squares": [args.squares_x, args.squares_y],
            "square_m": args.square,
            "marker_m": args.marker,
            "dictionary": args.dictionary,
        },
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print("written", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
