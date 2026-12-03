"""Arm interface."""

import abc


class ArmMotionAborted(KeyboardInterrupt):
    """Ctrl-C during an onboard-controller move; the arm was sent a Stop."""


class ArmInterface(abc.ABC):
    """Arm interface.

    Arm and gripper are commanded together in a single atomic call. The
    underlying Kinova controller accepts both at once via
    `execute_action_angular(qpos, gripper_pos)`; sending them as two
    separate calls (which is what we used to do) is wrong because the
    second call overrides the first — a gripper-only update would queue
    `(current_joints, gripper)` and cancel any in-flight arm motion.
    """

    @abc.abstractmethod
    def get_arm_state(self) -> list[float]:
        """Get the current 7-DOF joint positions."""

    @abc.abstractmethod
    def get_gripper_state(self) -> float:
        """Get the current gripper state (1 is open, 0 is closed)."""

    @abc.abstractmethod
    def execute_action(self, arm_goal: list[float], gripper_goal: float) -> None:
        """Send a single arm + gripper command (1 is open, 0 is closed)."""

    def release(self) -> None:
        """Give the arm back to its onboard controller for manual teleoperation.

        After this, ``execute_action`` must not be called until ``resume``.
        Real-resource subclasses override; the default is a no-op.
        """

    def resume(self) -> None:
        """Re-take control of the arm from wherever it currently is.

        Real-resource subclasses override; the default is a no-op.
        """

    def move_angular(self, goal: list[float]) -> list[float]:
        """Move to ``goal`` (radians) under the arm's onboard position controller and
        return the measured joints. Only between ``release`` and ``resume``."""
        raise NotImplementedError(f"{type(self).__name__} has no onboard controller.")

    def set_gripper_angular(self, position: float, timeout: float = 4.0) -> float:
        """Move the gripper under the onboard controller; returns where it stopped.
        Only between ``release`` and ``resume``."""
        raise NotImplementedError(f"{type(self).__name__} has no onboard controller.")

    def close(self) -> None:
        """Tear down hardware connections; real-resource subclasses override."""


class FakeArmInterface(ArmInterface):
    """Fake arm interface that stores commanded values in memory."""

    def __init__(self) -> None:
        self.arm_state: list[float] = [0.0] * 7
        self.gripper_state: float = 0.0
        self.released = False
        # Added to every joint by move_angular, to model an arm that stops short.
        self.angular_offset = 0.0

    def release(self) -> None:
        self.released = True

    def resume(self) -> None:
        self.released = False

    def move_angular(self, goal: list[float]) -> list[float]:
        if not self.released:
            raise RuntimeError("release() the torque loop before an angular move")
        self.arm_state = [float(q) + self.angular_offset for q in goal]
        return list(self.arm_state)

    def set_gripper_angular(self, position: float, timeout: float = 4.0) -> float:
        if not self.released:
            raise RuntimeError("release() the torque loop before an angular move")
        self.gripper_state = float(position)
        return self.gripper_state

    def get_arm_state(self) -> list[float]:
        return list(self.arm_state)

    def get_gripper_state(self) -> float:
        return self.gripper_state

    def execute_action(self, arm_goal: list[float], gripper_goal: float) -> None:
        self.arm_state = list(arm_goal)
        self.gripper_state = gripper_goal
