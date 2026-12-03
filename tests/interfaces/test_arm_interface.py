"""Tests for arm_interface.py."""

import numpy as np
import pytest

from prpl_tidybot.interfaces.arm_interface import ArmInterface, FakeArmInterface


def test_fake_arm_interface_defaults():
    """FakeArmInterface() starts at a zero arm conf and closed gripper."""
    arm = FakeArmInterface()
    assert np.allclose(arm.get_arm_state(), [0.0] * 7)
    assert arm.get_gripper_state() == 0.0


def test_fake_arm_interface_execute_action_sets_arm_and_gripper_atomically():
    """A single execute_action call stores both the joint conf and gripper value.

    The atomic-pair API replaced separate execute_action / execute_gripper_action
    methods because the latter pair, when called back-to-back against the Kinova
    controller, had the gripper call overwrite the arm call's `qpos`.
    """
    arm = FakeArmInterface()
    target = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7]
    arm.execute_action(target, 1.0)
    assert np.allclose(arm.get_arm_state(), target)
    assert arm.get_gripper_state() == 1.0
    arm.execute_action(target, 0.3)
    assert arm.get_gripper_state() == 0.3


def test_fake_arm_angular_move_needs_release_and_can_stop_short() -> None:
    """move_angular runs only between release() and resume(); angular_offset models an arm that stops short."""
    arm = FakeArmInterface()
    with pytest.raises(RuntimeError):
        arm.move_angular([0.1] * 7)
    arm.release()
    arm.angular_offset = -0.07
    measured = arm.move_angular([0.5] * 7)
    assert measured == pytest.approx([0.43] * 7)
    assert arm.get_arm_state() == pytest.approx([0.43] * 7)
    assert arm.set_gripper_angular(0.6) == pytest.approx(0.6)
    arm.resume()
    with pytest.raises(RuntimeError):
        arm.set_gripper_angular(0.0)


def test_base_arm_interface_has_no_onboard_controller() -> None:
    """An interface without an onboard controller says so instead of silently doing nothing."""
    with pytest.raises(NotImplementedError):
        ArmInterface.move_angular(None, [0.0] * 7)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        ArmInterface.set_gripper_angular(None, 0.5)  # type: ignore[arg-type]
