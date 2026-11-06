import unittest
from types import SimpleNamespace

import numpy as np

from onedemo.backends.dexmimicgen.env_interfaces.base import MG_EnvInterface
from onedemo.backends.dexmimicgen.env_interfaces.robosuite import (
    MG_TwoArmBoxCleanup,
    MG_TwoArmDrawerCleanup,
    MG_TwoArmLiftTray,
    MG_TwoArmPouring,
    RobosuiteInterface,
)


class _DatagenInterface(MG_EnvInterface):
    INTERFACE_TYPE = "test_bimanual"

    def __init__(self, num_arms):
        super().__init__(env=None)
        self.num_arms = num_arms

    def get_robot_eef_pose(self):
        return np.eye(4)

    def get_robot_eef_poses(self):
        return np.repeat(np.eye(4)[None], self.num_arms, axis=0)

    def target_pose_to_action(self, target_pose, relative=True):
        return np.zeros(6)

    def action_to_target_pose(self, action, relative=True):
        return np.eye(4)

    def action_to_gripper_action(self, action):
        return np.asarray(action)[-1:]

    def action_to_target_poses(self, action, relative=True):
        poses = np.repeat(np.eye(4)[None], self.num_arms, axis=0)
        poses[:, 0, 3] = np.arange(self.num_arms)
        return poses

    def action_to_gripper_actions(self, action):
        return np.arange(self.num_arms, dtype=np.float64)[:, None]

    def get_object_poses(self):
        return {"object": np.eye(4)}

    def get_subtask_term_signals(self):
        return {"done": 0}


def _robot(control_dim, gripper_dim):
    return SimpleNamespace(
        controller=SimpleNamespace(control_dim=control_dim),
        has_gripper=gripper_dim > 0,
        gripper=SimpleNamespace(dof=gripper_dim),
    )


def _composite_robot(model_name, robot_offset=0):
    model_class = type(model_name, (), {})
    return SimpleNamespace(
        arms=("right",),
        action_dim=12,
        part_controllers={
            "right": SimpleNamespace(control_dim=6),
            "right_gripper": SimpleNamespace(control_dim=12),
        },
        _action_split_indexes={
            "right": (0, 6),
            "right_gripper": (6, 12),
        },
        robot_model=model_class(),
        gripper={"right": "gripper{}".format(robot_offset)},
    )


def _whole_body_robot():
    robot = _composite_robot("GR1FixedLowerBody")
    robot.arms = ("right", "left")
    robot.part_controllers["right"].control_dim = 7
    robot.part_controllers["left"] = SimpleNamespace(control_dim=7)
    robot._action_split_indexes = {
        "right": (0, 7),
        "left": (7, 14),
        "right_gripper": (17, 23),
        "left_gripper": (23, 29),
    }
    robot.composite_controller = SimpleNamespace(
        _whole_body_controller_action_split_indexes={
            "right": (0, 6),
            "left": (6, 12),
            "right_gripper": (12, 18),
            "left_gripper": (18, 24),
        }
    )
    robot.action_dim = 24
    robot.gripper = {"right": "right_gripper", "left": "left_gripper"}
    return robot


class BimanualInterfaceTest(unittest.TestCase):
    def test_datagen_info_preserves_single_arm_and_indexes_multiple_arms(self):
        single = _DatagenInterface(1).get_datagen_info(
            action=np.zeros(7)
        )
        self.assertEqual(single.eef_pose.shape, (4, 4))
        self.assertEqual(single.target_pose.shape, (4, 4))
        self.assertEqual(single.gripper_action.shape, (1,))

        bimanual = _DatagenInterface(2).get_datagen_info(
            action=np.zeros(14)
        )
        self.assertEqual(bimanual.eef_pose.shape, (2, 4, 4))
        self.assertEqual(bimanual.target_pose.shape, (2, 4, 4))
        self.assertEqual(bimanual.gripper_action.shape, (2, 1))
        np.testing.assert_array_equal(
            bimanual.target_pose[:, 0, 3], [0.0, 1.0]
        )

    def test_two_robot_action_slices_follow_controller_gripper_order(self):
        interface = object.__new__(RobosuiteInterface)
        interface.env = SimpleNamespace(robots=[_robot(6, 1), _robot(6, 2)])

        slices = interface._arm_action_slices()

        self.assertEqual(
            [(item[0].start, item[0].stop, item[1], item[2]) for item in slices],
            [(0, 7, 6, 1), (7, 15, 6, 2)],
        )
        with self.assertRaisesRegex(ValueError, "same gripper action dimension"):
            interface.action_to_gripper_actions(np.arange(15))

    def test_single_bimanual_robot_uses_declared_arm_order(self):
        robot = SimpleNamespace(
            arms=("right", "left"),
            controller={
                "right": SimpleNamespace(control_dim=6),
                "left": SimpleNamespace(control_dim=7),
            },
            has_gripper={"right": True, "left": True},
            gripper={
                "right": SimpleNamespace(dof=1),
                "left": SimpleNamespace(dof=1),
            },
        )
        interface = object.__new__(RobosuiteInterface)
        interface.env = SimpleNamespace(robots=[robot])

        slices = interface._arm_action_slices()
        grippers = interface.action_to_gripper_actions(np.arange(15))

        self.assertEqual(
            [(item[0].start, item[0].stop, item[1], item[2]) for item in slices],
            [(0, 7, 6, 1), (7, 15, 7, 1)],
        )
        np.testing.assert_array_equal(grippers[:, 0], [6, 14])

    def test_robosuite_15_partitions_use_external_hand_action_dimension(self):
        interface = object.__new__(RobosuiteInterface)
        interface.env = SimpleNamespace(
            robots=[
                _composite_robot("PandaDexRH", 0),
                _composite_robot("PandaDexLH", 1),
            ]
        )

        partitions = interface._arm_action_partitions()
        self.assertEqual(
            [
                (arm.start, arm.stop, grip.start, grip.stop)
                for arm, grip in partitions
            ],
            [(0, 6, 6, 12), (12, 18, 18, 24)],
        )
        action = np.arange(24, dtype=np.float64)
        np.testing.assert_array_equal(
            interface.action_to_gripper_actions(action),
            np.stack((np.arange(6, 12), np.arange(18, 24))),
        )

        interface.target_pose_to_action = (
            lambda target_pose, relative, arm_index: np.full(6, arm_index + 1)
        )
        composed = interface.target_poses_to_action(
            target_poses=np.repeat(np.eye(4)[None], 2, axis=0),
            gripper_actions=np.stack(
                (np.arange(10, 16), np.arange(20, 26)), axis=0
            ),
        )
        np.testing.assert_array_equal(composed[:6], np.ones(6))
        np.testing.assert_array_equal(composed[6:12], np.arange(10, 16))
        np.testing.assert_array_equal(composed[12:18], np.full(6, 2))
        np.testing.assert_array_equal(composed[18:24], np.arange(20, 26))

    def test_whole_body_partitions_use_external_cartesian_layout(self):
        interface = object.__new__(RobosuiteInterface)
        interface.env = SimpleNamespace(robots=[_whole_body_robot()])

        partitions = interface._arm_action_partitions()

        self.assertEqual(
            [
                (arm.start, arm.stop, grip.start, grip.stop)
                for arm, grip in partitions
            ],
            [(0, 6, 12, 18), (6, 12, 18, 24)],
        )

    def test_two_arm_box_cleanup_objects_signals_and_robot_order(self):
        robots = [
            _composite_robot("PandaDexRH", 0),
            _composite_robot("PandaDexLH", 1),
        ]
        env = SimpleNamespace(
            robots=robots,
            lid=SimpleNamespace(root_body="lid_body", contact_geoms=["lid"]),
            box=SimpleNamespace(root_body="box_body"),
        )
        env._check_grasp = lambda gripper, object_geoms: gripper == "gripper0"
        interface = MG_TwoArmBoxCleanup(env)
        interface.get_object_pose = lambda obj_name, obj_type: (
            np.eye(4) * (2 if obj_name == "lid_body" else 3)
        )

        self.assertEqual(interface.ARM_NAMES, ("right_hand", "left_hand"))
        self.assertEqual(set(interface.get_object_poses()), {"lid", "box"})
        self.assertEqual(
            interface.get_subtask_term_signals(),
            {"right_grasp_lid": 1, "left_grasp_lid": 0},
        )

        reversed_env = SimpleNamespace(robots=list(reversed(robots)))
        with self.assertRaisesRegex(ValueError, "PandaDexRH.*PandaDexLH"):
            MG_TwoArmBoxCleanup(reversed_env)

    def test_two_arm_lift_tray_matches_released_datagen_schema(self):
        robots = [
            _composite_robot("PandaDexRH", 0),
            _composite_robot("PandaDexLH", 1),
        ]
        env = SimpleNamespace(
            robots=robots,
            pot=SimpleNamespace(root_body="pot_body"),
            obj0=SimpleNamespace(root_body="obj0_body"),
            obj1=SimpleNamespace(root_body="obj1_body"),
            table_top_id=0,
            obj0_id=0,
            obj1_id=1,
            sim=SimpleNamespace(
                data=SimpleNamespace(
                    site_xpos=np.array([[0.0, 0.0, 0.825]]),
                    body_xpos=np.array(
                        [[0.0, 0.0, 0.901], [0.0, 0.0, 0.899]]
                    ),
                )
            ),
        )
        interface = MG_TwoArmLiftTray(env)
        interface.get_object_pose = lambda obj_name, obj_type: np.eye(4)

        self.assertEqual(
            set(interface.get_object_poses()), {"pot", "obj0", "obj1"}
        )
        self.assertEqual(
            interface.get_subtask_term_signals(),
            {"obj0_off_ground": 1, "obj1_off_ground": 0},
        )

    def test_two_arm_drawer_cleanup_exposes_drawer_anchor(self):
        robots = [
            _composite_robot("PandaDexRH", 0),
            _composite_robot("PandaDexLH", 1),
        ]
        model = SimpleNamespace(site_name2id=lambda name: 0)
        env = SimpleNamespace(
            robots=robots,
            cleanup_object=SimpleNamespace(root_body="cleanup_object_body"),
            drawer=SimpleNamespace(root_body="drawer_body"),
            obj_body_id={"object": 0},
            drawer_qpos_addr=2,
            sim=SimpleNamespace(
                model=model,
                data=SimpleNamespace(
                    site_xpos=np.array([[0.0, 0.0, 0.725]]),
                    body_xpos=np.array([[0.0, 0.0, 0.801]]),
                    qpos=np.array([0.0, 0.0, -0.201]),
                ),
            ),
        )
        env._check_object = lambda: True
        interface = MG_TwoArmDrawerCleanup(env)
        interface.get_object_pose = lambda obj_name, obj_type: np.eye(4)

        self.assertEqual(
            set(interface.get_object_poses()), {"cleanup_object", "drawer"}
        )
        self.assertEqual(
            interface.get_subtask_term_signals(),
            {"obj_off_ground": 1, "drawer_open": 1, "obj_in_drawer": 1},
        )

    def test_two_arm_pouring_objects_and_signals(self):
        robot = _whole_body_robot()
        objects = {
            name: SimpleNamespace(root_body=name + "_body", contact_geoms=[name])
            for name in ("cup", "ball", "bowl", "pad")
        }
        env = SimpleNamespace(
            robots=[robot],
            obj_body_id={"ball": 0, "bowl": 1, "pad": 2},
            sim=SimpleNamespace(
                data=SimpleNamespace(
                    body_xpos=np.array([[0.0, 0.0, 0.1], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]])
                )
            ),
            **objects,
        )
        env.check_contact = lambda first, second: True
        env._check_grasp = lambda gripper, object_geoms: (
            (gripper, object_geoms[0])
            in (("left_gripper", "cup"), ("right_gripper", "bowl"))
        )
        interface = MG_TwoArmPouring(env)
        interface.get_object_pose = lambda obj_name, obj_type: np.eye(4)

        self.assertEqual(
            set(interface.get_object_poses()), {"cup", "ball", "bowl", "pad"}
        )
        self.assertEqual(
            interface.get_subtask_term_signals(),
            {
                "cup_grasped": 1,
                "ball_in_bowl": 1,
                "bowl_grasped": 1,
                "bowl_on_pad": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
