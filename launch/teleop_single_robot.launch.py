# Copyright (c) 2025 Franka Robotics GmbH
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""
Single-arm Franka launch with debug switches for multi-arm FCI/ROS 2 testing.

Default behavior is close to the original file, but this version adds:
  - layer-by-layer startup switches
  - inactive broadcaster loading
  - controller_manager RT / CPU affinity parameters
  - optional process-level taskset CPU pinning
  - localhost-only ROS 2 discovery for debug
"""

import xacro
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    Shutdown,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def as_bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def get_bool(context, name: str) -> bool:
    return as_bool(LaunchConfiguration(name).perform(context))


def get_optional_int(context, name: str):
    value = LaunchConfiguration(name).perform(context).strip()
    if value == "":
        return None
    return int(value)


def get_optional_int_list(context, name: str):
    value = LaunchConfiguration(name).perform(context).strip()
    if value == "":
        return None
    return [int(x.strip()) for x in value.split(",") if x.strip() != ""]


def controller_manager_name(namespace: str) -> str:
    ns = namespace.strip("/")
    if ns == "":
        return "/controller_manager"
    return f"/{ns}/controller_manager"


def make_spawner_args(
    context,
    namespace: str,
    controller_name: str,
    *,
    param_file: str = "",
    inactive: bool = False,
):
    args = [
        controller_name,
        "--controller-manager",
        controller_manager_name(namespace),
    ]

    timeout = (
        LaunchConfiguration("spawner_controller_manager_timeout")
        .perform(context)
        .strip()
    )
    if timeout != "":
        args.extend(["--controller-manager-timeout", timeout])

    if param_file:
        args.extend(["--param-file", param_file])

    if inactive:
        inactive_arg = (
            LaunchConfiguration("spawner_inactive_arg").perform(context).strip()
        )
        if inactive_arg:
            args.append(inactive_arg)

    return args


def generate_robot_nodes(context):
    urdf_path = PathJoinSubstitution(
        [
            FindPackageShare("franka_description"),
            "robots",
            LaunchConfiguration("urdf_file"),
        ]
    ).perform(context)

    robot_description = xacro.process_file(
        urdf_path,
        mappings={
            "ros2_control": "true",
            "arm_id": LaunchConfiguration("arm_id").perform(context),
            "arm_prefix": LaunchConfiguration("arm_prefix").perform(context),
            "robot_ip": LaunchConfiguration("robot_ip").perform(context),
            "hand": LaunchConfiguration("load_gripper").perform(context),
            "use_fake_hardware": LaunchConfiguration("use_fake_hardware").perform(
                context
            ),
            "fake_sensor_commands": LaunchConfiguration("fake_sensor_commands").perform(
                context
            ),
        },
    ).toprettyxml(indent="  ")

    namespace = LaunchConfiguration("namespace").perform(context)

    controllers_yaml = PathJoinSubstitution(
        [
            FindPackageShare("franka_ros2_teleop"),
            "config",
            "teleop_controllers.yaml",
        ]
    ).perform(context)

    controller_param_file = (
        LaunchConfiguration("controller_param_file").perform(context).strip()
    )

    controller_manager_parameters = [controllers_yaml]

    if controller_param_file:
        controller_manager_parameters.append(controller_param_file)

    cm_extra_params = {
        "robot_description": robot_description,
    }

    cm_update_rate = get_optional_int(context, "cm_update_rate")
    if cm_update_rate is not None:
        cm_extra_params["update_rate"] = cm_update_rate

    cm_thread_priority = get_optional_int(context, "cm_thread_priority")
    if cm_thread_priority is not None:
        cm_extra_params["thread_priority"] = cm_thread_priority

    cm_cpu_affinity = get_optional_int_list(context, "cm_cpu_affinity")
    if cm_cpu_affinity is not None:
        cm_extra_params["cpu_affinity"] = cm_cpu_affinity

    cm_lock_memory = (
        LaunchConfiguration("cm_lock_memory").perform(context).strip().lower()
    )
    if cm_lock_memory in ("true", "false"):
        cm_extra_params["lock_memory"] = as_bool(cm_lock_memory)

    controller_manager_parameters.append(cm_extra_params)

    joint_sources_str = LaunchConfiguration("joint_sources").perform(context)
    joint_sources = [x.strip() for x in joint_sources_str.split(",") if x.strip() != ""]
    joint_state_rate = int(LaunchConfiguration("joint_state_rate").perform(context))

    nodes = []

    if get_bool(context, "start_robot_state_publisher"):
        nodes.append(
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                namespace=namespace,
                parameters=[{"robot_description": robot_description}],
                output="screen",
            )
        )

    if get_bool(context, "start_ros2_control_node"):
        process_cpu_affinity = (
            LaunchConfiguration("process_cpu_affinity").perform(context).strip()
        )
        prefix = None
        if process_cpu_affinity:
            prefix = f"taskset -c {process_cpu_affinity}"

        nodes.append(
            Node(
                package="controller_manager",
                executable="ros2_control_node",
                namespace=namespace,
                parameters=controller_manager_parameters,
                output="screen",
                prefix=prefix,
                on_exit=Shutdown(),
            )
        )

    if get_bool(context, "start_joint_state_publisher"):
        nodes.append(
            Node(
                package="joint_state_publisher",
                executable="joint_state_publisher",
                name="joint_state_publisher",
                namespace=namespace,
                parameters=[
                    {
                        "joints": joint_sources,
                        "rate": joint_state_rate,
                        "use_robot_description": False,
                    }
                ],
                output="screen",
            )
        )

    spawn_broadcasters_inactive = get_bool(context, "spawn_broadcasters_inactive")

    if get_bool(context, "spawn_joint_state_broadcaster"):
        nodes.append(
            Node(
                package="controller_manager",
                executable="spawner",
                namespace=namespace,
                arguments=make_spawner_args(
                    context,
                    namespace,
                    "joint_state_broadcaster",
                    inactive=spawn_broadcasters_inactive,
                ),
                output="screen",
            )
        )

    if get_bool(context, "spawn_franka_robot_state_broadcaster") and not get_bool(
        context, "use_fake_hardware"
    ):
        nodes.append(
            Node(
                package="controller_manager",
                executable="spawner",
                namespace=namespace,
                arguments=make_spawner_args(
                    context,
                    namespace,
                    "franka_robot_state_broadcaster",
                    param_file=controller_param_file,
                    inactive=spawn_broadcasters_inactive,
                ),
                output="screen",
            )
        )

    if get_bool(context, "load_gripper"):
        nodes.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    [
                        PathJoinSubstitution(
                            [
                                FindPackageShare("franka_gripper"),
                                "launch",
                                "gripper.launch.py",
                            ]
                        )
                    ]
                ),
                launch_arguments={
                    "namespace": namespace,
                    "robot_ip": LaunchConfiguration("robot_ip").perform(context),
                    "use_fake_hardware": LaunchConfiguration(
                        "use_fake_hardware"
                    ).perform(context),
                }.items(),
            )
        )

    return nodes


def generate_launch_description():
    launch_args = [
        DeclareLaunchArgument(
            "arm_id",
            default_value="",
            description="ID of the type of arm used, for example fr3 or fr3v2.",
        ),
        DeclareLaunchArgument(
            "arm_prefix",
            default_value="",
            description="Prefix for arm joint/topic names.",
        ),
        DeclareLaunchArgument(
            "namespace",
            default_value="",
            description="Namespace for the robot, for example left/leader.",
        ),
        DeclareLaunchArgument(
            "urdf_file",
            default_value="fr3/fr3.urdf.xacro",
            description="Path to URDF file within franka_description/robots.",
        ),
        DeclareLaunchArgument(
            "robot_ip",
            default_value="172.16.0.3",
            description="Hostname or IP address of the robot FCI interface.",
        ),
        DeclareLaunchArgument(
            "load_gripper",
            default_value="false",
            description="Use Franka Gripper as an end-effector.",
        ),
        DeclareLaunchArgument(
            "use_fake_hardware",
            default_value="false",
            description="Use fake hardware.",
        ),
        DeclareLaunchArgument(
            "fake_sensor_commands",
            default_value="false",
            description="Fake sensor commands.",
        ),
        DeclareLaunchArgument(
            "joint_sources",
            default_value="joint_states,franka_gripper/joint_states",
            description="Comma-separated list of joint state topics for joint_state_publisher.",
        ),
        DeclareLaunchArgument(
            "joint_state_rate",
            default_value="30",
            description="Rate for joint_state_publisher in Hz.",
        ),
        DeclareLaunchArgument(
            "controller_param_file",
            default_value="",
            description="Additional controller parameter file.",
        ),
        # Layer-by-layer debug switches.
        DeclareLaunchArgument(
            "start_robot_state_publisher",
            default_value="true",
            description="Start robot_state_publisher.",
        ),
        DeclareLaunchArgument(
            "start_ros2_control_node",
            default_value="true",
            description="Start controller_manager ros2_control_node.",
        ),
        DeclareLaunchArgument(
            "start_joint_state_publisher",
            default_value="true",
            description="Start joint_state_publisher.",
        ),
        DeclareLaunchArgument(
            "spawn_joint_state_broadcaster",
            default_value="true",
            description="Spawn joint_state_broadcaster.",
        ),
        DeclareLaunchArgument(
            "spawn_franka_robot_state_broadcaster",
            default_value="true",
            description="Spawn franka_robot_state_broadcaster.",
        ),
        DeclareLaunchArgument(
            "spawn_broadcasters_inactive",
            default_value="false",
            description="Load/configure broadcasters but do not activate them.",
        ),
        DeclareLaunchArgument(
            "spawner_inactive_arg",
            default_value="--inactive",
            description="Spawner inactive flag. Use --stopped if your ROS 2 version needs it.",
        ),
        DeclareLaunchArgument(
            "spawner_controller_manager_timeout",
            default_value="15",
            description="Timeout in seconds used by controller_manager spawner.",
        ),
        # controller_manager realtime/debug placement.
        DeclareLaunchArgument(
            "cm_update_rate",
            default_value="",
            description="Override controller_manager update_rate, for example 1000. Empty keeps YAML default.",
        ),
        DeclareLaunchArgument(
            "cm_thread_priority",
            default_value="",
            description="controller_manager realtime thread priority, for example 70. Empty keeps default.",
        ),
        DeclareLaunchArgument(
            "cm_cpu_affinity",
            default_value="",
            description="controller_manager CPU affinity parameter, for example 2 or 2,3. Empty keeps default.",
        ),
        DeclareLaunchArgument(
            "cm_lock_memory",
            default_value="",
            description="controller_manager lock_memory: true, false, or empty to keep default.",
        ),
        DeclareLaunchArgument(
            "process_cpu_affinity",
            default_value="",
            description="Optional taskset CPU pinning for the whole ros2_control_node process, for example 2.",
        ),
        # DDS discovery isolation for debug.
        DeclareLaunchArgument(
            "force_localhost_discovery",
            default_value="false",
            description="Set ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST and ROS_LOCALHOST_ONLY=1 for debug.",
        ),
    ]

    debug_env = [
        SetEnvironmentVariable(
            name="ROS_AUTOMATIC_DISCOVERY_RANGE",
            value="LOCALHOST",
            condition=IfCondition(LaunchConfiguration("force_localhost_discovery")),
        ),
        SetEnvironmentVariable(
            name="ROS_LOCALHOST_ONLY",
            value="1",
            condition=IfCondition(LaunchConfiguration("force_localhost_discovery")),
        ),
    ]

    return LaunchDescription(
        launch_args + debug_env + [OpaqueFunction(function=generate_robot_nodes)]
    )
