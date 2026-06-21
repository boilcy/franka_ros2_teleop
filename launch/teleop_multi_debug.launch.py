#  Copyright (c) 2025 Franka Robotics GmbH
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import base64
import os
from typing import Any, Dict, List, Optional

from launch import LaunchDescription, LaunchDescriptionEntity
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import yaml


LEADER_NAMESPACE = 'leader'
FOLLOWER_NAMESPACE = 'follower'

LEADER_CONTROLLER_NAME = 'leader_controller'
FOLLOWER_CONTROLLER_NAME = 'follower_controller'

LEADER_INPUT_TOPIC = 'franka_robot_state_broadcaster/external_joint_torques'
FOLLOWER_INPUT_TOPIC = 'franka_robot_state_broadcaster/measured_joint_states'

LOWER_TORQUE_THRESHOLDS_ACCELERATION = [20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0]
LOWER_TORQUE_THRESHOLD_NOMINAL = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
LOWER_FORCE_THRESHOLDS_ACCELERATION = [20.0, 20.0, 20.0, 20.0, 20.0, 20.0]
LOWER_FORCE_THRESHOLDS_NOMINAL = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]

TIMEOUT_KEY = 'input_topic_timeout'
ALPHA_KEY = 'alpha'
FORCE_FEEDBACK_SCALE_KEY = 'force_feedback_scale'
K_GAINS_KEY = 'k_gains'
D_GAINS_KEY = 'd_gains'
START_JOINT_CONFIGURATION_KEY = 'start_joint_configuration'
MAX_TORQUE_ACCELERATION_KEY = 'upper_torque_thresholds_acceleration'
MAX_TORQUE_NOMINAL_KEY = 'upper_torque_thresholds_nominal'
MAX_FORCE_ACCELERATION_KEY = 'upper_force_thresholds_acceleration'
MAX_FORCE_NOMINAL_KEY = 'upper_force_thresholds_nominal'
LOAD_GRIPPER_KEY = 'load_gripper'
FAKE_HARDWARE_KEY = 'fake_hardware'
URDF_KEY = 'urdf_file'
NAMESPACE_KEY = 'namespace'
BASE_NAMESPACE_KEY = 'base_namespace'
ROBOT_IP_KEY = 'robot_ip'
ARM_ID_KEY = 'arm_id'
ARM_PREFIX_KEY = 'arm_prefix'

default_parameters = {
    TIMEOUT_KEY: 20000000,
    ALPHA_KEY: [3, 3, 3, 3, 1, 1, 1],
    FORCE_FEEDBACK_SCALE_KEY: 1.0,
    K_GAINS_KEY: [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0],
    D_GAINS_KEY: [30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 5.0],
    START_JOINT_CONFIGURATION_KEY: [0.0, -0.7853981633974483, 0.0, -2.356194490192345,
                                    0.0, 1.5707963267948966, 0.7853981633974483],
    MAX_TORQUE_ACCELERATION_KEY: [85.0, 85.0, 85.0, 85.0, 11.0, 11.0, 11.0],
    MAX_TORQUE_NOMINAL_KEY: [85.0, 85.0, 85.0, 85.0, 11.0, 11.0, 11.0],
    MAX_FORCE_ACCELERATION_KEY: [85.0, 85.0, 85.0, 85.0, 11.0, 11.0],
    MAX_FORCE_NOMINAL_KEY: [85.0, 85.0, 85.0, 85.0, 11.0, 11.0],
    LOAD_GRIPPER_KEY: False,
    FAKE_HARDWARE_KEY: False,
    URDF_KEY: 'fr3/fr3.urdf.xacro',
    ARM_ID_KEY: '',
    ARM_PREFIX_KEY: '',
    BASE_NAMESPACE_KEY: None,
    ROBOT_IP_KEY: 'you_need_to_the_configure_robot_address',
}


def load_yaml(file_path: str) -> Dict[str, Any]:
    """Load a YAML file and return its content as a dictionary."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f'File not found: {file_path}')
    with open(file_path, 'r') as file:
        return yaml.safe_load(file)


def construct_namespace(*names):
    """Construct a namespace from the provided names, filtering out empty strings."""
    return '/'.join(filter(None, names))


def cvt_to_string(input_list: List) -> str:
    """Convert a list of numbers to a comma-separated string."""
    return ', '.join(map(str, map(float, input_list)))


def cvt_to_float_list(input_list: List) -> List[float]:
    """Convert a list of strings or numbers to a list of floats."""
    return list(map(float, input_list))


def require_seven_joint_values(parameter_name: str, values: List[float]) -> None:
    """Validate a seven-joint configuration before handing it to the controller."""
    if len(values) != 7:
        raise ValueError(f'{parameter_name} must contain 7 joint values, got {len(values)}')


def infer_robot_type_from_urdf_file(urdf_file: str) -> str:
    """Infer the robot type from URDF paths such as fr3v2/fr3v2.urdf.xacro."""
    filename = os.path.basename(urdf_file)
    for suffix in ('.urdf.xacro', '.urdf', '.xacro'):
        if filename.endswith(suffix):
            return filename[:-len(suffix)]
    return os.path.splitext(filename)[0]


def infer_arm_id(config: Dict[str, Any]) -> str:
    """Resolve the arm_id used by controllers to claim joint interfaces."""
    configured_arm_id = str(config.get(ARM_ID_KEY, '') or '')
    if configured_arm_id:
        return configured_arm_id

    robot_type = infer_robot_type_from_urdf_file(config[URDF_KEY])
    arm_prefix = str(config.get(ARM_PREFIX_KEY, '') or '')
    modified_prefix = f'{arm_prefix}_' if arm_prefix else ''
    return f'{modified_prefix}{robot_type}'


def get_action_remapping(action: str, target_action: str) -> list:
    """To remap an action one has to remap all topics associated with that action."""
    return [
        (f'{action}/_action/feedback', f'{target_action}/_action/feedback'),
        (f'{action}/_action/status', f'{target_action}/_action/status'),
        (f'{action}/_action/cancel_goal', f'{target_action}/_action/cancel_goal'),
        (f'{action}/_action/get_result', f'{target_action}/_action/get_result'),
        (f'{action}/_action/send_goal', f'{target_action}/_action/send_goal'),
    ]




def as_bool(value: str) -> bool:
    return str(value).strip().lower() in ('1', 'true', 'yes', 'y', 'on')


def get_launch_bool(context, name: str) -> bool:
    return as_bool(LaunchConfiguration(name).perform(context))


def get_launch_value(context, name: str) -> str:
    return LaunchConfiguration(name).perform(context).strip()


def sequential_core(context, launch_arg_name: str, robot_index: int) -> str:
    """Return start_core + robot_index, or empty string if disabled."""
    value = get_launch_value(context, launch_arg_name)
    if value == '':
        return ''
    return str(int(value) + robot_index)

def create_controller_config(
    controller_name: str,
    input_topic_name: str,
    config
) -> str:
    """Create a YAML configuration file for the teleoperation controllers."""
    random_string: str = base64.urlsafe_b64encode(os.urandom(6)).decode().lower()
    target_file_name = f'/tmp/launch_params_{random_string}'

    input_topic_timeout = config[TIMEOUT_KEY]
    alpha: List[float] = cvt_to_float_list(config[ALPHA_KEY])
    k_gains: List[float] = cvt_to_float_list(config[K_GAINS_KEY])
    d_gains: List[float] = cvt_to_float_list(config[D_GAINS_KEY])
    start_joint_configuration: List[float] = cvt_to_float_list(
        config[START_JOINT_CONFIGURATION_KEY])
    require_seven_joint_values(START_JOINT_CONFIGURATION_KEY, start_joint_configuration)
    robot_type = infer_robot_type_from_urdf_file(config[URDF_KEY])
    arm_prefix = str(config.get(ARM_PREFIX_KEY, '') or '')

    if controller_name == LEADER_CONTROLLER_NAME:
        teleop_controller_config = {
            'ros__parameters': {
                'arm_id': config[ARM_ID_KEY],
                'input_topic': input_topic_name,
                'input_topic_timeout': input_topic_timeout,
                'use_input_topic': True,
                'force_feedback_scale': config[FORCE_FEEDBACK_SCALE_KEY],
                'alpha': list(alpha),
            }
        }
    elif controller_name == FOLLOWER_CONTROLLER_NAME:
        teleop_controller_config = {
            'ros__parameters': {
                'arm_id': config[ARM_ID_KEY],
                'input_topic': input_topic_name,
                'input_topic_timeout': input_topic_timeout,
                'k_gains': list(k_gains),
                'd_gains': list(d_gains),
            }
        }
    else:
        raise ValueError(f'Unsupported controller: {controller_name}')

    config_data = {
        '/**': {
            controller_name: teleop_controller_config,
            'move_to_start_example_controller': {
                'ros__parameters': {
                    'robot_type': robot_type,
                    'arm_prefix': arm_prefix,
                    'k_gains': list(k_gains),
                    'd_gains': list(d_gains),
                    'start_joint_configuration': list(start_joint_configuration),
                }
            },
            'franka_robot_state_broadcaster': {
                'ros__parameters': {
                    'robot_type': robot_type,
                    'arm_prefix': arm_prefix,
                }
            },
        },
    }

    with open(target_file_name, 'w') as param_file:
        param_file.write(yaml.safe_dump(config_data, default_flow_style=False))

    return target_file_name


def add_robot_launch_config(
        robot_config: Dict[str, Any],
        namespace: str,
        input_topic_name: str,
        controller_name: str,
        context,
        robot_index: int,
) -> List[LaunchDescriptionEntity]:
    """Create the shared launch configuration for a single robot."""
    launch_config = []
    robot_config[ARM_ID_KEY] = infer_arm_id(robot_config)

    config_file = create_controller_config(
        controller_name,
        input_topic_name,
        robot_config
    )

    cm_cpu = sequential_core(context, 'cm_cpu_affinity_start', robot_index)
    process_cpu = sequential_core(context, 'process_cpu_affinity_start', robot_index)

    if get_launch_bool(context, 'start_collision_behavior_setup'):
        launch_config.append(ExecuteProcess(
        cmd=[[
            FindExecutable(name='ros2'),
            ' service call ',
            f'/{namespace}/service_server/set_full_collision_behavior ',
            'franka_msgs/srv/SetFullCollisionBehavior ',
            '\"{ ',
            'lower_torque_thresholds_acceleration: ',
            f'[{cvt_to_string(LOWER_TORQUE_THRESHOLDS_ACCELERATION)}], ',
            'upper_torque_thresholds_acceleration: '
            f'[{cvt_to_string(robot_config[MAX_TORQUE_ACCELERATION_KEY])}], ',
            'lower_torque_thresholds_nominal: ',
            f'[{cvt_to_string(LOWER_TORQUE_THRESHOLD_NOMINAL)}], ',
            'upper_torque_thresholds_nominal: ',
            f'[{cvt_to_string(robot_config[MAX_TORQUE_NOMINAL_KEY])}], ',
            'lower_force_thresholds_acceleration: ',
            f'[{cvt_to_string(LOWER_FORCE_THRESHOLDS_ACCELERATION)}], ',
            'upper_force_thresholds_acceleration: ',
            f'[{cvt_to_string(robot_config[MAX_FORCE_ACCELERATION_KEY])}], ',
            'lower_force_thresholds_nominal: ',
            f'[{cvt_to_string(LOWER_FORCE_THRESHOLDS_NOMINAL)}], ',
            'upper_force_thresholds_nominal: ',
            f'[{cvt_to_string(robot_config[MAX_FORCE_NOMINAL_KEY])}] ',
            '}\"',
        ]],
            shell=True,
            name='set_robot_collision_behavior',
            output='both',
        ))

    launch_config.append(
        GroupAction(
            scoped=True,
            actions=[
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(
                        PathJoinSubstitution([
                            FindPackageShare('franka_ros2_teleop'),
                            'launch',
                            'teleop_single_robot.launch.py'
                        ])
                    ),
                    launch_arguments={
                        'arm_id': robot_config[ARM_ID_KEY],
                        'arm_prefix': robot_config[ARM_PREFIX_KEY],
                        'namespace': namespace,
                        'urdf_file': robot_config[URDF_KEY],
                        'robot_ip': robot_config[ROBOT_IP_KEY],
                        'load_gripper': str(robot_config[LOAD_GRIPPER_KEY]),
                        'use_fake_hardware': str(robot_config[FAKE_HARDWARE_KEY]),
                        'fake_sensor_commands': str(robot_config[FAKE_HARDWARE_KEY]),
                        'joint_sources': ','.join(['joint_states', 'franka_gripper/joint_states']),
                        'joint_state_rate': str(30),
                        'controller_param_file': config_file,

                        # Debug switches forwarded to teleop_single_robot.launch.py
                        'force_localhost_discovery': get_launch_value(context, 'force_localhost_discovery'),
                        'start_robot_state_publisher': get_launch_value(context, 'start_robot_state_publisher'),
                        'start_ros2_control_node': get_launch_value(context, 'start_ros2_control_node'),
                        'start_joint_state_publisher': get_launch_value(context, 'start_joint_state_publisher'),
                        'spawn_joint_state_broadcaster': get_launch_value(context, 'spawn_joint_state_broadcaster'),
                        'spawn_franka_robot_state_broadcaster': get_launch_value(context, 'spawn_franka_robot_state_broadcaster'),
                        'spawn_broadcasters_inactive': get_launch_value(context, 'spawn_broadcasters_inactive'),
                        'cm_update_rate': get_launch_value(context, 'cm_update_rate'),
                        'cm_thread_priority': get_launch_value(context, 'cm_thread_priority'),
                        'cm_lock_memory': get_launch_value(context, 'cm_lock_memory'),
                        'cm_cpu_affinity': cm_cpu,
                        'process_cpu_affinity': process_cpu,
                    }.items(),
                )
            ],
        )
    )

    if get_launch_bool(context, 'start_motion_controller_spawners'):
        controller_manager = Node(
            package='controller_manager',
            executable='spawner',
            namespace=namespace,
            arguments=[
                'move_to_start_example_controller',
                controller_name,
                '--controller-manager-timeout', '30',
                '--inactive',
                '--param-file', config_file
            ],
            parameters=[PathJoinSubstitution([
                FindPackageShare('franka_ros2_teleop'), 'config', 'teleop_controllers.yaml',
            ])],
            output='screen',
        )
        launch_config.append(controller_manager)

    return launch_config


def add_pair(pair_config, context, robot_index: int) -> tuple[List[LaunchDescriptionEntity], int]:
    """Create the launch configuration for a pair of robots (leader and follower)."""
    try:
        pair_namespace: str = pair_config['namespace']
    except KeyError:
        raise Exception(
            'You need to specify a namespace for each pair!'
        )

    base_namespace: Optional[str] = pair_config.get(BASE_NAMESPACE_KEY, None)

    leader_namespace = construct_namespace(base_namespace, pair_namespace, 'leader')
    follower_namespace = construct_namespace(base_namespace, pair_namespace, 'follower')

    launch_config = []

    if get_launch_bool(context, 'start_teleop_coordinator'):
        teleop_coordinator_node = Node(
            package='franka_ros2_teleop',
            executable='teleop_coordinator',
            arguments=[
                leader_namespace, LEADER_CONTROLLER_NAME, follower_namespace, FOLLOWER_CONTROLLER_NAME
            ],
            output='both',
        )
        launch_config.append(teleop_coordinator_node)

    leader_config = pair_config.pop('leader')
    follower_config = pair_config.pop('follower')

    # Create the launch configuration for the leader robot
    resolved_leader_config = pair_config | leader_config

    launch_config.extend(
        add_robot_launch_config(
            resolved_leader_config,
            leader_namespace,
            f'/{follower_namespace}/{LEADER_INPUT_TOPIC}',
            LEADER_CONTROLLER_NAME,
            context,
            robot_index,
        )
    )

    robot_index += 1

    # Create the launch configuration for the follower robot
    resolved_follower_config = pair_config | follower_config

    launch_config.extend(
        add_robot_launch_config(
            resolved_follower_config,
            follower_namespace,
            f'/{leader_namespace}/{FOLLOWER_INPUT_TOPIC}',
            FOLLOWER_CONTROLLER_NAME,
            context,
            robot_index,
        )
    )

    robot_index += 1

    if resolved_follower_config[LOAD_GRIPPER_KEY] and get_launch_bool(context, 'start_teleop_gripper_node'):
        teleop_gripper_node = Node(
            package='franka_ros2_teleop',
            executable='teleop_gripper_node',
            output='both',
            namespace=follower_namespace,
            remappings=[
                (
                    '~/leader/franka_gripper/joint_states',
                    f'/{leader_namespace}/franka_gripper/joint_states'
                ),
                *get_action_remapping(
                    '~/leader/franka_gripper/homing', f'/{leader_namespace}/franka_gripper/homing'
                ),
                *get_action_remapping(
                    '~/follower/franka_gripper/homing',
                    f'/{follower_namespace}/franka_gripper/homing'
                ),
                *get_action_remapping(
                    '~/follower/franka_gripper/grasp',
                    f'/{follower_namespace}/franka_gripper/grasp'
                ),
                *get_action_remapping(
                    '~/follower/franka_gripper/move',
                    f'/{follower_namespace}/franka_gripper/move'
                ),
            ],
        )
        launch_config.append(teleop_gripper_node)

    return launch_config, robot_index


def generate_launch_configuration_for_all_robots(context) -> List[LaunchDescriptionEntity]:
    """
    Generate the launch configuration for all robots.

    Configuration is based on the provided robot configuration file.
    """
    config_file = LaunchConfiguration('robot_config_file').perform(context)
    base_config = load_yaml(config_file)

    pairs = base_config.pop('pairs', None)

    assert pairs, 'You need to add teleoperation pairs (leader and follower) to your config file!'

    launch_config = []

    resolved_base_config = default_parameters | base_config

    robot_index = 0

    for pair_config in pairs:

        resolved_pair_config = resolved_base_config | pair_config

        pair_launch_config, robot_index = add_pair(resolved_pair_config, context, robot_index)
        launch_config.extend(pair_launch_config)

    return launch_config


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_config_file',
            default_value=PathJoinSubstitution([
                FindPackageShare('franka_ros2_teleop'), 'config', 'fr3_teleop_config.yaml'
            ]),
            description='Path to the robot configuration file to load',
        ),

        # Parent-level debug switches.
        DeclareLaunchArgument('start_teleop_coordinator', default_value='true'),
        DeclareLaunchArgument('start_teleop_gripper_node', default_value='true'),
        DeclareLaunchArgument('start_motion_controller_spawners', default_value='true'),
        DeclareLaunchArgument('start_collision_behavior_setup', default_value='true'),

        # Arguments forwarded to teleop_single_robot.launch.py.
        DeclareLaunchArgument('force_localhost_discovery', default_value='false'),
        DeclareLaunchArgument('start_robot_state_publisher', default_value='true'),
        DeclareLaunchArgument('start_ros2_control_node', default_value='true'),
        DeclareLaunchArgument('start_joint_state_publisher', default_value='true'),
        DeclareLaunchArgument('spawn_joint_state_broadcaster', default_value='true'),
        DeclareLaunchArgument('spawn_franka_robot_state_broadcaster', default_value='true'),
        DeclareLaunchArgument('spawn_broadcasters_inactive', default_value='false'),

        # Realtime placement. If *_start is set, robot N gets start+N.
        DeclareLaunchArgument('cm_update_rate', default_value=''),
        DeclareLaunchArgument('cm_thread_priority', default_value=''),
        DeclareLaunchArgument('cm_lock_memory', default_value=''),
        DeclareLaunchArgument('cm_cpu_affinity_start', default_value=''),
        DeclareLaunchArgument('process_cpu_affinity_start', default_value=''),

        OpaqueFunction(function=generate_launch_configuration_for_all_robots),
    ])
