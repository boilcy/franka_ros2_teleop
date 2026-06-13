#!/usr/bin/env python3
"""Estimate a static load correction from Franka robot_state rosbag2 data."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pinocchio as pin
from rclpy.serialization import deserialize_message
import rosbag2_py
from rosidl_runtime_py.utilities import get_message
from scipy.optimize import least_squares
import xacro
import yaml


DEFAULT_BAG_DIR = Path('data/bags_of_right')
DEFAULT_BAG_DIR_BY_SIDE = {
    'left': Path('data/bags_of_left'),
    'right': Path('data/bags_of_right'),
}
ROBOT_STATE_TYPE = 'franka_msgs/msg/FrankaRobotState'
DEFAULT_XACRO = Path(
    '/home/user/franka_ros2_ws/src/franka_description/robots/'
    'fr3v2/fr3v2.urdf.xacro'
)
DEFAULT_PNP_XACRO = Path(
    '/home/user/franka_ros2_ws/src/pnp_dual_fr3_description/robots/'
    'pnp_dual_fr3/pnp_dual_fr3.urdf.xacro'
)


@dataclass
class PoseSample:
    bag: str
    q: np.ndarray
    tau_ext: np.ndarray
    dq_rms: float
    tau_std_mean: float
    message_count: int
    inertia_ee: np.ndarray
    inertia_load: np.ndarray
    inertia_total: np.ndarray


def inertia_to_array(inertia: Any) -> np.ndarray:
    return np.array(
        [
            inertia.m,
            inertia.com.x,
            inertia.com.y,
            inertia.com.z,
            inertia.ixx,
            inertia.ixy,
            inertia.ixz,
            inertia.iyy,
            inertia.iyz,
            inertia.izz,
        ],
        dtype=float,
    )


def find_bags(path: Path) -> list[Path]:
    if (path / 'metadata.yaml').exists():
        return [path]
    return sorted(p.parent for p in path.rglob('metadata.yaml'))


def discover_robot_state_topic(bags: list[Path]) -> str:
    topics = set()
    for bag in bags:
        reader = rosbag2_py.SequentialReader()
        reader.open(
            rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'),
            rosbag2_py.ConverterOptions(
                input_serialization_format='cdr',
                output_serialization_format='cdr',
            ),
        )
        for topic_metadata in reader.get_all_topics_and_types():
            if topic_metadata.type == ROBOT_STATE_TYPE:
                topics.add(topic_metadata.name)

    if not topics:
        raise RuntimeError(f'No {ROBOT_STATE_TYPE} topic found in the selected bags.')
    if len(topics) > 1:
        topic_list = ', '.join(sorted(topics))
        raise RuntimeError(
            'Multiple FrankaRobotState topics found. '
            f'Pass --topic explicitly. Topics: {topic_list}'
        )
    return topics.pop()


def read_pose_samples(
    bags: list[Path], topic: str, max_joint_velocity: float
) -> list[PoseSample]:
    msg_type = get_message(ROBOT_STATE_TYPE)
    samples = []

    for bag in bags:
        reader = rosbag2_py.SequentialReader()
        reader.open(
            rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'),
            rosbag2_py.ConverterOptions(
                input_serialization_format='cdr',
                output_serialization_format='cdr',
            ),
        )

        qs = []
        dqs = []
        taus = []
        inertias_ee = []
        inertias_load = []
        inertias_total = []

        while reader.has_next():
            name, data, _ = reader.read_next()
            if name != topic:
                continue
            msg = deserialize_message(data, msg_type)
            q = np.array(msg.measured_joint_state.position, dtype=float)
            dq = np.array(msg.measured_joint_state.velocity, dtype=float)
            tau = np.array(msg.tau_ext_hat_filtered.effort, dtype=float)
            if q.size != 7 or dq.size != 7 or tau.size != 7:
                continue
            if np.max(np.abs(dq)) > max_joint_velocity:
                continue

            qs.append(q)
            dqs.append(dq)
            taus.append(tau)
            inertias_ee.append(inertia_to_array(msg.inertia_ee.inertia))
            inertias_load.append(inertia_to_array(msg.inertia_load.inertia))
            inertias_total.append(inertia_to_array(msg.inertia_total.inertia))

        if not qs:
            continue

        q_array = np.array(qs)
        dq_array = np.array(dqs)
        tau_array = np.array(taus)
        samples.append(
            PoseSample(
                bag=bag.name,
                q=q_array.mean(axis=0),
                tau_ext=tau_array.mean(axis=0),
                dq_rms=float(np.sqrt(np.mean(dq_array * dq_array))),
                tau_std_mean=float(np.mean(tau_array.std(axis=0))),
                message_count=len(qs),
                inertia_ee=np.array(inertias_ee).mean(axis=0),
                inertia_load=np.array(inertias_load).mean(axis=0),
                inertia_total=np.array(inertias_total).mean(axis=0),
            )
        )

    return samples


def build_model_from_xacro(xacro_path: Path, robot_type: str) -> pin.Model:
    urdf_xml = xacro.process_file(
        str(xacro_path),
        mappings={
            'robot_type': robot_type,
            'hand': 'false',
            'ros2_control': 'false',
            'gazebo': 'false',
        },
    ).toxml()
    return pin.buildModelFromXML(urdf_xml)


def build_mount_model(args: argparse.Namespace) -> pin.Model:
    urdf_xml = xacro.process_file(
        str(args.mount_xacro),
        mappings={
            'robot_types': args.mount_robot_types,
            'arm_prefixes': args.mount_arm_prefixes,
            'mounting_type': args.mounting_type,
            'hand': 'false',
            'ros2_control': 'false',
            'gazebo': 'false',
        },
    ).toxml()
    return pin.buildModelFromXML(urdf_xml)


def mounted_gravity(args: argparse.Namespace) -> tuple[np.ndarray, dict[str, Any] | None]:
    gravity_world = np.array(args.gravity_world, dtype=float)
    if args.pnp_side and args.mount_xacro is None:
        args.mount_xacro = DEFAULT_PNP_XACRO
    if args.pnp_side and args.mount_frame is None:
        args.mount_frame = f'{args.pnp_side}_{args.robot_type}_link0'
    if args.mount_xacro is None and args.mount_frame is None:
        return gravity_world, None
    if args.mount_xacro is None or args.mount_frame is None:
        raise RuntimeError('--mount-xacro and --mount-frame must be provided together.')

    model = build_mount_model(args)
    frame_id = model.getFrameId(args.mount_frame)
    if frame_id >= len(model.frames):
        raise RuntimeError(
            f'Mount frame {args.mount_frame!r} was not found in the mount model.'
        )
    data = model.createData()
    pin.forwardKinematics(model, data, pin.neutral(model))
    pin.updateFramePlacements(model, data)
    rotation_world_mount = data.oMf[frame_id].rotation
    gravity_in_robot_base = rotation_world_mount.T @ gravity_world
    mount_info = {
        'mount_xacro': str(args.mount_xacro),
        'mount_frame': args.mount_frame,
        'mounting_type': args.mounting_type,
        'robot_types': args.mount_robot_types,
        'arm_prefixes': args.mount_arm_prefixes,
    }
    return gravity_in_robot_base, mount_info


def payload_regressor(
    model: pin.Model,
    data: pin.Data,
    frame_id: int,
    q: np.ndarray,
    gravity: np.ndarray,
) -> np.ndarray:
    pin.computeJointJacobians(model, data, q)
    pin.framesForwardKinematics(model, data, q)

    jacobian = pin.getFrameJacobian(
        model, data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )
    linear_jacobian = jacobian[:3, :]
    angular_jacobian = jacobian[3:, :]
    rotation = data.oMf[frame_id].rotation

    regressor = np.zeros((7, 4))
    regressor[:, 0] = linear_jacobian.T @ gravity
    for axis in range(3):
        regressor[:, axis + 1] = angular_jacobian.T @ np.cross(
            rotation[:, axis], gravity
        )
    return regressor


def design_matrix(regressors: np.ndarray, use_joint_offsets: bool) -> np.ndarray:
    pose_count = regressors.shape[0]
    parameter_count = 11 if use_joint_offsets else 4
    rows = []
    for pose_index in range(pose_count):
        for joint_index in range(7):
            row = np.zeros(parameter_count)
            row[:4] = regressors[pose_index, joint_index]
            if use_joint_offsets:
                row[4 + joint_index] = 1.0
            rows.append(row)
    return np.array(rows)


def fit_load(
    samples: list[PoseSample],
    model: pin.Model,
    frame_name: str,
    tau_sign: float,
    use_joint_offsets: bool,
    robust_f_scale: float,
    gravity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame_id = model.getFrameId(frame_name)
    if frame_id >= len(model.frames):
        raise RuntimeError(
            f'Frame {frame_name!r} was not found in the robot model.'
        )

    data = model.createData()
    regressors = np.array(
        [
            payload_regressor(model, data, frame_id, sample.q, gravity)
            for sample in samples
        ]
    )
    measured = tau_sign * np.array([sample.tau_ext for sample in samples])
    design = design_matrix(regressors, use_joint_offsets)
    target = measured.reshape(-1)

    initial = np.zeros(design.shape[1])
    initial[0] = 0.4
    result = least_squares(
        lambda x: design @ x - target,
        initial,
        loss='soft_l1',
        f_scale=robust_f_scale,
    )
    estimate = result.x
    fitted = (design @ estimate).reshape(len(samples), 7)
    residual = measured - fitted
    return estimate, regressors, measured, fitted, residual


def leave_one_out(
    samples: list[PoseSample],
    model: pin.Model,
    frame_name: str,
    tau_sign: float,
    use_joint_offsets: bool,
    robust_f_scale: float,
    gravity: np.ndarray,
) -> np.ndarray:
    estimates = []
    for leave_index in range(len(samples)):
        subset = [
            sample for index, sample in enumerate(samples) if index != leave_index
        ]
        estimate, _, _, _, _ = fit_load(
            subset,
            model,
            frame_name,
            tau_sign,
            use_joint_offsets,
            robust_f_scale,
            gravity,
        )
        payload = estimate[:4]
        mass = payload[0]
        com = payload[1:] / mass if abs(mass) > 1e-9 else np.full(3, np.nan)
        estimates.append(np.r_[mass, com])
    return np.array(estimates)


def to_list(array: np.ndarray, digits: int = 8) -> list[float]:
    return [round(float(value), digits) for value in array.tolist()]


def build_report(
    args: argparse.Namespace,
    samples: list[PoseSample],
    estimate: np.ndarray,
    measured: np.ndarray,
    residual: np.ndarray,
    loo: np.ndarray,
    gravity: np.ndarray,
    mount_info: dict[str, Any] | None,
) -> dict[str, Any]:
    payload = estimate[:4]
    joint_offsets = estimate[4:] if estimate.size > 4 else np.zeros(7)
    mass = float(payload[0])
    com = payload[1:] / mass if abs(mass) > 1e-9 else np.full(3, np.nan)

    ee = samples[0].inertia_ee
    load = samples[0].inertia_load
    total = samples[0].inertia_total
    corrected_total_mass = total[0] + mass
    corrected_total_moment = total[0] * total[1:4] + payload[1:]
    corrected_total_com = corrected_total_moment / corrected_total_mass

    warnings = []
    joint_1_rms = float(np.sqrt(np.mean(measured[:, 0] * measured[:, 0])))
    gravity_has_little_base_xy = np.linalg.norm(gravity[:2]) < 0.05
    if gravity_has_little_base_xy and joint_1_rms > 0.25:
        warnings.append(
            'joint1 has nonzero residual torque; pure gravity load cannot '
            'explain joint1 torque'
        )
    if float(np.sqrt(np.mean(residual * residual))) > 0.75:
        warnings.append(
            'remaining residual is still significant; check cable forces, '
            'friction, contacts, and finger posture'
        )

    return {
        'source': {
            'side': args.side,
            'bag_dir': str(args.bag_dir),
            'topic': args.topic,
            'pose_count': len(samples),
            'frame': args.frame,
            'xacro': str(args.xacro),
            'gravity_in_robot_base_m_s2': to_list(gravity, 8),
            'mount': mount_info,
        },
        'fit': {
            'model': 'payload gravity regressor plus constant joint torque offsets',
            'tau_sign': args.tau_sign,
            'equation': (
                'tau_sign * tau_ext = payload_gravity(q, mass, '
                'mass_times_com) + joint_offsets'
            ),
            'robust_loss': 'soft_l1',
            'robust_f_scale': args.robust_f_scale,
            'rms_before_nm': round(float(np.sqrt(np.mean(measured * measured))), 6),
            'rms_after_nm': round(float(np.sqrt(np.mean(residual * residual))), 6),
            'residual_joint_rms_nm': to_list(
                np.sqrt(np.mean(residual * residual, axis=0)), 6
            ),
            'joint_offsets_nm': to_list(joint_offsets, 6),
            'leave_one_out_mean_mass_com': to_list(loo.mean(axis=0), 6),
            'leave_one_out_std_mass_com': to_list(loo.std(axis=0), 6),
            'warnings': warnings,
        },
        'current_fci_configuration': {
            'end_effector_mass_kg': round(float(ee[0]), 8),
            'end_effector_com_m': to_list(ee[1:4], 8),
            'load_mass_kg': round(float(load[0]), 8),
            'load_com_m': to_list(load[1:4], 8),
            'total_mass_kg': round(float(total[0]), 8),
            'total_com_m': to_list(total[1:4], 8),
        },
        'estimated_correction_load_for_set_load': {
            'mass_kg': round(mass, 8),
            'center_of_mass_m': to_list(com, 8),
            'first_moment_kg_m': to_list(payload[1:], 8),
            'load_inertia_column_major_kg_m2': [0.0] * 9,
        },
        'estimated_total_after_correction': {
            'mass_kg': round(float(corrected_total_mass), 8),
            'center_of_mass_m': to_list(corrected_total_com, 8),
        },
        'ros2_service_request': {
            'service_type': 'franka_msgs/srv/SetLoad',
            'request': {
                'mass': round(mass, 8),
                'center_of_mass': to_list(com, 8),
                'load_inertia': [0.0] * 9,
            },
        },
        'per_bag': [
            {
                'bag': sample.bag,
                'message_count': sample.message_count,
                'dq_rms_rad_s': round(sample.dq_rms, 8),
                'tau_ext_mean_nm': to_list(sample.tau_ext, 6),
                'tau_ext_std_mean_nm': round(sample.tau_std_mean, 6),
                'fit_residual_rms_nm': round(
                    float(np.sqrt(np.mean(residual[index] * residual[index]))), 6
                ),
                'fit_residual_nm': to_list(residual[index], 6),
            }
            for index, sample in enumerate(samples)
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Estimate Franka follower tool/load mass and COM from static bags.',
    )
    parser.add_argument(
        '--side',
        choices=['left', 'right'],
        help=(
            'Convenience selector for PnP dual-arm calibration. '
            'Sets --pnp-side and defaults bag/output paths to data/bags_of_<side>.'
        ),
    )
    parser.add_argument('--bag-dir', type=Path)
    parser.add_argument(
        '--topic',
        help='FrankaRobotState topic. If omitted, the script auto-detects one topic.',
    )
    parser.add_argument('--xacro', type=Path, default=DEFAULT_XACRO)
    parser.add_argument('--robot-type', default='fr3v2')
    parser.add_argument('--frame', default='fr3v2_link8')
    parser.add_argument('--gravity-world', type=float, nargs=3, default=[0.0, 0.0, -9.81])
    parser.add_argument('--pnp-side', choices=['left', 'right'])
    parser.add_argument('--mount-xacro', type=Path)
    parser.add_argument('--mount-frame')
    parser.add_argument('--mounting-type', default='dual_arm_45')
    parser.add_argument('--mount-robot-types', default="['fr3v2','fr3v2']")
    parser.add_argument('--mount-arm-prefixes', default="['left','right']")
    parser.add_argument('--max-joint-velocity', type=float, default=0.01)
    parser.add_argument('--tau-sign', type=float, default=-1.0)
    parser.add_argument('--robust-f-scale', type=float, default=0.25)
    parser.add_argument('--without-joint-offsets', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.side:
        if args.bag_dir is None:
            args.bag_dir = DEFAULT_BAG_DIR_BY_SIDE[args.side]
        if args.output is None:
            args.output = args.bag_dir / f'payload_estimate_{args.side}.yaml'
        if args.pnp_side is None:
            args.pnp_side = args.side
    elif args.bag_dir is None:
        args.bag_dir = DEFAULT_BAG_DIR

    return args


def main() -> int:
    args = resolve_args(parse_args())
    bags = find_bags(args.bag_dir)
    if not bags:
        raise RuntimeError(f'No rosbag2 metadata.yaml files found under {args.bag_dir}.')
    if args.topic is None:
        args.topic = discover_robot_state_topic(bags)

    samples = read_pose_samples(bags, args.topic, args.max_joint_velocity)
    if len(samples) < 4:
        raise RuntimeError(f'Need at least 4 static poses, found {len(samples)}.')

    model = build_model_from_xacro(args.xacro, args.robot_type)
    gravity, mount_info = mounted_gravity(args)
    estimate, _, measured, _, residual = fit_load(
        samples,
        model,
        args.frame,
        args.tau_sign,
        not args.without_joint_offsets,
        args.robust_f_scale,
        gravity,
    )
    loo = leave_one_out(
        samples,
        model,
        args.frame,
        args.tau_sign,
        not args.without_joint_offsets,
        args.robust_f_scale,
        gravity,
    )
    report = build_report(
        args, samples, estimate, measured, residual, loo, gravity, mount_info
    )

    output = yaml.safe_dump(report, sort_keys=False, allow_unicode=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')
    print(output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
