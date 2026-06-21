import math
from rigid_body_interpolation import (
    Quaternion, Pose, Trajectory,
    compress_trajectory, print_compression_report, CompressedTrajectory
)


def test_simple_compression():
    print("=== Test 1: 简单匀速直线运动压缩 ===")

    n = 100
    timestamps = [float(i) for i in range(n)]
    poses = []
    for i in range(n):
        t = float(i)
        x = t * 0.5
        y = 0.0
        z = 0.0
        q = Quaternion(1, 0, 0, 0)
        poses.append(Pose([x, y, z], q))

    print(f"原始帧数: {n}")
    print("位置: 匀速直线 v=0.5")
    print("朝向: 恒定向")

    comp_ts, comp_poses, report = compress_trajectory(
        timestamps, poses,
        pos_tolerance=0.01,
        ori_tolerance_deg=0.5,
        tension=0.0,
        sample_density=5
    )

    print_compression_report(report)
    print()


def test_sinusoidal_compression():
    print("=== Test 2: 正弦曲线运动压缩 ===")

    n = 200
    timestamps = [i * 0.1 for i in range(n)]
    poses = []

    for i in range(n):
        t = timestamps[i]
        x = t
        y = math.sin(t) * 2.0
        z = 0.0
        angle = math.sin(t * 0.5) * 0.5
        q = Quaternion.from_axis_angle([0, 0, 1], angle)
        poses.append(Pose([x, y, z], q))

    print(f"原始帧数: {n}")
    print("位置: sin 曲线，幅度 2")
    print("朝向: Z 轴摆动，幅度 ~28.6°")

    for tol_pos, tol_ori in [(0.1, 2.0), (0.01, 0.5), (0.001, 0.1)]:
        print(f"\n--- 容限: 位置={tol_pos}, 朝向={tol_ori}° ---")
        comp_ts, comp_poses, report = compress_trajectory(
            timestamps, poses,
            pos_tolerance=tol_pos,
            ori_tolerance_deg=tol_ori,
            tension=0.0,
            sample_density=5
        )
        print(f"  压缩后: {report['compressed_frames']} 帧 "
              f"(减少 {report['compression_percent']:.1f}%)")
        print(f"  最大位置误差: {report['max_position_error']:.6f}")
        print(f"  最大朝向误差: {report['max_orientation_error_deg']:.4f}°")

    print()


def test_CompressedTrajectory_class():
    print("=== Test 3: CompressedTrajectory 类 ===")

    n = 50
    timestamps = [float(i) * 0.2 for i in range(n)]
    poses = []
    for i in range(n):
        t = timestamps[i]
        x = math.cos(t)
        y = math.sin(t)
        z = t * 0.1
        q = Quaternion.from_axis_angle([1, 0, 0], t * 0.3)
        poses.append(Pose([x, y, z], q))

    ct = CompressedTrajectory(
        timestamps, poses,
        pos_tolerance=0.05,
        ori_tolerance_deg=2.0,
        tension=0.1
    )

    ct.print_report()

    print("\n查询若干时间点:")
    for t in [0.0, 1.0, 3.0, 5.0, 9.8]:
        pose = ct.get_pose(t)
        lin_vel, ang_vel = ct.get_velocity(t)
        print(f"  t={t:.1f}: pos=({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f}), "
              f"|v|={math.sqrt(sum(v**2 for v in lin_vel)):.3f}")

    print()


def test_compression_accuracy():
    print("=== Test 4: 压缩后插值精度验证 ===")

    n = 100
    timestamps = [i * 0.1 for i in range(n)]
    poses = []
    for i in range(n):
        t = timestamps[i]
        x = t * 0.5 + 0.1 * math.sin(t * 3)
        y = math.cos(t * 0.7)
        z = math.sin(t * 0.5) * 0.5
        q = Quaternion.from_euler(
            math.sin(t * 0.3) * 0.2,
            math.cos(t * 0.5) * 0.1,
            math.sin(t * 0.2) * 0.3
        )
        poses.append(Pose([x, y, z], q))

    orig_traj = Trajectory(timestamps, poses, tension=0.0)

    comp = CompressedTrajectory(
        timestamps, poses,
        pos_tolerance=0.02,
        ori_tolerance_deg=1.0,
        tension=0.0
    )

    sample_times = [t * 0.05 for t in range(200)]

    max_pos_err = 0.0
    max_ori_err = 0.0
    max_pos_t = 0
    max_ori_t = 0

    for t in sample_times:
        if t < timestamps[0] or t > timestamps[-1]:
            continue

        orig_pose = orig_traj.get_pose(t)
        comp_pose = comp.get_pose(t)

        pos_err = math.sqrt(
            (orig_pose.x - comp_pose.x) ** 2 +
            (orig_pose.y - comp_pose.y) ** 2 +
            (orig_pose.z - comp_pose.z) ** 2
        )

        dot = orig_pose.orientation.normalize().dot(comp_pose.orientation.normalize())
        dot = max(-1.0, min(1.0, abs(dot)))
        ori_err = 2.0 * math.degrees(math.acos(dot))

        if pos_err > max_pos_err:
            max_pos_err = pos_err
            max_pos_t = t
        if ori_err > max_ori_err:
            max_ori_err = ori_err
            max_ori_t = t

    print(f"原始帧数: {n}")
    print(f"压缩后帧数: {comp.report['compressed_frames']} "
          f"({comp.report['compression_percent']:.1f}% 压缩)")
    print()
    print(f"最大位置误差: {max_pos_err:.6f} (容限 0.02) @ t={max_pos_t:.2f}")
    print(f"最大朝向误差: {max_ori_err:.4f}° (容限 1.0°) @ t={max_ori_t:.2f}")

    if max_pos_err <= 0.02 * 1.05:
        print("  [PASS] 位置误差在容限内 (5% 余量)")
    else:
        print("  [FAIL] 位置误差超出容限!")

    if max_ori_err <= 1.0 * 1.05:
        print("  [PASS] 朝向误差在容限内 (5% 余量)")
    else:
        print("  [FAIL] 朝向误差超出容限!")

    print()


def test_corner_case_compression():
    print("=== Test 5: 边界情况 ===")

    print("两帧轨迹 (无法压缩):")
    ts = [0.0, 1.0]
    ps = [Pose([0, 0, 0], Quaternion(1, 0, 0, 0)),
          Pose([1, 1, 1], Quaternion.from_axis_angle([1, 0, 0], 1.0))]
    comp_ts, comp_poses, rep = compress_trajectory(ts, ps, 0.001, 0.1)
    print(f"  原始: 2, 压缩后: {rep['compressed_frames']}")

    print("\n单帧轨迹 (compress_trajectory):")
    try:
        comp_ts2, comp_poses2, rep2 = compress_trajectory([0.0], [ps[0]], 0.01, 0.5)
        print(f"  原始: 1, 压缩后: {rep2['compressed_frames']}")
    except Exception as e:
        print(f"  异常: {type(e).__name__}: {e}")

    print("\n单帧轨迹 (CompressedTrajectory 类):")
    try:
        ct = CompressedTrajectory([0.0], [ps[0]], 0.01, 0.5)
        print(f"  原始: 1, 压缩后: {ct.report['compressed_frames']}")
        pose = ct.get_pose(0.0)
        print(f"  查询 t=0: pos={pose.position}")
    except Exception as e:
        print(f"  异常: {type(e).__name__}: {e}")

    print()


def main():
    test_simple_compression()
    test_sinusoidal_compression()
    test_CompressedTrajectory_class()
    test_compression_accuracy()
    test_corner_case_compression()

    print("=== 所有压缩测试完成 ===")


if __name__ == '__main__':
    main()
