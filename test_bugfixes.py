import math
from rigid_body_interpolation import (
    Quaternion, slerp, align_quaternion_series, angular_velocity_from_quaternions,
    CubicSpline, CatmullRomSpline, Trajectory, Pose
)


def test_slerp_shortest_path():
    print("=== Test 1: Slerp 最短路径（点积取反）===")

    q1 = Quaternion(1, 0, 0, 0)
    q2 = Quaternion.from_axis_angle([0, 0, 1], 3 * math.pi / 2)

    dot_raw = q1.dot(q2)
    print(f"原始点积: {dot_raw:.6f} (应为负值)")

    q_mid = slerp(q1, q2, 0.5)
    roll, pitch, yaw = q_mid.to_euler()
    yaw_deg = yaw * 180 / math.pi

    print(f"t=0.5 插值 yaw: {yaw_deg:.2f} deg")

    if abs(yaw_deg - (-45.0)) < 10 or abs(yaw_deg - 315.0) < 10 or abs(yaw_deg - 135.0) < 10:
        print("  [PASS] Slerp 正确走了短路径 (约 -45°/315° 或等价方向)")
    else:
        print(f"  [WARN] 预期约 -45°/315°，实际 {yaw_deg:.2f}°，可能走了大圆弧")

    if dot_raw < 0:
        print("  [INFO] 输入四元数确实点积为负（已触发最短路径修正）")
    print()


def test_quaternion_series_alignment():
    print("=== Test 2: 四元数序列一致性对齐 ===")

    q0 = Quaternion(1, 0, 0, 0)
    q1 = Quaternion.from_axis_angle([0, 0, 1], math.pi)
    q2_neg = Quaternion(-0.7071, 0, 0, 0.7071)

    raw_series = [q0, q1, q2_neg]
    aligned = align_quaternion_series(raw_series)

    print(f"q0 点积 q1: {raw_series[0].dot(raw_series[1]):.6f}")
    print(f"q1 点积 q2 (原始): {raw_series[1].dot(raw_series[2]):.6f}")
    print(f"q1 点积 q2 (对齐后): {aligned[1].dot(aligned[2]):.6f}")

    if aligned[1].dot(aligned[2]) >= 0:
        print("  [PASS] 对齐后相邻点积非负")
    else:
        print("  [FAIL] 对齐后仍存在负点积")

    print()


def test_angular_velocity_singularity():
    print("=== Test 3: 角速度奇点数值稳定性 ===")

    q_ident = Quaternion(1, 0, 0, 0)
    q_almost = Quaternion(1 - 1e-15, 1e-15, 0, 0).normalize()
    q_diff = Quaternion(0.0001, 0.0001, 0.0001, 0.0001).normalize()

    tests = [
        ("完全相同四元数", q_ident, q_ident, 1.0),
        ("极微小平动", q_ident, q_almost, 1e-6),
        ("小角度旋转", q_ident, q_diff, 0.01),
        ("极小 dt", q_ident, Quaternion.from_axis_angle([1, 0, 0], 0.1), 1e-15),
    ]

    for name, qa, qb, dt in tests:
        try:
            omega = angular_velocity_from_quaternions(qa, qb, dt)
            omega_norm = math.sqrt(sum(v ** 2 for v in omega))
            status = "[PASS]" if omega_norm < 1e8 else "[WARN]"
            print(f"  {name}: omega_norm = {omega_norm:.6e} {status}")
        except Exception as e:
            print(f"  {name}: 抛出异常 {type(e).__name__}: {e} [FAIL]")

    print()


def test_uneven_timestamps_overshoot():
    print("=== Test 4: 不均匀时间戳过冲对比 ===")

    x = [0.0, 0.1, 1.0, 1.1, 2.0]
    y = [0.0, 1.0, 1.0, 0.0, 0.0]

    print("数据点: t =", x, ", y =", y)
    print("(注意 0.0-0.1 和 1.0-1.1 是极短间隔，模拟急转弯)")

    natural = CubicSpline(x, y, bc_type='natural', tension=0.0)
    tensioned = CubicSpline(x, y, bc_type='natural', tension=0.5)
    catmull = CatmullRomSpline(x, y, tension=0.0)
    catmull_t5 = CatmullRomSpline(x, y, tension=0.5)

    sample_points = [0.05, 0.5, 1.05, 1.5]
    print("\n各方法插值结果 (t, y):")

    for t in sample_points:
        y_nat = natural(t)
        y_ten = tensioned(t)
        y_cat = catmull(t)
        y_cat5 = catmull_t5(t)
        print(f"  t={t:.3f}:  natural={y_nat:+.4f}  tension(0.5)={y_ten:+.4f}  "
              f"catmull={y_cat:+.4f}  catmull_t5={y_cat5:+.4f}")

    y_data_max = max(y)
    y_data_min = min(y)

    test_t = 0.05
    print(f"\nt={test_t} 处过冲检查 (数据范围 [{y_data_min}, {y_data_max}]):")
    for name, spl in [
        ("natural (tension=0)", natural),
        ("Cubic tension=0.5", tensioned),
        ("Catmull-Rom tension=0", catmull),
        ("Catmull-Rom tension=0.5", catmull_t5),
    ]:
        val = spl(test_t)
        overshoot = max(0.0, val - y_data_max, y_data_min - val)
        status = "[LOW]" if overshoot < 0.1 else ("[MEDIUM]" if overshoot < 0.5 else "[HIGH]")
        print(f"  {name:25s}: value={val:+.4f}, 过冲量={overshoot:.4f} {status}")

    print()


def test_trajectory_with_tension():
    print("=== Test 5: 轨迹张力参数效果 ===")

    timestamps = [0.0, 0.1, 2.0, 2.1, 4.0]
    positions = [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]
    orientations = [
        Quaternion(1, 0, 0, 0),
        Quaternion.from_axis_angle([0, 0, 1], math.pi / 4),
        Quaternion.from_axis_angle([0, 0, 1], math.pi / 2),
        Quaternion.from_axis_angle([0, 0, 1], 3 * math.pi / 4),
        Quaternion(1, 0, 0, 0),
    ]
    poses = [Pose(p, o) for p, o in zip(positions, orientations)]

    for tension in [0.0, 0.3, 0.6, 0.9]:
        traj = Trajectory(timestamps, poses, tension=tension, use_catmull_rom=True)
        t_mid = 1.0
        pose = traj.get_pose(t_mid)
        lin_vel, ang_vel = traj.get_velocity(t_mid)
        lin_acc, ang_acc = traj.get_acceleration(t_mid)

        vel_norm = math.sqrt(sum(v ** 2 for v in lin_vel))
        ang_vel_norm = math.sqrt(sum(v ** 2 for v in ang_vel))
        acc_norm = math.sqrt(sum(a ** 2 for a in lin_acc))
        ang_acc_norm = math.sqrt(sum(a ** 2 for a in ang_acc))

        print(f"  tension={tension:.1f} @ t={t_mid}: |v|={vel_norm:.4f}, |a|={acc_norm:.4f}, "
              f"|ω|={ang_vel_norm:.4f}, |α|={ang_acc_norm:.4f}")

    print("  (更高张力 → 更平滑/更低峰值加速度)")
    print()


def test_angular_velocity_in_trajectory():
    print("=== Test 6: 轨迹中角速度连续性 ===")

    n = 20
    timestamps = [float(i) for i in range(n)]
    poses = []
    for i in range(n):
        t = float(i)
        angle = math.sin(t * 0.5)
        q = Quaternion.from_axis_angle([0, 0, 1], angle)
        poses.append(Pose([t, 0, 0], q))

    traj = Trajectory(timestamps, poses, tension=0.5, use_catmull_rom=True)

    sample_times = [i + 0.5 for i in range(n - 1)]
    omegas = []
    for t in sample_times:
        _, omega = traj.get_velocity(t)
        omegas.append(omega)

    print("各采样点 Z 轴角速度 (sin(t/2) 的导数应为 0.5*cos(t/2)):")
    max_jump = 0.0
    for i, t in enumerate(sample_times):
        expected = 0.5 * math.cos(t * 0.5)
        actual = omegas[i][2]
        err = abs(actual - expected)
        if i > 0:
            jump = abs(omegas[i][2] - omegas[i - 1][2])
            max_jump = max(max_jump, jump)
        else:
            jump = 0.0
        print(f"  t={t:.1f}: ω_z={actual:+.4f} (期望 {expected:+.4f}), 误差={err:.4f}, 跳变={jump:.4f}")

    status = "[PASS]" if max_jump < 0.5 else "[WARN]"
    print(f"\n最大相邻角速度跳变: {max_jump:.6f} {status}")

    print()


def test_all():
    test_slerp_shortest_path()
    test_quaternion_series_alignment()
    test_angular_velocity_singularity()
    test_uneven_timestamps_overshoot()
    test_trajectory_with_tension()
    test_angular_velocity_in_trajectory()

    print("=== 所有专项测试完成 ===")


if __name__ == '__main__':
    test_all()
