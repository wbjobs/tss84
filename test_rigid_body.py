import math
from rigid_body_interpolation import Quaternion, slerp, CubicSpline, Trajectory, Pose


def test_quaternion_basic():
    print("=== Test Quaternion Basic Operations ===")
    q1 = Quaternion(1, 0, 0, 0)
    q2 = Quaternion.from_axis_angle([0, 0, 1], math.pi / 2)

    print(f"Identity quaternion: {q1}")
    print(f"90-degree Z rotation: {q2}")
    print(f"q2 norm: {q2.norm():.6f}")
    print(f"q2 normalized: {q2.normalize()}")

    q_mul = q2 * q2
    print(f"q2 * q2 (180-degree Z): {q_mul}")

    q_conj = q2.conjugate()
    print(f"q2 conjugate: {q_conj}")

    vec = [1, 0, 0]
    rotated = q2.rotate(vec)
    print(f"Rotate [1,0,0] by 90deg Z: [{rotated[0]:.6f}, {rotated[1]:.6f}, {rotated[2]:.6f}]")

    euler = q2.to_euler()
    print(f"q2 to euler (rad): [{euler[0]:.6f}, {euler[1]:.6f}, {euler[2]:.6f}]")
    print()


def test_slerp():
    print("=== Test Slerp ===")
    q1 = Quaternion(1, 0, 0, 0)
    q2 = Quaternion.from_axis_angle([0, 0, 1], math.pi / 2)

    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        q = slerp(q1, q2, t)
        euler = q.to_euler()
        print(f"t={t:.2f}: yaw={euler[2] * 180 / math.pi:.2f} deg, quat={q}")

    print()


def test_cubic_spline():
    print("=== Test Cubic Spline ===")
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [0.0, 1.0, 0.0, -1.0, 0.0]

    spline = CubicSpline(x, y, bc_type='natural')

    print("Position interpolation:")
    for t in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        val = spline(t)
        vel = spline(t, order=1)
        acc = spline(t, order=2)
        print(f"  t={t:.1f}: y={val:.6f}, v={vel:.6f}, a={acc:.6f}")

    print()


def test_trajectory():
    print("=== Test Trajectory ===")

    timestamps = [0.0, 1.0, 2.0, 3.0, 4.0]

    positions = [
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 0.0],
        [2.0, 0.0, 1.0],
        [1.0, -1.0, 2.0],
        [0.0, 0.0, 0.0]
    ]

    orientations = [
        Quaternion(1, 0, 0, 0),
        Quaternion.from_axis_angle([0, 0, 1], math.pi / 4),
        Quaternion.from_axis_angle([0, 1, 0], math.pi / 2),
        Quaternion.from_axis_angle([1, 0, 0], math.pi / 3),
        Quaternion(1, 0, 0, 0)
    ]

    poses = [Pose(p, o) for p, o in zip(positions, orientations)]

    trajectory = Trajectory(timestamps, poses, bc_type='natural')

    print("Sampled trajectory (every 0.5s):")
    sample_times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

    for t in sample_times:
        pose = trajectory.get_pose(t)
        lin_vel, ang_vel = trajectory.get_velocity(t)
        lin_acc, ang_acc = trajectory.get_acceleration(t)

        print(f"\nt = {t:.1f}s:")
        print(f"  Position: [{pose.x:.6f}, {pose.y:.6f}, {pose.z:.6f}]")
        print(f"  Orientation: {pose.orientation}")
        print(f"  Linear Velocity: [{lin_vel[0]:.6f}, {lin_vel[1]:.6f}, {lin_vel[2]:.6f}]")
        print(f"  Angular Velocity: [{ang_vel[0]:.6f}, {ang_vel[1]:.6f}, {ang_vel[2]:.6f}]")
        print(f"  Linear Acceleration: [{lin_acc[0]:.6f}, {lin_acc[1]:.6f}, {lin_acc[2]:.6f}]")
        print(f"  Angular Acceleration: [{ang_acc[0]:.6f}, {ang_acc[1]:.6f}, {ang_acc[2]:.6f}]")

    print()


def test_circular_motion():
    print("=== Test Circular Motion (Sanity Check) ===")

    import math

    n_points = 10
    timestamps = [float(i) for i in range(n_points)]
    omega = 2 * math.pi / (n_points - 1)

    poses = []
    for i in range(n_points):
        t = float(i)
        angle = omega * t
        x = math.cos(angle)
        y = math.sin(angle)
        z = 0.0

        q = Quaternion.from_axis_angle([0, 0, 1], angle)
        poses.append(Pose([x, y, z], q))

    trajectory = Trajectory(timestamps, poses, bc_type='not-a-knot')

    print("Mid-point velocity check (should be ~tangential):")
    t_mid = (n_points - 1) / 2.0
    pose = trajectory.get_pose(t_mid)
    lin_vel, ang_vel = trajectory.get_velocity(t)

    pos_norm = math.sqrt(pose.x ** 2 + pose.y ** 2)
    vel_norm = math.sqrt(lin_vel[0] ** 2 + lin_vel[1] ** 2)
    dot_product = pose.x * lin_vel[0] + pose.y * lin_vel[1]

    print(f"  Position norm: {pos_norm:.6f} (should be ~1.0)")
    print(f"  Velocity norm: {vel_norm:.6f} (should be ~{omega:.6f})")
    print(f"  Pos-Vel dot product: {dot_product:.6f} (should be ~0 for circular motion)")
    print(f"  Angular velocity Z: {ang_vel[2]:.6f} (should be ~{omega:.6f})")

    print()


def test_sample_api():
    print("=== Test Sample API ===")

    timestamps = [0.0, 1.0, 2.0]
    positions = [[0, 0, 0], [1, 1, 1], [2, 0, 0]]
    orientations = [
        Quaternion(1, 0, 0, 0),
        Quaternion.from_axis_angle([1, 0, 0], math.pi / 2),
        Quaternion.from_axis_angle([0, 1, 0], math.pi)
    ]
    poses = [Pose(p, o) for p, o in zip(positions, orientations)]

    trajectory = Trajectory(timestamps, poses)

    sample_times = [0.0, 0.5, 1.0, 1.5, 2.0]
    sample_results = trajectory.sample_with_derivatives(sample_times)

    print("Sample with derivatives:")
    for result in sample_results:
        print(f"\n  Time: {result['time']:.2f}s")
        print(f"    Position: [{result['pose'].x:.3f}, {result['pose'].y:.3f}, {result['pose'].z:.3f}]")
        print(f"    Linear Vel: [{result['linear_velocity'][0]:.3f}, {result['linear_velocity'][1]:.3f}, {result['linear_velocity'][2]:.3f}]")
        print(f"    Angular Vel: [{result['angular_velocity'][0]:.3f}, {result['angular_velocity'][1]:.3f}, {result['angular_velocity'][2]:.3f}]")

    print()


def main():
    test_quaternion_basic()
    test_slerp()
    test_cubic_spline()
    test_trajectory()
    test_circular_motion()
    test_sample_api()

    print("All tests completed!")


if __name__ == '__main__':
    main()
