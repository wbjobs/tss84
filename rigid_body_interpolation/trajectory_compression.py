import math
from .quaternion import Quaternion, slerp, align_quaternion_series
from .spline import CubicSpline, CatmullRomSpline
from .trajectory import Pose, Trajectory


def position_distance(p1, p2):
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    dz = p1[2] - p2[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def orientation_angle(q1, q2):
    q1n = q1.normalize()
    q2n = q2.normalize()

    dot = q1n.dot(q2n)
    if dot < 0.0:
        dot = -dot
    dot = max(-1.0, min(1.0, dot))

    angle = 2.0 * math.acos(dot)
    return angle


def orientation_angle_deg(q1, q2):
    return math.degrees(orientation_angle(q1, q2))


def _slerp_pose(pose0, pose1, t):
    pos = [
        pose0.position[0] + t * (pose1.position[0] - pose0.position[0]),
        pose0.position[1] + t * (pose1.position[1] - pose0.position[1]),
        pose0.position[2] + t * (pose1.position[2] - pose0.position[2]),
    ]
    orient = slerp(pose0.orientation, pose1.orientation, t)
    return Pose(pos, orient)


def _spline_interpolate_position(timestamps, positions, t, tension=0.0):
    n = len(timestamps)
    if n < 2:
        return positions[0] if positions else [0, 0, 0]
    if t <= timestamps[0]:
        return list(positions[0])
    if t >= timestamps[-1]:
        return list(positions[-1])

    spl = CubicSpline(timestamps, [p[0] for p in positions], tension=tension)
    x = spl(t)
    spl = CubicSpline(timestamps, [p[1] for p in positions], tension=tension)
    y = spl(t)
    spl = CubicSpline(timestamps, [p[2] for p in positions], tension=tension)
    z = spl(t)
    return [x, y, z]


def compress_trajectory(
    timestamps,
    poses,
    pos_tolerance,
    ori_tolerance_deg,
    tension=0.0,
    use_catmull_rom=True,
    sample_density=10,
    method='douglas_peucker',
    refine_with_spline=True
):
    if len(timestamps) <= 2:
        report = _make_report(
            list(timestamps), list(timestamps), list(poses), list(poses),
            pos_tolerance, ori_tolerance_deg,
            tension=tension, use_catmull_rom=use_catmull_rom,
            sample_density=sample_density, method=method
        )
        return list(timestamps), list(poses), report

    if method == 'douglas_peucker':
        indices = _douglas_peucker(
            timestamps, poses, pos_tolerance, ori_tolerance_deg,
            tension, use_catmull_rom, sample_density
        )
    elif method == 'uniform':
        indices = _uniform_compress(
            timestamps, poses, pos_tolerance, ori_tolerance_deg,
            tension, use_catmull_rom, sample_density
        )
    else:
        raise ValueError(f"Unknown compression method: {method}")

    indices = sorted(set(indices))
    if len(indices) < 2:
        indices = [0, len(timestamps) - 1]

    if refine_with_spline:
        indices = _refine_with_spline(
            timestamps, poses, indices,
            pos_tolerance, ori_tolerance_deg,
            tension, use_catmull_rom, sample_density
        )

    compressed_ts = [timestamps[i] for i in indices]
    compressed_poses = [poses[i] for i in indices]

    report = _make_report(
        timestamps, compressed_ts, poses, compressed_poses,
        pos_tolerance, ori_tolerance_deg,
        tension=tension, use_catmull_rom=use_catmull_rom,
        sample_density=sample_density, method=method
    )

    return compressed_ts, compressed_poses, report


def _douglas_peucker(
    timestamps, poses, pos_tol, ori_tol_deg,
    tension, use_catmull_rom, sample_density
):
    n = len(timestamps)
    ori_tol_rad = math.radians(ori_tol_deg)

    keep = [0, n - 1]
    stack = [(0, n - 1)]

    while stack:
        start, end = stack.pop()
        if end - start <= 1:
            continue

        seg_ts = [timestamps[start], timestamps[end]]
        seg_poses = [poses[start], poses[end]]

        max_pos_err = 0.0
        max_ori_err = 0.0
        max_idx = start

        n_samples = max(2, (end - start) * sample_density)
        for i in range(start + 1, end):
            t = timestamps[i]
            alpha = (t - timestamps[start]) / (timestamps[end] - timestamps[start])

            interp_pose = _slerp_pose(poses[start], poses[end], alpha)

            pos_err = position_distance(poses[i].position, interp_pose.position)
            ori_err = orientation_angle(poses[i].orientation, interp_pose.orientation)

            if pos_err > max_pos_err or ori_err > max_ori_err:
                if pos_err > max_pos_err:
                    max_pos_err = pos_err
                if ori_err > max_ori_err:
                    max_ori_err = ori_err
                max_idx = i

        if max_pos_err > pos_tol or max_ori_err > ori_tol_rad:
            keep.append(max_idx)
            stack.append((start, max_idx))
            stack.append((max_idx, end))

    return keep


def _refine_with_spline(
    timestamps, poses, keep_indices, pos_tol, ori_tol_deg,
    tension, use_catmull_rom, sample_density, max_iterations=20
):
    n_orig = len(timestamps)
    keep = set(keep_indices)
    keep.add(0)
    keep.add(n_orig - 1)

    ori_tol_rad = math.radians(ori_tol_deg)

    traj_orig = Trajectory(timestamps, poses, tension=tension, use_catmull_rom=use_catmull_rom)

    for iteration in range(max_iterations):
        keep_list = sorted(keep)
        if len(keep_list) >= n_orig:
            break

        seg_ts = [timestamps[i] for i in keep_list]
        seg_poses = [poses[i] for i in keep_list]

        traj = Trajectory(seg_ts, seg_poses, tension=tension, use_catmull_rom=use_catmull_rom)

        max_pos_err = 0.0
        max_ori_err = 0.0
        max_err_t = 0.0

        for seg_idx in range(len(keep_list) - 1):
            t_start = timestamps[keep_list[seg_idx]]
            t_end = timestamps[keep_list[seg_idx + 1]]
            dt = t_end - t_start

            if dt < 1e-12:
                continue

            n_samples = max(5, sample_density * 2)
            for s in range(1, n_samples):
                t = t_start + dt * s / n_samples
                interp_pose = traj.get_pose(t)
                orig_pose = traj_orig.get_pose(t)

                pos_err = position_distance(interp_pose.position, orig_pose.position)
                ori_err = orientation_angle(interp_pose.orientation, orig_pose.orientation)

                if pos_err > max_pos_err or ori_err > max_ori_err:
                    if pos_err > max_pos_err:
                        max_pos_err = pos_err
                    if ori_err > max_ori_err:
                        max_ori_err = ori_err
                    max_err_t = t

        if max_pos_err <= pos_tol and max_ori_err <= ori_tol_rad:
            break

        insert_idx = _find_nearest_idx(timestamps, max_err_t)

        inserted = False
        for offset in [0, 1, -1, 2, -2]:
            candidate = insert_idx + offset
            if 0 < candidate < n_orig - 1 and candidate not in keep:
                keep.add(candidate)
                inserted = True
                break

        if not inserted:
            break

    return sorted(keep)


def _uniform_compress(
    timestamps, poses, pos_tol, ori_tol_deg,
    tension, use_catmull_rom, sample_density
):
    n = len(timestamps)
    keep = [0]
    last_kept = 0

    for i in range(1, n - 1):
        seg_ts = [timestamps[last_kept], timestamps[i]]
        seg_poses = [poses[last_kept], poses[i]]

        exceed = False
        for j in range(last_kept + 1, i):
            t = timestamps[j]
            alpha = (t - timestamps[last_kept]) / (timestamps[i] - timestamps[last_kept])

            interp_pose = _slerp_pose(poses[last_kept], poses[i], alpha)

            pos_err = position_distance(poses[j].position, interp_pose.position)
            ori_err = orientation_angle(poses[j].orientation, interp_pose.orientation)

            if pos_err > pos_tol or ori_err > math.radians(ori_tol_deg):
                exceed = True
                break

        if exceed:
            keep.append(i - 1)
            last_kept = i - 1

    keep.append(n - 1)
    return keep


def _make_report(
    orig_ts, comp_ts, orig_poses, comp_poses,
    pos_tol, ori_tol_deg,
    tension=0.0, use_catmull_rom=True, sample_density=10, method='douglas_peucker'
):
    n_orig = len(orig_ts)
    n_comp = len(comp_ts)

    removed = n_orig - n_comp
    ratio = removed / n_orig if n_orig > 0 else 0.0

    max_pos_err = 0.0
    max_pos_err_time = 0.0
    max_pos_err_idx = 0

    max_ori_err_deg = 0.0
    max_ori_err_time = 0.0
    max_ori_err_idx = 0

    traj_comp = Trajectory(comp_ts, comp_poses, tension=tension, use_catmull_rom=use_catmull_rom)

    if n_orig >= 2:
        traj_orig = Trajectory(orig_ts, orig_poses, tension=tension, use_catmull_rom=use_catmull_rom)
    else:
        traj_orig = None

    n_per_seg = max(2, sample_density)
    for i in range(len(comp_ts) - 1):
        t0 = comp_ts[i]
        t1 = comp_ts[i + 1]
        dt = t1 - t0
        n_samples = n_per_seg

        for s in range(n_samples + 1):
            t = t0 + dt * s / n_samples

            interp_pose = traj_comp.get_pose(t)

            if traj_orig is not None:
                orig_pose = traj_orig.get_pose(t)
            else:
                orig_pose = orig_poses[0] if orig_poses else interp_pose

            pos_err = position_distance(interp_pose.position, orig_pose.position)
            ori_err_deg = orientation_angle_deg(interp_pose.orientation, orig_pose.orientation)

            if pos_err > max_pos_err:
                max_pos_err = pos_err
                max_pos_err_time = t
                max_pos_err_idx = i

            if ori_err_deg > max_ori_err_deg:
                max_ori_err_deg = ori_err_deg
                max_ori_err_time = t
                max_ori_err_idx = i

    report = {
        'original_frames': n_orig,
        'compressed_frames': n_comp,
        'removed_frames': removed,
        'compression_ratio': ratio,
        'compression_percent': ratio * 100.0,
        'position_tolerance': pos_tol,
        'orientation_tolerance_deg': ori_tol_deg,
        'max_position_error': max_pos_err,
        'max_position_error_time': max_pos_err_time,
        'max_position_error_segment': max_pos_err_idx,
        'max_orientation_error_deg': max_ori_err_deg,
        'max_orientation_error_time': max_ori_err_time,
        'max_orientation_error_segment': max_ori_err_idx,
        'method': method,
        'tension': tension,
        'use_catmull_rom': use_catmull_rom,
        'sample_density': sample_density,
        'original_start_time': orig_ts[0] if orig_ts else 0.0,
        'original_end_time': orig_ts[-1] if orig_ts else 0.0,
        'duration': orig_ts[-1] - orig_ts[0] if orig_ts else 0.0,
    }

    return report


def _find_nearest_idx(timestamps, t):
    if t <= timestamps[0]:
        return 0
    if t >= timestamps[-1]:
        return len(timestamps) - 1

    low = 0
    high = len(timestamps) - 1
    while low < high:
        mid = (low + high) // 2
        if timestamps[mid] <= t:
            low = mid + 1
        else:
            high = mid
    return max(0, low - 1)


def print_compression_report(report):
    print("=" * 60)
    print("           轨迹压缩报告")
    print("=" * 60)
    print(f"  压缩方法:          {report['method']}")
    print(f"  样条张力:          {report['tension']}")
    print(f"  使用 Catmull-Rom:  {report['use_catmull_rom']}")
    print()
    print(f"  原始帧数:          {report['original_frames']}")
    print(f"  压缩后帧数:        {report['compressed_frames']}")
    print(f"  删 除 帧 数:       {report['removed_frames']}")
    print(f"  压缩比例:          {report['compression_ratio']:.4f} ({report['compression_percent']:.2f}%)")
    print()
    print(f"  起始时间:          {report['original_start_time']:.3f} s")
    print(f"  结束时间:          {report['original_end_time']:.3f} s")
    print(f"  总时长:            {report['duration']:.3f} s")
    print()
    print("--- 误差容限 ---")
    print(f"  位置容限:          {report['position_tolerance']}")
    print(f"  朝向容限:          {report['orientation_tolerance_deg']}°")
    print()
    print("--- 实际最大误差 ---")
    print(f"  最大位置误差:      {report['max_position_error']:.6f}")
    print(f"    出现时间:        {report['max_position_error_time']:.3f} s")
    print(f"    所在段索引:      {report['max_position_error_segment']}")
    print(f"  最大朝向误差:      {report['max_orientation_error_deg']:.6f}°")
    print(f"    出现时间:        {report['max_orientation_error_time']:.3f} s")
    print(f"    所在段索引:      {report['max_orientation_error_segment']}")
    print()

    pos_ok = report['max_position_error'] <= report['position_tolerance'] * 1.001
    ori_ok = report['max_orientation_error_deg'] <= report['orientation_tolerance_deg'] * 1.001
    if pos_ok and ori_ok:
        print("  [✓] 误差在容忍范围内")
    else:
        if not pos_ok:
            print("  [✗] 位置误差超出容限！")
        if not ori_ok:
            print("  [✗] 朝向误差超出容限！")
    print("=" * 60)


class CompressedTrajectory:
    def __init__(self, timestamps, poses, pos_tolerance, ori_tolerance_deg,
                 tension=0.0, use_catmull_rom=True,
                 sample_density=10, method='douglas_peucker',
                 refine_with_spline=True):
        self.original_timestamps = list(timestamps)
        self.original_poses = list(poses)
        self.pos_tolerance = pos_tolerance
        self.ori_tolerance_deg = ori_tolerance_deg
        self.tension = tension
        self.use_catmull_rom = use_catmull_rom
        self.sample_density = sample_density
        self.method = method
        self.refine_with_spline = refine_with_spline

        if len(timestamps) == 0:
            raise ValueError("At least one timestamp is required")
        if len(timestamps) == 1:
            self.compressed_timestamps = list(timestamps)
            self.compressed_poses = list(poses)
            self.report = {
                'original_frames': 1,
                'compressed_frames': 1,
                'removed_frames': 0,
                'compression_ratio': 0.0,
                'compression_percent': 0.0,
                'position_tolerance': pos_tolerance,
                'orientation_tolerance_deg': ori_tolerance_deg,
                'max_position_error': 0.0,
                'max_position_error_time': timestamps[0] if timestamps else 0.0,
                'max_position_error_segment': 0,
                'max_orientation_error_deg': 0.0,
                'max_orientation_error_time': timestamps[0] if timestamps else 0.0,
                'max_orientation_error_segment': 0,
                'method': method,
                'tension': tension,
                'use_catmull_rom': use_catmull_rom,
                'sample_density': sample_density,
                'original_start_time': timestamps[0] if timestamps else 0.0,
                'original_end_time': timestamps[0] if timestamps else 0.0,
                'duration': 0.0,
            }
            self._single_pose = poses[0] if poses else None
        else:
            comp_ts, comp_poses, report = compress_trajectory(
                timestamps, poses, pos_tolerance, ori_tolerance_deg,
                tension=tension, use_catmull_rom=use_catmull_rom,
                sample_density=sample_density, method=method,
                refine_with_spline=refine_with_spline
            )
            self.compressed_timestamps = comp_ts
            self.compressed_poses = comp_poses
            self.report = report
            self.trajectory = Trajectory(comp_ts, comp_poses, tension=tension, use_catmull_rom=use_catmull_rom)

    def get_pose(self, t):
        if hasattr(self, '_single_pose'):
            return self._single_pose
        return self.trajectory.get_pose(t)

    def get_velocity(self, t):
        if hasattr(self, '_single_pose'):
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        return self.trajectory.get_velocity(t)

    def get_acceleration(self, t):
        if hasattr(self, '_single_pose'):
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        return self.trajectory.get_acceleration(t)

    def print_report(self):
        print_compression_report(self.report)

    @property
    def t_start(self):
        if hasattr(self, '_single_pose'):
            return self.original_timestamps[0]
        return self.trajectory.t_start

    @property
    def t_end(self):
        if hasattr(self, '_single_pose'):
            return self.original_timestamps[0]
        return self.trajectory.t_end

    def __call__(self, t):
        return self.get_pose(t)
