from .quaternion import Quaternion, slerp, angular_velocity_from_quaternions
from .spline import CubicSpline


class Pose:
    def __init__(self, position, orientation):
        if len(position) != 3:
            raise ValueError("Position must have exactly 3 components")
        if isinstance(orientation, Quaternion):
            self.orientation = orientation
        elif len(orientation) == 4:
            self.orientation = Quaternion(*orientation)
        else:
            raise ValueError("Orientation must be a Quaternion or 4-element list/tuple")

        self.position = list(position)

    @property
    def x(self):
        return self.position[0]

    @property
    def y(self):
        return self.position[1]

    @property
    def z(self):
        return self.position[2]

    def __repr__(self):
        return (f"Pose(position=[{self.position[0]:.6f}, {self.position[1]:.6f}, {self.position[2]:.6f}], "
                f"orientation={self.orientation})")


class Trajectory:
    def __init__(self, timestamps, poses, bc_type='natural'):
        if len(timestamps) < 2:
            raise ValueError("At least 2 timestamps are required")
        if len(timestamps) != len(poses):
            raise ValueError("Timestamps and poses must have the same length")

        self.timestamps = list(timestamps)
        self.poses = poses if isinstance(poses, list) else list(poses)
        self.n = len(timestamps)
        self.bc_type = bc_type

        for i in range(1, self.n):
            if self.timestamps[i] <= self.timestamps[i - 1]:
                raise ValueError("Timestamps must be strictly increasing")

        positions = [pose.position for pose in self.poses]
        self.pos_spline = _PositionSpline(self.timestamps, positions, bc_type=bc_type)

        quaternions = [pose.orientation for pose in self.poses]
        self._quaternions = quaternions

    @property
    def t_start(self):
        return self.timestamps[0]

    @property
    def t_end(self):
        return self.timestamps[-1]

    def _find_segment(self, t):
        if t <= self.timestamps[0]:
            return 0
        if t >= self.timestamps[-1]:
            return self.n - 2

        low = 0
        high = self.n - 1

        while low < high:
            mid = (low + high) // 2
            if self.timestamps[mid] <= t:
                low = mid + 1
            else:
                high = mid

        return low - 1

    def get_pose(self, t):
        position = self.pos_spline.get_position(t)
        orientation = self._get_orientation(t)
        return Pose(position, orientation)

    def _get_orientation(self, t):
        if t <= self.timestamps[0]:
            return Quaternion(self._quaternions[0].w, self._quaternions[0].x,
                              self._quaternions[0].y, self._quaternions[0].z)
        if t >= self.timestamps[-1]:
            return Quaternion(self._quaternions[-1].w, self._quaternions[-1].x,
                              self._quaternions[-1].y, self._quaternions[-1].z)

        i = self._find_segment(t)
        t0 = self.timestamps[i]
        t1 = self.timestamps[i + 1]
        dt = t1 - t0

        if dt < 1e-10:
            return Quaternion(self._quaternions[i].w, self._quaternions[i].x,
                              self._quaternions[i].y, self._quaternions[i].z)

        alpha = (t - t0) / dt
        return slerp(self._quaternions[i], self._quaternions[i + 1], alpha)

    def get_velocity(self, t):
        linear_velocity = self.pos_spline.get_velocity(t)
        angular_velocity = self._get_angular_velocity(t)
        return linear_velocity, angular_velocity

    def _get_angular_velocity(self, t):
        if t <= self.timestamps[0]:
            return self._get_segment_angular_velocity(0)
        if t >= self.timestamps[-1]:
            return self._get_segment_angular_velocity(self.n - 2)

        i = self._find_segment(t)
        return self._get_segment_angular_velocity(i)

    def _get_segment_angular_velocity(self, i):
        q0 = self._quaternions[i]
        q1 = self._quaternions[i + 1]
        dt = self.timestamps[i + 1] - self.timestamps[i]

        if dt < 1e-10:
            return [0.0, 0.0, 0.0]

        return angular_velocity_from_quaternions(q0, q1, dt)

    def get_acceleration(self, t):
        linear_acceleration = self.pos_spline.get_acceleration(t)
        angular_acceleration = self._get_angular_acceleration(t)
        return linear_acceleration, angular_acceleration

    def _get_angular_acceleration(self, t):
        if self.n < 3:
            return [0.0, 0.0, 0.0]

        if t <= self.timestamps[0] or t >= self.timestamps[-1]:
            return [0.0, 0.0, 0.0]

        i = self._find_segment(t)

        if i == 0:
            omega_curr = self._get_segment_angular_velocity(0)
            omega_next = self._get_segment_angular_velocity(1)
            t_curr = self.timestamps[1]
            alpha = 0.5
        elif i == self.n - 2:
            omega_prev = self._get_segment_angular_velocity(self.n - 3)
            omega_curr = self._get_segment_angular_velocity(self.n - 2)
            t_curr = self.timestamps[self.n - 2]
            alpha = 0.5
        else:
            omega_prev = self._get_segment_angular_velocity(i - 1)
            omega_curr = self._get_segment_angular_velocity(i)
            omega_next = self._get_segment_angular_velocity(i + 1)

            t_prev = self.timestamps[i]
            t_curr = self.timestamps[i + 1]
            dt_segment = self.timestamps[i + 1] - self.timestamps[i]
            alpha = (t - self.timestamps[i]) / dt_segment

        if i == 0:
            dt_total = self.timestamps[2] - self.timestamps[0]
            return [
                (omega_next[0] - omega_curr[0]) / dt_total,
                (omega_next[1] - omega_curr[1]) / dt_total,
                (omega_next[2] - omega_curr[2]) / dt_total
            ]
        elif i == self.n - 2:
            dt_total = self.timestamps[self.n - 1] - self.timestamps[self.n - 3]
            return [
                (omega_curr[0] - omega_prev[0]) / dt_total,
                (omega_curr[1] - omega_prev[1]) / dt_total,
                (omega_curr[2] - omega_prev[2]) / dt_total
            ]
        else:
            dt_total = self.timestamps[i + 2] - self.timestamps[i]
            omega_interp = [
                omega_prev[j] * (1 - alpha) + omega_next[j] * alpha
                for j in range(3)
            ]
            return [
                (omega_next[0] - omega_prev[0]) / dt_total,
                (omega_next[1] - omega_prev[1]) / dt_total,
                (omega_next[2] - omega_prev[2]) / dt_total
            ]

    def __call__(self, t):
        return self.get_pose(t)

    def sample(self, times):
        poses = [self.get_pose(t) for t in times]
        return poses

    def sample_with_derivatives(self, times):
        results = []
        for t in times:
            pose = self.get_pose(t)
            lin_vel, ang_vel = self.get_velocity(t)
            lin_acc, ang_acc = self.get_acceleration(t)
            results.append({
                'time': t,
                'pose': pose,
                'linear_velocity': lin_vel,
                'angular_velocity': ang_vel,
                'linear_acceleration': lin_acc,
                'angular_acceleration': ang_acc
            })
        return results


class _PositionSpline:
    def __init__(self, timestamps, positions, bc_type='natural'):
        self.timestamps = list(timestamps)
        self.bc_type = bc_type

        x_vals = [p[0] for p in positions]
        y_vals = [p[1] for p in positions]
        z_vals = [p[2] for p in positions]

        self.spline_x = CubicSpline(timestamps, x_vals, bc_type=bc_type)
        self.spline_y = CubicSpline(timestamps, y_vals, bc_type=bc_type)
        self.spline_z = CubicSpline(timestamps, z_vals, bc_type=bc_type)

    def get_position(self, t):
        return [
            self.spline_x(t, order=0),
            self.spline_y(t, order=0),
            self.spline_z(t, order=0)
        ]

    def get_velocity(self, t):
        return [
            self.spline_x(t, order=1),
            self.spline_y(t, order=1),
            self.spline_z(t, order=1)
        ]

    def get_acceleration(self, t):
        return [
            self.spline_x(t, order=2),
            self.spline_y(t, order=2),
            self.spline_z(t, order=2)
        ]
