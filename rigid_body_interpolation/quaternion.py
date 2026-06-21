import math


class Quaternion:
    def __init__(self, w=1.0, x=0.0, y=0.0, z=0.0):
        self.w = float(w)
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    @classmethod
    def from_axis_angle(cls, axis, angle):
        half_angle = angle / 2.0
        sin_half = math.sin(half_angle)
        cos_half = math.cos(half_angle)
        norm = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
        if norm < 1e-10:
            return cls(1.0, 0.0, 0.0, 0.0)
        return cls(
            cos_half,
            axis[0] / norm * sin_half,
            axis[1] / norm * sin_half,
            axis[2] / norm * sin_half
        )

    @classmethod
    def from_euler(cls, roll, pitch, yaw):
        cr = math.cos(roll / 2.0)
        sr = math.sin(roll / 2.0)
        cp = math.cos(pitch / 2.0)
        sp = math.sin(pitch / 2.0)
        cy = math.cos(yaw / 2.0)
        sy = math.sin(yaw / 2.0)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy

        return cls(w, x, y, z)

    def to_euler(self):
        sinr_cosp = 2.0 * (self.w * self.x + self.y * self.z)
        cosr_cosp = 1.0 - 2.0 * (self.x ** 2 + self.y ** 2)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (self.w * self.y - self.z * self.x)
        sinp = max(-1.0, min(1.0, sinp))
        pitch = math.asin(sinp)

        siny_cosp = 2.0 * (self.w * self.z + self.x * self.y)
        cosy_cosp = 1.0 - 2.0 * (self.y ** 2 + self.z ** 2)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw

    def norm(self):
        return math.sqrt(self.w ** 2 + self.x ** 2 + self.y ** 2 + self.z ** 2)

    def normalize(self):
        n = self.norm()
        if n < 1e-12:
            return Quaternion(1.0, 0.0, 0.0, 0.0)
        return Quaternion(self.w / n, self.x / n, self.y / n, self.z / n)

    def conjugate(self):
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def inverse(self):
        n_sq = self.w ** 2 + self.x ** 2 + self.y ** 2 + self.z ** 2
        if n_sq < 1e-24:
            return Quaternion(1.0, 0.0, 0.0, 0.0)
        return Quaternion(
            self.w / n_sq,
            -self.x / n_sq,
            -self.y / n_sq,
            -self.z / n_sq
        )

    def dot(self, other):
        return self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z

    def __mul__(self, other):
        if isinstance(other, Quaternion):
            return Quaternion(
                self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
                self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
                self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
                self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w
            )
        elif isinstance(other, (int, float)):
            return Quaternion(self.w * other, self.x * other, self.y * other, self.z * other)
        else:
            raise TypeError(f"Cannot multiply Quaternion by {type(other)}")

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        raise TypeError(f"Cannot multiply {type(other)} by Quaternion")

    def __add__(self, other):
        if isinstance(other, Quaternion):
            return Quaternion(
                self.w + other.w,
                self.x + other.x,
                self.y + other.y,
                self.z + other.z
            )
        raise TypeError(f"Cannot add {type(other)} to Quaternion")

    def __sub__(self, other):
        if isinstance(other, Quaternion):
            return Quaternion(
                self.w - other.w,
                self.x - other.x,
                self.y - other.y,
                self.z - other.z
            )
        raise TypeError(f"Cannot subtract {type(other)} from Quaternion")

    def __neg__(self):
        return Quaternion(-self.w, -self.x, -self.y, -self.z)

    def rotate(self, vec):
        v = Quaternion(0.0, vec[0], vec[1], vec[2])
        result = self * v * self.conjugate()
        return [result.x, result.y, result.z]

    def to_list(self):
        return [self.w, self.x, self.y, self.z]

    def copy(self):
        return Quaternion(self.w, self.x, self.y, self.z)

    def __repr__(self):
        return f"Quaternion(w={self.w:.6f}, x={self.x:.6f}, y={self.y:.6f}, z={self.z:.6f})"

    def __eq__(self, other):
        if not isinstance(other, Quaternion):
            return False
        return (abs(self.w - other.w) < 1e-10 and
                abs(self.x - other.x) < 1e-10 and
                abs(self.y - other.y) < 1e-10 and
                abs(self.z - other.z) < 1e-10)


def slerp(q1, q2, t):
    if t <= 0.0:
        return Quaternion(q1.w, q1.x, q1.y, q1.z)
    if t >= 1.0:
        return Quaternion(q2.w, q2.x, q2.y, q2.z)

    q1_norm = q1.normalize()
    q2_norm = q2.normalize()

    dot = q1_norm.dot(q2_norm)

    if dot < 0.0:
        q2_norm = Quaternion(-q2_norm.w, -q2_norm.x, -q2_norm.y, -q2_norm.z)
        dot = -dot

    if dot > 0.9995:
        result = Quaternion(
            q1_norm.w + t * (q2_norm.w - q1_norm.w),
            q1_norm.x + t * (q2_norm.x - q1_norm.x),
            q1_norm.y + t * (q2_norm.y - q1_norm.y),
            q1_norm.z + t * (q2_norm.z - q1_norm.z)
        )
        return result.normalize()

    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta_0 = math.sin(theta_0)

    if sin_theta_0 < 1e-12:
        return Quaternion(q1_norm.w, q1_norm.x, q1_norm.y, q1_norm.z)

    theta = theta_0 * t
    sin_theta = math.sin(theta)

    s1 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s2 = sin_theta / sin_theta_0

    return Quaternion(
        s1 * q1_norm.w + s2 * q2_norm.w,
        s1 * q1_norm.x + s2 * q2_norm.x,
        s1 * q1_norm.y + s2 * q2_norm.y,
        s1 * q1_norm.z + s2 * q2_norm.z
    )


def quaternion_derivative(q, omega):
    q_w, q_x, q_y, q_z = q.w, q.x, q.y, q.z
    omega_x, omega_y, omega_z = omega[0], omega[1], omega[2]

    dq_w = -0.5 * (q_x * omega_x + q_y * omega_y + q_z * omega_z)
    dq_x = 0.5 * (q_w * omega_x + q_y * omega_z - q_z * omega_y)
    dq_y = 0.5 * (q_w * omega_y - q_x * omega_z + q_z * omega_x)
    dq_z = 0.5 * (q_w * omega_z + q_x * omega_y - q_y * omega_x)

    return Quaternion(dq_w, dq_x, dq_y, dq_z)


def angular_velocity_from_quaternions(q1, q2, dt):
    if dt < 1e-12:
        return [0.0, 0.0, 0.0]

    q1n = q1.normalize()
    q2n = q2.normalize()

    if q1n.dot(q2n) < 0.0:
        q2n = Quaternion(-q2n.w, -q2n.x, -q2n.y, -q2n.z)

    q_diff = q2n * q1n.conjugate()
    q_diff = q_diff.normalize()

    w = max(-1.0, min(1.0, q_diff.w))
    sin_half_sq = 1.0 - w * w

    if sin_half_sq <= 0.0:
        return [0.0, 0.0, 0.0]

    sin_half = math.sqrt(sin_half_sq)

    if sin_half < 1e-8:
        angle = 2.0 * math.sqrt(sin_half_sq)
        axis_norm_sq = q_diff.x ** 2 + q_diff.y ** 2 + q_diff.z ** 2
        if axis_norm_sq < 1e-24:
            return [0.0, 0.0, 0.0]
        axis_norm = math.sqrt(axis_norm_sq)
        axis = [q_diff.x / axis_norm, q_diff.y / axis_norm, q_diff.z / axis_norm]
    else:
        angle = 2.0 * math.acos(w)
        axis = [q_diff.x / sin_half, q_diff.y / sin_half, q_diff.z / sin_half]

    max_angle = math.pi
    if angle > max_angle:
        angle = angle - 2.0 * math.pi * math.ceil((angle - max_angle) / (2.0 * math.pi))

    angular_speed = angle / dt

    max_speed = 1e6
    if abs(angular_speed) > max_speed:
        scale = max_speed / abs(angular_speed)
        angular_speed *= scale
        axis = [a * 1.0 for a in axis]

    return [axis[0] * angular_speed, axis[1] * angular_speed, axis[2] * angular_speed]


def align_quaternion_series(quaternions):
    if len(quaternions) == 0:
        return []

    aligned = [quaternions[0].normalize().copy()]

    for i in range(1, len(quaternions)):
        q_curr = quaternions[i].normalize()
        q_prev = aligned[i - 1]

        if q_prev.dot(q_curr) < 0.0:
            aligned.append(Quaternion(-q_curr.w, -q_curr.x, -q_curr.y, -q_curr.z))
        else:
            aligned.append(q_curr.copy())

    return aligned


def squad(q0, q1, q2, q3, t):
    qa = squad_auxiliary(q0, q1, q2)
    qb = squad_auxiliary(q1, q2, q3)
    return slerp(slerp(q1, q2, t), slerp(qa, qb, t), 2.0 * t * (1.0 - t))


def squad_auxiliary(q0, q1, q2):
    q1_inv = q1.inverse()
    q_mag = q1_inv * q2
    q_mag_log = log_quaternion(q_mag)
    q_out = q1 * exp_quaternion(-0.25 * q_mag_log)

    q2_inv = q2.inverse()
    q_mag2 = q2_inv * q1
    q_mag2_log = log_quaternion(q_mag2)
    q_out2 = q2 * exp_quaternion(-0.25 * q_mag2_log)

    return q_out


def log_quaternion(q):
    q = q.normalize()
    angle = math.acos(max(-1.0, min(1.0, q.w)))
    sin_angle = math.sin(angle)

    if abs(sin_angle) < 1e-12:
        return Quaternion(0.0, 0.0, 0.0, 0.0)

    scale = angle / sin_angle
    return Quaternion(0.0, q.x * scale, q.y * scale, q.z * scale)


def exp_quaternion(q):
    v_norm = math.sqrt(q.x ** 2 + q.y ** 2 + q.z ** 2)

    if v_norm < 1e-12:
        return Quaternion(math.exp(q.w), 0.0, 0.0, 0.0)

    sin_v = math.sin(v_norm)
    cos_v = math.cos(v_norm)
    scale = sin_v / v_norm

    return Quaternion(
        math.exp(q.w) * cos_v,
        math.exp(q.w) * q.x * scale,
        math.exp(q.w) * q.y * scale,
        math.exp(q.w) * q.z * scale
    )
