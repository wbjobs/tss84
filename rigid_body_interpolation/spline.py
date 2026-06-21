import math


class CubicSpline:
    def __init__(self, x, y, bc_type='natural', tension=0.0):
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if len(x) < 2:
            raise ValueError("At least 2 points are required")
        if tension < 0.0 or tension > 1.0:
            raise ValueError("Tension must be in [0, 1]")

        self.x = list(x)
        self.y = list(y)
        self.n = len(x)
        self.bc_type = bc_type
        self.tension = float(tension)

        self._validate_x()
        self.coeffs = self._compute_coefficients()

    def _validate_x(self):
        for i in range(1, self.n):
            if self.x[i] <= self.x[i - 1]:
                raise ValueError("x values must be strictly increasing")

    def _compute_coefficients(self):
        n = self.n
        h = [self.x[i + 1] - self.x[i] for i in range(n - 1)]
        b = [(self.y[i + 1] - self.y[i]) / h[i] for i in range(n - 1)]

        tau = self.tension
        tension_factor = (1.0 - tau) / (1.0 + tau) if tau < 1.0 else 0.0

        A = [[0.0] * n for _ in range(n)]
        v = [0.0] * n

        if tau < 1e-9:
            for i in range(1, n - 1):
                A[i][i - 1] = h[i - 1]
                A[i][i] = 2.0 * (h[i - 1] + h[i])
                A[i][i + 1] = h[i]
                v[i] = 6.0 * (b[i] - b[i - 1])
        else:
            for i in range(1, n - 1):
                lam = h[i] / (h[i - 1] + h[i])
                mu = 1.0 - lam
                A[i][i - 1] = mu * tension_factor
                A[i][i] = 1.0
                A[i][i + 1] = lam * tension_factor
                v[i] = 3.0 * (mu * b[i - 1] + lam * b[i])

        if self.bc_type == 'natural':
            A[0][0] = 1.0
            A[n - 1][n - 1] = 1.0
            v[0] = 0.0
            v[n - 1] = 0.0
        elif self.bc_type == 'clamped':
            if tau < 1e-9:
                A[0][0] = 2.0 * h[0]
                A[0][1] = h[0]
                v[0] = 6.0 * (b[0] - 0.0)

                A[n - 1][n - 2] = h[n - 2]
                A[n - 1][n - 1] = 2.0 * h[n - 2]
                v[n - 1] = 6.0 * (0.0 - b[n - 2])
            else:
                A[0][0] = 1.0
                A[n - 1][n - 1] = 1.0
                v[0] = b[0]
                v[n - 1] = b[n - 2]
        elif self.bc_type == 'not-a-knot':
            if n < 3:
                A[0][0] = 1.0
                A[n - 1][n - 1] = 1.0
                v[0] = 0.0
                v[n - 1] = 0.0
            else:
                if tau < 1e-9:
                    A[0][0] = -h[1]
                    A[0][1] = h[0] + h[1]
                    A[0][2] = -h[0]
                    v[0] = 0.0

                    A[n - 1][n - 3] = -h[n - 2]
                    A[n - 1][n - 2] = h[n - 3] + h[n - 2]
                    A[n - 1][n - 1] = -h[n - 3]
                    v[n - 1] = 0.0
                else:
                    A[0][0] = 1.0
                    A[n - 1][n - 1] = 1.0
                    v[0] = 0.0
                    v[n - 1] = 0.0
        else:
            raise ValueError(f"Unknown boundary condition type: {self.bc_type}")

        m = self._solve_tridiagonal(A, v)

        coeffs = []
        for i in range(n - 1):
            a = self.y[i]
            if tau < 1e-9:
                b_i = b[i] - h[i] * (2.0 * m[i] + m[i + 1]) / 6.0
                c_i = m[i] / 2.0
                d_i = (m[i + 1] - m[i]) / (6.0 * h[i])
            else:
                b_i = m[i]
                c_i = (3.0 * b[i] - 2.0 * m[i] - m[i + 1]) / h[i]
                d_i = (m[i] + m[i + 1] - 2.0 * b[i]) / (h[i] * h[i])
            coeffs.append((a, b_i, c_i, d_i))

        return coeffs

    def _solve_tridiagonal(self, A, v):
        n = len(v)
        a_vec = [0.0] * n
        b_vec = [0.0] * n
        c_vec = [0.0] * n

        for i in range(n):
            b_vec[i] = A[i][i]
            if i > 0:
                a_vec[i] = A[i][i - 1]
            if i < n - 1:
                c_vec[i] = A[i][i + 1]

        c_prime = [0.0] * n
        d_prime = [0.0] * n

        if abs(b_vec[0]) < 1e-24:
            c_prime[0] = 0.0
            d_prime[0] = 0.0
        else:
            c_prime[0] = c_vec[0] / b_vec[0]
            d_prime[0] = v[0] / b_vec[0]

        for i in range(1, n):
            denom = b_vec[i] - a_vec[i] * c_prime[i - 1]
            if abs(denom) < 1e-24:
                c_prime[i] = 0.0
                d_prime[i] = 0.0
            else:
                c_prime[i] = c_vec[i] / denom
                d_prime[i] = (v[i] - a_vec[i] * d_prime[i - 1]) / denom

        x = [0.0] * n
        x[n - 1] = d_prime[n - 1]

        for i in range(n - 2, -1, -1):
            x[i] = d_prime[i] - c_prime[i] * x[i + 1]

        return x

    def _find_segment(self, t):
        if t <= self.x[0]:
            return 0
        if t >= self.x[-1]:
            return self.n - 2

        low = 0
        high = self.n - 1

        while low < high:
            mid = (low + high) // 2
            if self.x[mid] <= t:
                low = mid + 1
            else:
                high = mid

        return low - 1

    def __call__(self, t, order=0):
        if order == 0:
            return self._evaluate(t)
        elif order == 1:
            return self._derivative(t)
        elif order == 2:
            return self._second_derivative(t)
        else:
            raise ValueError("Order must be 0, 1, or 2")

    def _evaluate(self, t):
        if isinstance(t, (list, tuple)):
            return [self._evaluate_single(ti) for ti in t]
        return self._evaluate_single(t)

    def _evaluate_single(self, t):
        i = self._find_segment(t)
        dx = t - self.x[i]
        a, b, c, d = self.coeffs[i]
        if self.tension < 1e-9:
            return a + b * dx + c * dx ** 2 + d * dx ** 3
        else:
            return a + b * dx + c * dx ** 2 + d * dx ** 3

    def _derivative(self, t):
        if isinstance(t, (list, tuple)):
            return [self._derivative_single(ti) for ti in t]
        return self._derivative_single(t)

    def _derivative_single(self, t):
        i = self._find_segment(t)
        dx = t - self.x[i]
        _, b, c, d = self.coeffs[i]
        return b + 2.0 * c * dx + 3.0 * d * dx ** 2

    def _second_derivative(self, t):
        if isinstance(t, (list, tuple)):
            return [self._second_derivative_single(ti) for ti in t]
        return self._second_derivative_single(t)

    def _second_derivative_single(self, t):
        i = self._find_segment(t)
        dx = t - self.x[i]
        _, _, c, d = self.coeffs[i]
        return 2.0 * c + 6.0 * d * dx


class CatmullRomSpline:
    def __init__(self, x, y, tension=0.0, bc_type='natural'):
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if len(x) < 2:
            raise ValueError("At least 2 points are required")

        self.x = list(x)
        self.y = list(y)
        self.n = len(x)
        self.tension = max(0.0, min(1.0, float(tension)))
        self.bc_type = bc_type

        for i in range(1, self.n):
            if self.x[i] <= self.x[i - 1]:
                raise ValueError("x values must be strictly increasing")

        self.tangents = self._compute_tangents()

    def _compute_tangents(self):
        n = self.n
        tau = self.tension
        s = (1.0 - tau) * 0.5

        tangents = [0.0] * n

        if n == 2:
            dy = self.y[1] - self.y[0]
            dx = self.x[1] - self.x[0]
            slope = dy / dx if abs(dx) > 1e-24 else 0.0
            tangents[0] = slope
            tangents[1] = slope
            return tangents

        for i in range(1, n - 1):
            dx_prev = self.x[i] - self.x[i - 1]
            dx_next = self.x[i + 1] - self.x[i]

            if abs(dx_prev) < 1e-24 or abs(dx_next) < 1e-24:
                tangents[i] = 0.0
                continue

            slope_prev = (self.y[i] - self.y[i - 1]) / dx_prev
            slope_next = (self.y[i + 1] - self.y[i]) / dx_next

            denom = dx_prev + dx_next
            if abs(denom) < 1e-24:
                tangents[i] = 0.5 * (slope_prev + slope_next)
            else:
                w_prev = dx_next / denom
                w_next = dx_prev / denom
                tangents[i] = s * (w_prev * slope_prev + w_next * slope_next) * 2.0

        if self.bc_type == 'natural':
            dx0 = self.x[1] - self.x[0]
            if abs(dx0) > 1e-24:
                tangents[0] = 1.5 * (self.y[1] - self.y[0]) / dx0 - 0.5 * tangents[1]
            else:
                tangents[0] = tangents[1]

            dxn = self.x[n - 1] - self.x[n - 2]
            if abs(dxn) > 1e-24:
                tangents[n - 1] = 1.5 * (self.y[n - 1] - self.y[n - 2]) / dxn - 0.5 * tangents[n - 2]
            else:
                tangents[n - 1] = tangents[n - 2]
        elif self.bc_type == 'clamped':
            tangents[0] = 0.0
            tangents[n - 1] = 0.0
        else:
            tangents[0] = tangents[1]
            tangents[n - 1] = tangents[n - 2]

        return tangents

    def _find_segment(self, t):
        if t <= self.x[0]:
            return 0
        if t >= self.x[-1]:
            return self.n - 2

        low = 0
        high = self.n - 1

        while low < high:
            mid = (low + high) // 2
            if self.x[mid] <= t:
                low = mid + 1
            else:
                high = mid

        return low - 1

    def __call__(self, t, order=0):
        if order == 0:
            return self._evaluate(t)
        elif order == 1:
            return self._derivative(t)
        elif order == 2:
            return self._second_derivative(t)
        else:
            raise ValueError("Order must be 0, 1, or 2")

    def _evaluate(self, t):
        if isinstance(t, (list, tuple)):
            return [self._evaluate_single(ti) for ti in t]
        return self._evaluate_single(t)

    def _evaluate_single(self, t):
        if t <= self.x[0]:
            dt = t - self.x[0]
            return self.y[0] + self.tangents[0] * dt
        if t >= self.x[-1]:
            dt = t - self.x[-1]
            return self.y[-1] + self.tangents[-1] * dt

        i = self._find_segment(t)
        dx = self.x[i + 1] - self.x[i]
        if abs(dx) < 1e-24:
            return self.y[i]

        s = (t - self.x[i]) / dx
        h00 = 2.0 * s ** 3 - 3.0 * s ** 2 + 1.0
        h10 = s ** 3 - 2.0 * s ** 2 + s
        h01 = -2.0 * s ** 3 + 3.0 * s ** 2
        h11 = s ** 3 - s ** 2

        return (h00 * self.y[i] +
                h10 * dx * self.tangents[i] +
                h01 * self.y[i + 1] +
                h11 * dx * self.tangents[i + 1])

    def _derivative(self, t):
        if isinstance(t, (list, tuple)):
            return [self._derivative_single(ti) for ti in t]
        return self._derivative_single(t)

    def _derivative_single(self, t):
        if t <= self.x[0]:
            return self.tangents[0]
        if t >= self.x[-1]:
            return self.tangents[-1]

        i = self._find_segment(t)
        dx = self.x[i + 1] - self.x[i]
        if abs(dx) < 1e-24:
            return (self.y[i + 1] - self.y[i]) / max(dx, 1e-24)

        s = (t - self.x[i]) / dx
        dh00 = 6.0 * s ** 2 - 6.0 * s
        dh10 = 3.0 * s ** 2 - 4.0 * s + 1.0
        dh01 = -6.0 * s ** 2 + 6.0 * s
        dh11 = 3.0 * s ** 2 - 2.0 * s

        return (dh00 * self.y[i] / dx +
                dh10 * self.tangents[i] +
                dh01 * self.y[i + 1] / dx +
                dh11 * self.tangents[i + 1])

    def _second_derivative(self, t):
        if isinstance(t, (list, tuple)):
            return [self._second_derivative_single(ti) for ti in t]
        return self._second_derivative_single(t)

    def _second_derivative_single(self, t):
        if t <= self.x[0]:
            return 0.0
        if t >= self.x[-1]:
            return 0.0

        i = self._find_segment(t)
        dx = self.x[i + 1] - self.x[i]
        if abs(dx) < 1e-24:
            return 0.0

        s = (t - self.x[i]) / dx
        ddh00 = 12.0 * s - 6.0
        ddh10 = 6.0 * s - 4.0
        ddh01 = -12.0 * s + 6.0
        ddh11 = 6.0 * s - 2.0

        return (ddh00 * self.y[i] / (dx ** 2) +
                ddh10 * self.tangents[i] / dx +
                ddh01 * self.y[i + 1] / (dx ** 2) +
                ddh11 * self.tangents[i + 1] / dx)


class MultiDimCubicSpline:
    def __init__(self, x, ys, bc_type='natural', tension=0.0, use_catmull_rom=False):
        self.dim = len(ys[0]) if isinstance(ys[0], (list, tuple)) else 1
        self.use_catmull_rom = use_catmull_rom

        if self.dim == 1:
            if use_catmull_rom:
                self.splines = [CatmullRomSpline(x, ys, bc_type=bc_type, tension=tension)]
            else:
                self.splines = [CubicSpline(x, ys, bc_type=bc_type, tension=tension)]
        else:
            y_transposed = list(map(list, zip(*ys)))
            if use_catmull_rom:
                self.splines = [
                    CatmullRomSpline(x, y_transposed[i], bc_type=bc_type, tension=tension)
                    for i in range(self.dim)
                ]
            else:
                self.splines = [
                    CubicSpline(x, y_transposed[i], bc_type=bc_type, tension=tension)
                    for i in range(self.dim)
                ]

    def __call__(self, t, order=0):
        results = [spline(t, order=order) for spline in self.splines]

        if isinstance(t, (list, tuple)):
            return [list(point) for point in zip(*results)]
        else:
            return results
