import math


class CubicSpline:
    def __init__(self, x, y, bc_type='natural'):
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if len(x) < 2:
            raise ValueError("At least 2 points are required")

        self.x = list(x)
        self.y = list(y)
        self.n = len(x)
        self.bc_type = bc_type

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

        A = [[0.0] * n for _ in range(n)]
        v = [0.0] * n

        for i in range(1, n - 1):
            A[i][i - 1] = h[i - 1]
            A[i][i] = 2.0 * (h[i - 1] + h[i])
            A[i][i + 1] = h[i]
            v[i] = 6.0 * (b[i] - b[i - 1])

        if self.bc_type == 'natural':
            A[0][0] = 1.0
            A[n - 1][n - 1] = 1.0
            v[0] = 0.0
            v[n - 1] = 0.0
        elif self.bc_type == 'clamped':
            A[0][0] = 2.0 * h[0]
            A[0][1] = h[0]
            v[0] = 6.0 * (b[0] - 0.0)

            A[n - 1][n - 2] = h[n - 2]
            A[n - 1][n - 1] = 2.0 * h[n - 2]
            v[n - 1] = 6.0 * (0.0 - b[n - 2])
        elif self.bc_type == 'not-a-knot':
            if n < 3:
                A[0][0] = 1.0
                A[n - 1][n - 1] = 1.0
                v[0] = 0.0
                v[n - 1] = 0.0
            else:
                A[0][0] = -h[1]
                A[0][1] = h[0] + h[1]
                A[0][2] = -h[0]
                v[0] = 0.0

                A[n - 1][n - 3] = -h[n - 2]
                A[n - 1][n - 2] = h[n - 3] + h[n - 2]
                A[n - 1][n - 1] = -h[n - 3]
                v[n - 1] = 0.0
        else:
            raise ValueError(f"Unknown boundary condition type: {self.bc_type}")

        m = self._solve_tridiagonal(A, v)

        coeffs = []
        for i in range(n - 1):
            a = self.y[i]
            b_i = b[i] - h[i] * (2.0 * m[i] + m[i + 1]) / 6.0
            c_i = m[i] / 2.0
            d_i = (m[i + 1] - m[i]) / (6.0 * h[i])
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

        c_prime[0] = c_vec[0] / b_vec[0]
        d_prime[0] = v[0] / b_vec[0]

        for i in range(1, n):
            m = b_vec[i] - a_vec[i] * c_prime[i - 1]
            c_prime[i] = c_vec[i] / m
            d_prime[i] = (v[i] - a_vec[i] * d_prime[i - 1]) / m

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


class MultiDimCubicSpline:
    def __init__(self, x, ys, bc_type='natural'):
        self.dim = len(ys[0]) if isinstance(ys[0], (list, tuple)) else 1

        if self.dim == 1:
            self.splines = [CubicSpline(x, ys, bc_type=bc_type)]
        else:
            y_transposed = list(map(list, zip(*ys)))
            self.splines = [CubicSpline(x, y_transposed[i], bc_type=bc_type) for i in range(self.dim)]

    def __call__(self, t, order=0):
        results = [spline(t, order=order) for spline in self.splines]

        if isinstance(t, (list, tuple)):
            return [list(point) for point in zip(*results)]
        else:
            return results
