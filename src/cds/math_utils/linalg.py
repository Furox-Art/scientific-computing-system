"""Linear algebra — pure Python, no dependencies.

References:
    - Golub, G.H. & Van Loan, C.F. Matrix Computations (4th ed.)
    - Trefethen, L.N. & Bau, D. Numerical Linear Algebra.
    - Von Mises, R. (1929). Praktische Verfahren der Gleichungsauflösung (power iteration).
    - Householder, A.S. (1958). Unitary triangularization of a nonsymmetric
      matrix. JACM 5(4), 339-342.
    - Cholesky, A.-L. / Benoît (1924). Méthode de résolution des équations
      normales (Bulletin Géodésique, 2, 67-77).
"""

from __future__ import annotations

import math

from cds.core._numeric import NEAR_ZERO, NEWTON_TOLERANCE, finite_number, finite_numbers

Matrix = list[list[float]]
Vector = list[float]


def dot(a: Vector, b: Vector) -> float:
    """Inner product of two equal-length vectors.

    Raises:
        ValueError: if `a` and `b` have different lengths.
    """
    if len(a) != len(b):
        raise ValueError(f"vectors a and b must have the same length (got {len(a)} and {len(b)})")
    return sum(x * y for x, y in zip(a, b))


def _require_rectangular(m: Matrix, name: str) -> tuple[int, int]:
    """Return ``(n_rows, n_cols)`` for a non-empty, rectangular matrix.

    Matrix multiplication indexes ``a[0]`` and ``b[0]`` to learn the shape and
    then walks the remaining rows positionally. A ragged matrix — rows of
    unequal length — therefore cannot be multiplied: the leading row's width
    describes only itself, and every row-shorter iterate silently loses
    entries. Detecting that here is the difference between a raised error and
    a plausible-looking wrong number.

    Args:
        m: candidate matrix.
        name: label used in the error message (``"a"`` / ``"b"``).

    Returns:
        ``(rows, columns)`` of the verified rectangle.

    Raises:
        ValueError: if ``m`` is empty or any row differs in length from the
            first row.
    """
    if not m:
        raise ValueError(f"{name} must be a non-empty matrix with at least one row and column")
    width = len(m[0])
    for index, row in enumerate(m):
        if len(row) != width:
            raise ValueError(
                f"{name} is ragged: row 0 has {width} column(s) but row {index} has {len(row)}; "
                "matrix multiplication requires every row to have the same length"
            )
    return len(m), width


def mat_mul(a: Matrix, b: Matrix) -> Matrix:
    """Matrix multiplication A * B.

    Pre-transposes B so that columns are read as contiguous rows, which
    keeps memory access row-major and lets the inner loops run over
    Python's C-implemented ``zip``/``sum`` rather than indexed lookups.

    Both operands must be non-empty rectangles. ``zip`` truncates to the
    shortest iterable, so a ragged operand would otherwise produce a
    *short* result — a wrong number, not an exception.

    Args:
        a: left operand, an ``rows_a x cols_a`` matrix.
        b: right operand, a ``rows_b x cols_b`` matrix.

    Returns:
        The ``rows_a x cols_b`` product matrix.

    Raises:
        ValueError: if either operand is empty, is ragged, or the shapes are
            incompatible (``cols_a != rows_b``).
    """
    rows_a, cols_a = _require_rectangular(a, "a")
    rows_b, cols_b = _require_rectangular(b, "b")
    if cols_a != rows_b:
        raise ValueError(f"incompatible shapes: {rows_a}x{cols_a} and {rows_b}x{cols_b}")

    # Transpose B once up front: each output column becomes a row we can
    # iterate cheaply, instead of striding through B column-by-column.
    b_T = list(zip(*b))

    return [[sum(ai * bi for ai, bi in zip(row_a, col_b)) for col_b in b_T] for row_a in a]


def transpose(m: Matrix) -> Matrix:
    """Return the transpose of a 2-D matrix (rows <-> columns).

    Ragged input used to be silently flattened to the leading row's width
    (``[[1.0],[2.0,3.0]]`` became ``[[1.0, 2.0]]``): row 1's second entry
    vanished and the result described a matrix nobody supplied. The shape
    check is the same one mat_mul and Cholesky use.
    """
    if not m:
        return []
    rows, cols = _require_rectangular(m, "matrix")
    return [[m[i][j] for i in range(rows)] for j in range(cols)]


def determinant(m: Matrix) -> float:
    """Compute the determinant via PLU elimination with partial pivoting (O(N^3)).

    Avoids the O(N!) complexity of minor expansion.

    The "nearly singular" classification is scale-relative *per column*:
    after partial pivoting, a column is treated as numerically zero only
    when its largest remaining entry is exactly ``0.0`` or falls below
    ``NEAR_ZERO`` (1e-15) times the largest absolute entry of that column in
    the original matrix. Because the threshold tracks each column's own
    scale, multiplying the whole matrix — or any single column — by a
    constant never changes the classification, and a well-conditioned
    matrix with widely differing entry magnitudes (e.g. ``diag(1e-20, 1e20)``,
    whose determinant is 1) is not misclassified as singular.

    Returns:
        The signed product of the pivots, or ``0.0`` when a column is
        classified as numerically zero. For ill-conditioned matrices
        (condition number approaching ``1/eps``) the product loses relative
        accuracy: a non-zero result is then an estimate, not a certificate
        of non-singularity.

    Raises:
        ValueError: if the matrix is ragged or not square.
    """
    n = len(m)
    if n == 0:
        return 1.0
    rows, cols = _require_rectangular(m, "matrix")
    if rows != cols:
        raise ValueError(f"determinant requires a square matrix (got {rows}x{cols})")
    if n == 1:
        return m[0][0]

    u = [row[:] for row in m]
    # Per-column scale reference from the ORIGINAL matrix: the relative
    # pivot threshold adapts to each column's magnitude instead of a single
    # global cutoff (which misreads mixed-scale matrices like diag(1e-20,1e20)).
    col_scale = [max(abs(m[i][j]) for i in range(n)) for j in range(n)]
    sign = 1.0
    det = 1.0
    for k in range(n):
        # Partial pivoting: largest-magnitude entry in the remaining column.
        pivot_idx = k
        max_val = abs(u[k][k])
        for i in range(k + 1, n):
            if abs(u[i][k]) > max_val:
                max_val = abs(u[i][k])
                pivot_idx = i
        # Scale-relative singularity test. The exact-zero arm also covers
        # sub-normal column scales, where NEAR_ZERO * col_scale underflows
        # to 0.0 and a literal zero pivot must still be rejected.
        threshold = NEAR_ZERO * col_scale[k]
        if max_val == 0.0 or max_val < threshold:
            return 0.0
        if pivot_idx != k:
            u[k], u[pivot_idx] = u[pivot_idx], u[k]
            sign = -sign
        pivot = u[k][k]
        det *= pivot
        for i in range(k + 1, n):
            factor = u[i][k] / pivot
            if factor != 0.0:
                for j in range(k + 1, n):
                    u[i][j] -= factor * u[k][j]
    return float(sign * det)


def identity(n: int) -> Matrix:
    """Create n×n identity matrix."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def lu_decomposition(m: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """LU decomposition with partial pivoting (PA = LU).

    A = P_inv * L * U where P_inv is a permutation matrix,
    L is lower triangular (ones on diagonal) and U is upper triangular.

    Pivoting selects the largest-magnitude entry in each column as the pivot
    (Gaussian elimination with partial pivoting), and the singular-pivot test
    is *relative* to the matrix scale: a pivot is rejected only when it falls
    below ``NEAR_ZERO`` scaled by the largest-magnitude entry of the original
    matrix. A scale-invariant threshold keeps well-conditioned small-magnitude
    matrices (e.g. ``1e-20 * I``) from being misclassified as singular, while
    still flagging genuinely rank-deficient inputs.

    Returns:
        P, L, U matrices.

    Raises:
        ValueError: if matrix is singular
    """
    n = len(m)
    P = identity(n)
    L = [[0.0] * n for _ in range(n)]
    U = [row[:] for row in m]

    # Scale reference: the largest |entry| of A. The relative pivot threshold
    # is derived from this so the singularity test adapts to the matrix scale
    # rather than being a fixed absolute cutoff. When scale > 0 the threshold
    # tracks it (so a well-conditioned 1e-20 matrix is not wrongly rejected);
    # when the matrix is all zeros we fall back to the absolute NEAR_ZERO so
    # the zero matrix is still flagged as singular.
    #
    # The separate ``max_val == 0.0`` arm guards against sub-normal scales: for
    # a matrix like 2e-309 the product ``NEAR_ZERO * scale`` underflows to 0.0,
    # which would make the ``< pivot_tol`` test vacuously false and let an
    # exact 0.0 pivot slip through into a ZeroDivisionError during elimination.
    # A column whose largest remaining entry is literally 0.0 is always rank-
    # deficient, so rejecting it is correct at any scale.
    scale = max((abs(U[i][j]) for i in range(n) for j in range(n)), default=0.0)
    pivot_tol = NEAR_ZERO * scale if scale > 0 else NEAR_ZERO

    for k in range(n):
        # Partial pivoting
        pivot_idx = k
        max_val = abs(U[k][k])
        for i in range(k + 1, n):
            if abs(U[i][k]) > max_val:
                max_val = abs(U[i][k])
                pivot_idx = i

        # Reject a singular pivot. Two cases: an exact 0.0 column-max is
        # always rank-deficient and must be caught directly (when the matrix
        # scale is sub-normal the scaled ``pivot_tol`` can underflow to 0.0,
        # making the ``<`` test vacuous for a literal-zero pivot); otherwise
        # use the scale-relative threshold.
        if max_val == 0.0 or max_val < pivot_tol:
            raise ValueError(
                f"zero pivot at column {k} — the input matrix is singular or nearly singular; try regularizing or checking your data"
            )

        if pivot_idx != k:
            U[k], U[pivot_idx] = U[pivot_idx], U[k]
            P[k], P[pivot_idx] = P[pivot_idx], P[k]
            L[k], L[pivot_idx] = L[pivot_idx], L[k]

        L[k][k] = 1.0
        for i in range(k + 1, n):
            factor = U[i][k] / U[k][k]
            L[i][k] = factor
            for j in range(k, n):
                U[i][j] -= factor * U[k][j]

    return P, L, U


def _lu_solve(P: Matrix, L: Matrix, U: Matrix, b: Vector) -> Vector:
    """Solve ``LUx = Pb`` from a factored PLU, shared by solve/inverse.

    Forward-substitute ``Ly = Pb`` then back-substitute ``Ux = y``. ``P`` is
    applied to ``b`` first. Extracted so :func:`solve_linear` and
    :func:`matrix_inverse` share one substitution implementation instead of
    duplicating the two triangular solves.
    """
    n = len(L)
    # Apply permutation: Pb
    pb = [sum(P[i][j] * b[j] for j in range(n)) for i in range(n)]

    # forward: Ly = Pb
    y = [0.0] * n
    for i in range(n):
        y[i] = pb[i] - sum(L[i][j] * y[j] for j in range(i))

    # backward: Ux = y. The diagonal is guarded even though lu_decomposition
    # already rejects singular inputs: the relative-tolerance rejection there
    # can still leave a tiny pivot that underflows to 0.0 in U on the backward
    # pass, so we surface that as a clear singular-matrix error here. The guard
    # is itself scale-relative (mirroring lu_decomposition): a well-conditioned
    # matrix whose entries are ~1e-20 has U diagonals of the same magnitude,
    # which a fixed NEAR_ZERO would wrongly flag as zero. An exact 0.0 diagonal
    # is rejected directly so a sub-normal scale (where the scaled tolerance
    # underflows to 0.0) cannot slip a literal-zero pivot through.
    u_scale = max((abs(U[i][i]) for i in range(n)), default=0.0)
    u_tol = NEAR_ZERO * u_scale if u_scale > 0 else NEAR_ZERO
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if U[i][i] == 0.0 or abs(U[i][i]) < u_tol:
            raise ValueError(
                f"singular matrix — LU backward substitution failed at row {i}; matrix has no unique inverse"
            )
        x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i + 1, n))) / U[i][i]

    return x


def solve_linear(A: Matrix, b: Vector) -> Vector:
    """Solve Ax = b using PLU decomposition.

    Solves LUx = Pb.

    Raises:
        ValueError: if matrix is singular
    """
    P, L, U = lu_decomposition(A)
    return _lu_solve(P, L, U, b)


def matrix_inverse(m: Matrix) -> Matrix:
    """Compute matrix inverse via PLU decomposition.

    Reuses a single P, L, U factorization and solves A * x_i = e_i
    for each column of the identity matrix to build the inverse.

    Raises:
        ValueError: if matrix is singular
    """
    n = len(m)
    P, L, U = lu_decomposition(m)
    inv = [[0.0] * n for _ in range(n)]

    for col in range(n):
        # e is the standard basis vector
        b = [0.0] * n
        b[col] = 1.0
        x = _lu_solve(P, L, U, b)
        for row in range(n):
            inv[row][col] = x[row]

    return inv


def power_iteration(
    m: Matrix,
    max_iter: int = 1000,
    tol: float = NEWTON_TOLERANCE,
) -> tuple[float, Vector]:
    """Find the dominant eigenvalue and eigenvector by power iteration.

    Von Mises iteration (1929): repeatedly apply ``A``, renormalize, and read
    the eigenvalue off the Rayleigh quotient ``vᵗAv / vᵗv``.

    Convergence is decided on the **residual** ``‖Av − λv‖``, not on successive
    Rayleigh quotients agreeing. That distinction matters: the quotient can sit
    still while ``v`` is nowhere near an eigenvector. On ``[[3, 4], [4, -3]]``
    (eigenvalues +5 and −5) the old quotient test exited at iteration two and
    returned 4.0 — a number that is not an eigenvalue at all — because the
    iterate oscillates between two directions instead of converging.

    That oscillation is the method's fundamental limitation, not a bug: power
    iteration needs ``|λ₁| > |λ₂|`` strictly. When the residual test cannot be
    met this function now says so instead of returning a plausible-looking
    wrong answer.

    Args:
        m: square matrix.
        max_iter: iteration limit.
        tol: residual tolerance, scaled by ``max(1, |λ|)``.

    Returns:
        ``(eigenvalue, unit eigenvector)``. If the iterate collapses to zero —
        a nilpotent or zero matrix, where ``A^k v → 0`` — returns ``0.0`` with
        the last iterate, which is the correct dominant eigenvalue there.

    Raises:
        ValueError: if the residual never falls below the tolerance, which
            means ``|λ₁|`` is not strictly dominant (equal-magnitude or complex
            conjugate pair). Use a shifted or deflated iteration instead.
    """
    n = len(m)
    # A non-degenerate deterministic start. All-ones is orthogonal to any
    # eigenvector of the form (1, -1, ...), which silently costs the dominant
    # direction on symmetric matrices that have one.
    v = [1.0 / (i + 1) for i in range(n)]

    # Initial scaling
    max_val = max(abs(x) for x in v)
    v = [x / max_val for x in v]

    eigenvalue = 0.0
    for _ in range(max_iter):
        # w = A * v
        w = [sum(m[i][j] * v[j] for j in range(n)) for i in range(n)]

        # Scaling to prevent overflow in large systems
        # norm = sqrt(sum(w_i^2)). CPython floats overflow to inf rather
        # than raising OverflowError, so we detect both cases and fall back
        # to absolute-max scaling, which is safe for any magnitude.
        squared_sum = sum(x * x for x in w)
        if math.isinf(squared_sum):
            norm = max(abs(x) for x in w)
        else:
            try:
                norm = math.sqrt(squared_sum)
            except OverflowError:  # pragma: no cover - defensive for non-CPython libm
                # Defensive: still raised on some platforms for subnormal inputs
                norm = max(abs(x) for x in w)

        if norm < NEAR_ZERO:
            # A^k v collapsed to zero: the dominant eigenvalue is 0.
            return 0.0, v

        v_new = [x / norm for x in w]

        # Rayleigh quotient: (v^T * A * v) / (v^T * v)
        # Accurate for any normalization (L2 or L-inf)
        numerator = sum(v_new[i] * sum(m[i][j] * v_new[j] for j in range(n)) for i in range(n))
        denominator = sum(vi * vi for vi in v_new)
        new_eigenvalue = numerator / denominator if denominator > NEAR_ZERO else 0.0

        # Residual test: is v_new actually an eigenvector for new_eigenvalue?
        # Compared squared, so the tolerance means "‖Av − λv‖ <= tol·max(1,|λ|)"
        # without a second sqrt call on the hot path.
        av = [sum(m[i][j] * v_new[j] for j in range(n)) for i in range(n)]
        residual_sq = sum((av[i] - new_eigenvalue * v_new[i]) ** 2 for i in range(n))
        limit = tol * max(1.0, abs(new_eigenvalue))
        if residual_sq <= limit * limit:
            return new_eigenvalue, v_new
        eigenvalue = new_eigenvalue
        v = v_new

    raise ValueError(
        f"power iteration did not converge in {max_iter} iterations "
        f"(last Rayleigh quotient {eigenvalue!r}, residual {residual_sq**0.5:.3e}); "
        "|lambda_1| is probably not strictly dominant — an equal-magnitude or "
        "complex-conjugate pair needs a shifted or deflated iteration instead"
    )


def gram_schmidt(vectors: list[Vector]) -> list[Vector]:
    """Gram-Schmidt orthonormalization.

    Produces an orthonormal set from the input vectors.
    [Trefethen & Bau, Lecture 8]

    Args:
        vectors: list of linearly independent vectors

    Returns:
        orthonormal basis vectors
    """
    ortho: list[Vector] = []
    for v in vectors:
        u = finite_numbers(v, "vector")
        for q in ortho:
            proj = sum(u[i] * q[i] for i in range(len(u)))
            u = [u[i] - proj * q[i] for i in range(len(u))]
        norm = math.hypot(*u)
        if norm < NEAR_ZERO:
            continue
        ortho.append([x / norm for x in u])
    return ortho


def qr_decomposition(m: Matrix) -> tuple[Matrix, Matrix]:
    """QR decomposition via Householder reflections.

    Factorizes A (n×n) into an orthogonal matrix Q and upper-triangular R
    such that A = Q R. Householder triangularization is backward stable and
    preferred over classical Gram-Schmidt for numerical work.

    Reference:
        Householder, A. S. (1958). "Unitary triangularization of a
        nonsymmetric matrix." Journal of the ACM, 5(4), 339-342.
        See also Golub & Van Loan, §5.2; Trefethen & Bau, Lecture 10.

    Args:
        m: square matrix

    Returns:
        (Q, R) with Q orthogonal and R upper triangular
    """
    n = len(m)
    R = [finite_numbers(row, "matrix") for row in m]
    Q = identity(n)

    for k in range(n - 1):
        # column vector x = R[k:, k]
        x = [R[i][k] for i in range(k, n)]
        norm_x = math.hypot(*x)
        if norm_x < NEAR_ZERO:
            continue
        # Scale the column first so Householder vector construction cannot
        # overflow (x - alpha would overflow for entries near 1e308).
        scaled_x = [xi / norm_x for xi in x]
        alpha = -1.0 if scaled_x[0] >= 0 else 1.0
        v = scaled_x[:]
        v[0] -= alpha
        norm_v = math.hypot(*v)
        if norm_v < NEAR_ZERO:  # pragma: no cover - unreachable: norm_x>0 implies norm_v>0
            continue
        v = [vi / norm_v for vi in v]

        # apply H = I - 2 v v^T to R (rows k..n-1); subtract the rank-one term
        # in two steps so 2 * dot cannot overflow when dot is near 1e308.
        for j in range(n):
            dot_vr = sum(v[i] * R[k + i][j] for i in range(n - k))
            for i in range(n - k):
                R[k + i][j] -= v[i] * dot_vr
                R[k + i][j] -= v[i] * dot_vr

        # accumulate Q = Q H (columns k..n-1)
        for i in range(n):
            dot_qv = sum(Q[i][k + j] * v[j] for j in range(n - k))
            for j in range(n - k):
                Q[i][k + j] -= 2.0 * dot_qv * v[j]

    return Q, R


def vector_norm(v: Vector, p: float = 2.0) -> float:
    """p-norm of a vector. ``p=2`` is Euclidean; ``p`` must be positive.

    For ``p == math.inf`` returns the max absolute entry.
    """
    if not v:
        raise ValueError("vector must be non-empty")
    values = finite_numbers(v, "vector")
    if p == math.inf:
        return max(abs(x) for x in values)
    p = finite_number(p, "p")
    if p <= 0:
        raise ValueError("p must be positive (or math.inf)")
    if p == 2:
        return math.hypot(*values)
    scale = max(abs(x) for x in values)
    if scale == 0.0:
        return 0.0
    total = scale * (sum((abs(x) / scale) ** p for x in values) ** (1.0 / p))
    if not math.isfinite(total):
        raise OverflowError("vector norm overflow: result is not finite")
    return float(total)


def frobenius_norm(m: Matrix) -> float:
    """Frobenius norm ``√(Σ_ij a_ij²)``."""
    if not m or not m[0]:
        raise ValueError("matrix must be non-empty")
    return math.hypot(*[value for row in m for value in finite_numbers(row, "matrix")])


def matrix_trace(m: Matrix) -> float:
    """Trace of a square matrix."""
    n = len(m)
    if n == 0 or any(len(row) != n for row in m):
        raise ValueError("matrix must be square and non-empty")
    return sum(m[i][i] for i in range(n))


def _require_square_finite(m: Matrix, name: str = "matrix") -> int:
    """Validate a square matrix with finite real entries; return its side length.

    Cholesky indexes ``m[i][j]`` for every ``i, j < n`` where ``n = len(m)``.
    A non-square or ragged input therefore runs off the end of a row (an
    opaque ``IndexError``) or, worse, silently ignores its extra columns and
    returns a factorization of a *different* matrix. A non-finite entry slips
    past the positive-pivot test entirely, because ``nan <= 0`` is ``False``,
    so ``math.sqrt(nan)`` produces an all-``nan`` ``L`` that the caller
    mistakes for a decomposition.

    Args:
        m: candidate matrix.
        name: label used in the error message.

    Returns:
        The validated side length ``n``.

    Raises:
        ValueError: if ``m`` is empty, not rectangular, not square, or holds
            a NaN or infinite entry.
    """
    if not m:
        raise ValueError(f"{name} must be a non-empty square matrix")
    n = len(m)
    width = len(m[0])
    for row_index, row in enumerate(m):
        if len(row) != width:
            raise ValueError(
                f"{name} is ragged: row 0 has {width} column(s) but row {row_index} has {len(row)}"
            )
        for column_index, value in enumerate(row):
            if not math.isfinite(value):
                raise ValueError(
                    f"{name} has a non-finite entry at "
                    f"({row_index}, {column_index}); Cholesky decomposition "
                    "requires finite real input"
                )
    if width != n:
        raise ValueError(
            f"{name} must be square: it has {n} row(s) and {width} column(s); "
            "Cholesky decomposition is only defined for square matrices"
        )
    return n


# Relative tolerance for the symmetry test below. Cholesky is only defined
# for symmetric input, but a caller may build the matrix through arithmetic
# whose round-off leaves ``a[i][j]`` and ``a[j][i]`` differing in the last few
# bits. The tolerance is scaled by the matrix magnitude so it is neither
# vacuous for large entries nor so tight that round-off fails the check.
_CHOLESKY_SYMMETRY_TOLERANCE = 1e-9


def cholesky(m: Matrix) -> Matrix:
    """Cholesky decomposition of a symmetric positive-definite matrix.

    Returns the lower-triangular L such that A = L L^T. Roughly twice as
    efficient as LU for SPD systems and numerically stable.

    Reference:
        Benoît, C. (1924). "Note sur une méthode de résolution des équations
        normales... (Procédé du Commandant Cholesky)." Bulletin Géodésique,
        2, 67-77. See also Golub & Van Loan, §4.2.

    Positive-definiteness is *verified*, not assumed. For a symmetric matrix
    the pivot test ``m[i][i] - Σ L[i][k]² <= 0`` is a complete decision
    procedure: a real lower-triangular ``L`` exists if and only if the matrix
    is positive definite, so a non-positive pivot is detected rather than
    turned into ``math.sqrt`` of a negative number. Non-symmetric input is
    rejected too, because the pivot test says nothing about symmetry and a
    non-symmetric matrix would otherwise yield an ``L`` with
    ``L Lᵀ != A``.

    Args:
        m: symmetric positive-definite matrix.

    Returns:
        lower-triangular matrix L with A = L L^T

    Raises:
        ValueError: if the matrix is empty, not square, holds a non-finite
            entry, is not symmetric, or is not positive definite.
    """
    n = _require_square_finite(m, "matrix")
    scale = max(abs(value) for row in m for value in row)
    symmetry_tolerance = _CHOLESKY_SYMMETRY_TOLERANCE * max(1.0, scale)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(m[i][j] - m[j][i]) > symmetry_tolerance:
                raise ValueError(
                    f"matrix is not symmetric: m[{i}][{j}] = {m[i][j]!r} but "
                    f"m[{j}][{i}] = {m[j][i]!r}; Cholesky decomposition "
                    "requires a symmetric positive-definite matrix (see "
                    "lu_decomposition for the general case)"
                )

    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                diag = m[i][i] - s
                if diag <= 0.0:
                    raise ValueError(
                        "matrix is not positive definite — Cholesky decomposition "
                        "requires symmetric positive definite input; check that the "
                        "matrix is symmetric and all eigenvalues > 0"
                    )
                L[i][j] = math.sqrt(diag)
            else:
                L[i][j] = (m[i][j] - s) / L[j][j]
    return L
