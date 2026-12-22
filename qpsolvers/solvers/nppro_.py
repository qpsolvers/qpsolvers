#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Solver interface for `NPPro <https://github.com/ottapav/nppro>`__.

NPPro implements the Newton Projection with Proportioning method
[Otta2025]_, an active-set method for convex quadratic and linear programs
with box and affine constraints. It handles positive definite and positive
semidefinite cost matrices as well as linear programs, and reports verified
certificates of infeasibility and unboundedness. It is designed for
problems of small to medium size.

Sparse matrices are passed on to NPPro, which keeps them sparse from the
version that provides ``nppro.CsrMatrix`` (older versions make a dense copy).
NPPro still factorizes densely, so it is listed as a dense solver: its memory
grows with the square of the number of variables.

**Warm-start:** this solver interface supports warm starting 🔥
"""

import time
import warnings
from typing import Any, Optional

import nppro
import numpy as np
import scipy.sparse as spa

from ..problem import Problem
from ..solution import Solution


def _options(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Translate generic solver settings to NPPro options.

    ``eps_abs`` sets ``tol_primal`` and ``tol_dual``, ``eps_rel`` sets
    ``tol_rel`` (absolute and relative tolerances, as for OSQP). A
    ``time_limit`` of zero or less means no limit. Options named in NPPro's
    own terms pass unchanged.
    """
    out = dict(kwargs)
    eps_abs = out.pop("eps_abs", None)
    eps_rel = out.pop("eps_rel", None)
    if eps_abs is not None:
        out.setdefault("tol_primal", eps_abs)
        out.setdefault("tol_dual", eps_abs)
    if eps_rel is not None:
        out.setdefault("tol_rel", eps_rel)
    if out.get("time_limit") is not None and out["time_limit"] <= 0:
        del out["time_limit"]
    return out


def _has_impossible_bound(
    h: Optional[np.ndarray],
    b: Optional[np.ndarray],
    lb: Optional[np.ndarray],
    ub: Optional[np.ndarray],
) -> bool:
    """Check for a lower bound at +inf or an upper bound at -inf."""
    for bound, bad in (
        (h, -np.inf),
        (b, np.inf),
        (b, -np.inf),
        (lb, np.inf),
        (ub, -np.inf),
    ):
        if bound is not None and np.any(bound == bad):
            return True
    return False


def _stack(rows: list) -> Any:
    """Stack the constraint blocks, in CSR format if one of them is sparse."""
    if not rows:
        return None
    if any(spa.issparse(block) for block in rows):
        return spa.vstack(rows, format="csr")
    return np.vstack(rows)


def nppro_solve_problem(
    problem: Problem,
    initvals: Optional[np.ndarray] = None,
    verbose: bool = False,
    presolve: bool = False,
    **kwargs,
) -> Solution:
    """Solve a quadratic program using NPPro.

    Parameters
    ----------
    problem :
        Quadratic program to solve.
    initvals :
        Warm-start guess vector for the primal solution.
    verbose :
        Set to `True` to print out extra information.
    presolve :
        Reduce the rows of the constraint matrix first (empty, singleton and
        parallel rows, see :func:`nppro.presolve`). The solution still refers
        to the original problem.

    Returns
    -------
    :
        Solution returned by the solver. Its ``extras`` hold the NPPro
        ``status`` (a name of :class:`nppro.Status`: ``"OPTIMAL"``,
        ``"SUBOPTIMAL"``, ``"INFEASIBLE"``, ``"UNBOUNDED"``,
        ``"MAX_ITER"``, ``"TIME_LIMIT"``, ``"INTERRUPTED"`` or
        ``"NUMERICAL_ERROR"``), its ``message``, the number of iterations
        ``iter`` and, for infeasible and unbounded problems, the
        ``certificate`` (a Farkas vector or a ray).

    Raises
    ------
    ValueError
        If the cost matrix is not symmetric (up to a relative 1e-6) or not
        positive semidefinite, or if the problem data contain NaN values.

    Notes
    -----
    Keyword arguments are forwarded to :class:`nppro.Options`, with
    ``eps_abs`` and ``eps_rel`` translated (see below). For instance, we can
    call ``nppro_solve_qp(P, q, G, h, eps_abs=1e-8, max_iter=500)``. The
    solver settings include the following:

    .. list-table::
       :widths: 30 70
       :header-rows: 1

       * - Name
         - Description
       * - ``max_iter``
         - Maximum number of active-set iterations.
       * - ``time_limit``
         - Run time limit in seconds (zero or less: no limit).
       * - ``eps_abs``
         - Absolute tolerance, sets ``tol_primal`` and ``tol_dual``.
       * - ``eps_rel``
         - Relative tolerance, sets ``tol_rel``.
       * - ``tol_primal``
         - Tolerance on constraint violation.
       * - ``tol_dual``
         - Tolerance on the optimality residuals.
       * - ``prox_rho``
         - Weight of the proximal term for a semidefinite cost matrix.

    Check out the `NPPro documentation
    <https://github.com/ottapav/nppro>`__ for all available options.

    A ``SUBOPTIMAL`` status (a KKT point whose residuals miss the
    tolerance by what the rounding errors of the problem allow) counts as
    found, with a warning.

    NPPro is compiled by numba on first use and cached on disk: the first
    solve after installing it takes about a minute. Call ``nppro.compile()``
    once beforehand to move that cost out of the first solve.
    """
    build_start_time = time.perf_counter()
    P, q, G, h, A, b, lb, ub = problem.unpack()
    if _has_impossible_bound(h, b, lb, ub):
        solution = Solution(problem)
        solution.found = False
        solution.extras = {
            "status": "INFEASIBLE",
            "iter": 0,
            "message": "a bound is +inf from below or -inf from above",
        }
        return solution

    # One block of affine rows [G; A]: -inf <= G x <= h and b <= A x <= b
    rows, lbA, ubA = [], [], []
    if G is not None and h is not None:
        rows.append(G)
        lbA.append(np.full(h.shape, -np.inf))
        ubA.append(h)
    if A is not None and b is not None:
        rows.append(A)
        lbA.append(b)
        ubA.append(b)
    m_ineq = 0 if G is None else G.shape[0]

    nppro_problem = nppro.Problem(
        P,
        q,
        _stack(rows),
        lb,
        ub,
        np.concatenate(lbA) if lbA else None,
        np.concatenate(ubA) if ubA else None,
    )
    options = nppro.Options(verbose=verbose, **_options(kwargs))
    if presolve:
        solver = nppro.Solver(nppro.presolve(nppro_problem), options)
    else:
        solver = nppro.Solver(nppro_problem, options)

    solve_start_time = time.perf_counter()
    result = solver.solve(initvals)
    solve_end_time = time.perf_counter()

    solution = Solution(problem)
    solution.found = result.status in (
        nppro.Status.OPTIMAL,
        nppro.Status.SUBOPTIMAL,
    )
    solution.extras = {
        "status": result.status.name,
        "iter": result.iterations,
        "message": result.message,
    }
    if result.status is nppro.Status.SUBOPTIMAL:
        warnings.warn(f"NPPro: {result.message}")
    if solution.found:
        solution.x = np.array(result.x)
        solution.obj = float(result.objective)
        lam_A = np.array(result.lam_A)
        solution.z = lam_A[:m_ineq]
        solution.y = lam_A[m_ineq:]
        solution.z_box = np.array(result.lam_x)
    elif result.certificate is not None:
        solution.extras["certificate"] = np.array(result.certificate)
    solution.build_time = solve_start_time - build_start_time
    solution.solve_time = solve_end_time - solve_start_time
    return solution


def nppro_solve_qp(
    P: np.ndarray,
    q: np.ndarray,
    G: Optional[np.ndarray] = None,
    h: Optional[np.ndarray] = None,
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    initvals: Optional[np.ndarray] = None,
    verbose: bool = False,
    presolve: bool = False,
    **kwargs,
) -> Optional[np.ndarray]:
    r"""Solve a quadratic program using NPPro.

    The quadratic program is defined as:

    .. math::

        \begin{split}\begin{array}{ll}
            \underset{x}{\mbox{minimize}} &
                \frac{1}{2} x^T P x + q^T x \\
            \mbox{subject to}
                & G x \leq h                \\
                & A x = b                   \\
                & lb \leq x \leq ub
        \end{array}\end{split}

    It is solved using NPPro.

    Parameters
    ----------
    P :
        Positive semidefinite cost matrix.
    q :
        Cost vector.
    G :
        Linear inequality constraint matrix.
    h :
        Linear inequality constraint vector.
    A :
        Linear equality constraint matrix.
    b :
        Linear equality constraint vector.
    lb :
        Lower bound constraint vector.
    ub :
        Upper bound constraint vector.
    initvals :
        Warm-start guess vector for the primal solution.
    verbose :
        Set to `True` to print out extra information.
    presolve :
        Reduce the rows of the constraint matrix first.

    Returns
    -------
    :
        Primal solution to the QP, if found, otherwise ``None``.

    Notes
    -----
    See the Notes section in :func:`nppro_solve_problem`.
    """
    problem = Problem(P, q, G, h, A, b, lb, ub)
    solution = nppro_solve_problem(
        problem, initvals, verbose, presolve, **kwargs
    )
    return solution.x if solution.found else None
