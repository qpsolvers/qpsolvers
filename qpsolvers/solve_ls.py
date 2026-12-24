#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Solve linear least squares."""

from typing import Optional, Union

import numpy as np
import scipy.sparse as spa

from .problem import Problem
from .solve_qp import solve_qp


def __solve_dense_ls(
    R: Union[np.ndarray, spa.csc_matrix],
    s: np.ndarray,
    G: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    h: Optional[np.ndarray] = None,
    A: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    W: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    solver: Optional[str] = None,
    initvals: Optional[np.ndarray] = None,
    verbose: bool = False,
    **kwargs,
) -> Optional[np.ndarray]:
    # Promote before normal-equation products and negation can overflow.
    R = R.astype(np.result_type(R.dtype, np.float64), copy=False)
    WR: Union[np.ndarray, spa.csc_matrix] = (
        R if W is None else W @ R  # type: ignore[assignment]
    )
    P_: Union[np.ndarray, spa.csc_matrix] = (
        R.T @ WR  # type: ignore[assignment]
    )
    P: Union[np.ndarray, spa.csc_matrix] = (
        P_ if isinstance(P_, np.ndarray) else P_.tocsc()
    )
    q = -(s.T @ WR)
    return solve_qp(
        P,
        q,
        G,
        h,
        A,
        b,
        lb,
        ub,
        solver=solver,
        initvals=initvals,
        verbose=verbose,
        **kwargs,
    )


def __solve_sparse_ls(
    R: Union[np.ndarray, spa.csc_matrix],
    s: np.ndarray,
    G: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    h: Optional[np.ndarray] = None,
    A: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    W: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    solver: Optional[str] = None,
    initvals: Optional[np.ndarray] = None,
    verbose: bool = False,
    **kwargs,
) -> Optional[np.ndarray]:
    m, n = R.shape
    eye_m = spa.eye(m, format="csc")
    q = np.zeros(n + m)

    # We know the RHS of this assignment is CSC from the format kwarg
    P_: spa.csc_matrix = spa.block_diag(  # type: ignore[assignment]
        [spa.csc_matrix((n, n)), eye_m if W is None else W],
        format="csc",
    )

    P, q, G, h, A, b, lb, ub = Problem(P_, q, G, h, A, b, lb, ub).unpack()
    if G is not None:
        G = spa.hstack(  # type: ignore[call-overload]
            [G, spa.csc_matrix((G.shape[0], m))],
            format="csc",
        )
    if A is not None:
        A = spa.hstack(  # type: ignore[call-overload]
            [A, spa.csc_matrix((A.shape[0], m))],
            format="csc",
        )
    Rx_minus_y = spa.hstack(  # type: ignore[call-overload]
        [R, -eye_m],
        format="csc",
    )
    if A is not None and b is not None:  # help mypy
        A = spa.vstack(  # type: ignore[call-overload]
            [A, Rx_minus_y],
            format="csc",
        )
        b = np.hstack([b, np.asarray(s).reshape(-1)])
    else:  # no input equality constraint
        A = Rx_minus_y
        b = s
    if lb is not None:
        lb = np.hstack([lb, np.full((m,), -np.inf)])
    if ub is not None:
        ub = np.hstack([ub, np.full((m,), np.inf)])
    if initvals is not None:
        x0 = np.asarray(initvals).reshape(-1)
        residual = R @ x0 - np.asarray(s).reshape(-1)
        initvals = np.hstack([x0, residual])

    xy = solve_qp(
        P,
        q,
        G,
        h,
        A,
        b,
        lb,
        ub,
        solver=solver,
        initvals=initvals,
        verbose=verbose,
        **kwargs,
    )

    return xy[:n] if xy is not None else None


def solve_ls(
    R: Union[np.ndarray, spa.csc_matrix],
    s: np.ndarray,
    G: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    h: Optional[np.ndarray] = None,
    A: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    W: Optional[Union[np.ndarray, spa.csc_matrix]] = None,
    solver: Optional[str] = None,
    initvals: Optional[np.ndarray] = None,
    verbose: bool = False,
    sparse_conversion: Optional[bool] = None,
    **kwargs,
) -> Optional[np.ndarray]:
    r"""Solve a constrained weighted linear Least Squares problem.

    The linear least squares is defined as:

    .. math::

        \begin{split}\begin{array}{ll}
            \underset{x}{\mbox{minimize}} &
                \frac12 \| R x - s \|^2_W
                = \frac12 (R x - s)^T W (R x - s) \\
            \mbox{subject to}
                & G x \leq h          \\
                & A x = b             \\
                & lb \leq x \leq ub
        \end{array}\end{split}

    using the QP solver selected by the ``solver`` keyword argument.

    Parameters
    ----------
    R :
        Union[np.ndarray, spa.csc_matrix] factor of the cost function (most
        solvers require :math:`R^T W R` to be positive definite, which means
        :math:`R` should have full row rank).
    s :
        Vector term of the cost function.
    G :
        Linear inequality matrix.
    h :
        Linear inequality vector.
    A :
        Linear equality matrix.
    b :
        Linear equality vector.
    lb :
        Lower bound constraint vector.
    ub :
        Upper bound constraint vector.
    W :
        Definite symmetric weight matrix used to define the norm of the cost
        function. The standard L2 norm (W = Identity) is used by default.
    solver :
        Name of the QP solver, to choose in
        :data:`qpsolvers.available_solvers`. This argument is mandatory.
    initvals :
        Vector of initial `x` values used to warm-start the solver.
    verbose :
        Set to `True` to print out extra information.
    sparse_conversion :
        Set to `True` to use a sparse conversion strategy and to `False` to use
        a dense strategy. By default, the conversion strategy to follow is
        determined by the sparsity of :math:`R` (sparse if CSC matrix, dense
        otherwise). See Notes below.

    Returns
    -------
    :
        Optimal solution if found, otherwise ``None``.

    Note
    ----
    Some solvers (like quadprog) will require a full-rank matrix :math:`R`,
    while others (like ProxQP or QPALM) can work even when :math:`R` has a
    non-empty nullspace.

    Notes
    -----
    This function implements two strategies to convert the least-squares cost
    :math:`(R, s)` to a quadratic-programming cost :math:`(P, q)`: one that
    assumes :math:`R` is dense, and one that assumes :math:`R` is sparse. These
    two strategies are detailed in `this note
    <https://scaron.info/blog/conversion-from-least-squares-to-quadratic-programming.html>`__.
    The sparse strategy introduces extra variables :math;`y = R x` and will
    likely perform better on sparse problems, although this may not always be
    the case (for instance, it may perform worse if :math:`R` has many more
    rows than columns).

    Extra keyword arguments given to this function are forwarded to the
    underlying solvers. For example, OSQP has a setting `eps_abs` which we can
    provide by ``solve_ls(R, s, G, h, solver='osqp', eps_abs=1e-4)``.
    """
    if sparse_conversion is None:
        sparse_conversion = not isinstance(R, np.ndarray)
    if sparse_conversion:
        return __solve_sparse_ls(
            R, s, G, h, A, b, lb, ub, W, solver, initvals, verbose, **kwargs
        )
    return __solve_dense_ls(
        R, s, G, h, A, b, lb, ub, W, solver, initvals, verbose, **kwargs
    )
