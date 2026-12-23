#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unit tests for pyqpmad."""

import unittest
import warnings

import numpy as np
import scipy.sparse as spa

from qpsolvers import Problem
from qpsolvers.exceptions import ProblemError

from .problems import get_sd3310_problem

try:
    from qpsolvers.solvers.pyqpmad_ import (
        pyqpmad_solve_problem,
        pyqpmad_solve_qp,
    )

    class TestPyqpmad(unittest.TestCase):
        """Test fixture for the pyqpmad solver."""

        def setUp(self):
            """Prepare test fixture."""
            warnings.simplefilter("ignore", category=UserWarning)

        def test_not_sparse(self):
            """Raise a ProblemError on sparse problems."""
            problem = get_sd3310_problem()
            P, q, G, h, A, b, _, _ = problem.unpack()
            P = spa.csc_matrix(P)
            with self.assertRaises(ProblemError):
                pyqpmad_solve_qp(P, q, G, h, A, b)

        def test_cost_matrix_unchanged(self):
            """Solving does not overwrite a Fortran-ordered cost matrix."""
            P = np.array([[4.0, 1.0], [1.0, 2.0]], order="F")
            P_before = P.copy()
            q = np.array([1.0, -2.0])
            A = np.array([[1.0, 1.0]])
            b = np.array([1.0])
            problem = Problem(P, q, A=A, b=b)
            for _ in range(2):
                solution = pyqpmad_solve_problem(problem)
                self.assertTrue(np.array_equal(P, P_before))
                # Reference values from solving the KKT system by hand
                self.assertTrue(np.allclose(solution.x, [-0.5, 1.5]))
                self.assertTrue(np.allclose(solution.y, [-0.5]))

        def test_box_constraints(self):
            """Test solving a problem with only box constraints."""
            P = np.array([[1.0, 0.0], [0.0, 1.0]])
            q = np.array([-1.0, -1.0])
            lb = np.array([0.0, 0.0])
            ub = np.array([0.5, 0.5])
            x = pyqpmad_solve_qp(P, q, lb=lb, ub=ub)
            self.assertIsNotNone(x)
            self.assertTrue(np.allclose(x, [0.5, 0.5]))

except ImportError as exn:  # solver not installed
    warnings.warn(f"Skipping pyqpmad tests: {exn}")
