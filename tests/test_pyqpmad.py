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

        def test_box_constraints(self):
            """Test solving a problem with only box constraints."""
            P = np.array([[1.0, 0.0], [0.0, 1.0]])
            q = np.array([-1.0, -1.0])
            lb = np.array([0.0, 0.0])
            ub = np.array([0.5, 0.5])
            x = pyqpmad_solve_qp(P, q, lb=lb, ub=ub)
            self.assertIsNotNone(x)
            self.assertTrue(np.allclose(x, [0.5, 0.5]))

        def test_fixed_box_bound_dual(self):
            """Return the dual of a box bound with lb[i] == ub[i]."""
            P = np.diag([1.0, 2.0, 3.0])
            q = np.array([-1.0, -1.0, -1.0])
            lb = np.array([0.5, -1.0, -1.0])
            ub = np.array([0.5, 1.0, 0.2])
            problem = Problem(P, q, lb=lb, ub=ub)
            solution = pyqpmad_solve_problem(problem)
            self.assertTrue(solution.found)
            self.assertTrue(np.allclose(solution.x, [0.5, 0.5, 0.2]))
            self.assertTrue(np.allclose(solution.z_box, [0.5, 0.0, 0.4]))
            self.assertTrue(solution.is_optimal(1e-8))

        def test_fixed_box_bound_with_equality_dual(self):
            """Recover y and the dual of a fixed bound jointly."""
            P = np.diag([1.0, 2.0, 3.0])
            q = np.array([-1.0, -1.0, -1.0])
            A = np.array([[1.0, 1.0, 1.0]])
            b = np.array([1.0])
            lb = np.array([0.5, -1.0, -1.0])
            ub = np.array([0.5, 1.0, 1.0])
            problem = Problem(P, q, A=A, b=b, lb=lb, ub=ub)
            solution = pyqpmad_solve_problem(problem)
            self.assertTrue(solution.found)
            self.assertTrue(np.allclose(solution.x, [0.5, 0.3, 0.2]))
            self.assertTrue(np.allclose(solution.y, [0.4]))
            self.assertTrue(np.allclose(solution.z_box, [0.1, 0.0, 0.0]))
            self.assertTrue(solution.is_optimal(1e-8))

except ImportError as exn:  # solver not installed
    warnings.warn(f"Skipping pyqpmad tests: {exn}")
