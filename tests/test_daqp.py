#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unit tests for DAQP."""

import unittest
import warnings

import numpy as np

from qpsolvers import Problem, solve_problem

try:
    import daqp  # noqa: F401

    class TestDAQP(unittest.TestCase):
        """Test fixture for the DAQP solver."""

        def test_inconsistent_equalities(self):
            """Inconsistent equality constraints are not reported solved."""
            P, q = 2.0 * np.eye(2), np.array([-2.0, -6.0])
            A = np.array([[1.0, 0.0], [1.0, 0.0]])
            problem = Problem(P, q, A=A, b=np.array([0.0, 1.0]))
            solution = solve_problem(problem, solver="daqp")
            self.assertFalse(solution.found)

        def test_inconsistent_equalities_with_bounds(self):
            """Inconsistent equalities with bounds are reported infeasible."""
            P = 2.0 * np.eye(2)
            q = np.array([-2.0, -6.0])
            G = np.array([[1.0, 1.0]])
            h = np.array([10.0])
            A = np.array([[1.0, 0.0], [1.0, 0.0]])
            b = np.array([0.0, 1.0])
            lb = np.array([-5.0, -5.0])
            ub = np.array([5.0, 5.0])
            solution = solve_problem(
                Problem(P, q, G=G, h=h, A=A, b=b, lb=lb, ub=ub),
                solver="daqp",
            )
            self.assertFalse(solution.found)

        def test_feasible_equality_with_bounds(self):
            """Feasible equality with bounds solves to expected optimum."""
            P = 2.0 * np.eye(2)
            q = np.array([-2.0, -6.0])
            G = np.array([[1.0, 1.0]])
            h = np.array([10.0])
            A = np.array([[1.0, 0.0]])
            b = np.array([0.0])
            lb = np.array([-5.0, -5.0])
            ub = np.array([5.0, 5.0])
            solution = solve_problem(
                Problem(P, q, G=G, h=h, A=A, b=b, lb=lb, ub=ub),
                solver="daqp",
            )
            self.assertTrue(solution.found)
            self.assertTrue(np.allclose(solution.x, [0.0, 3.0]))
            self.assertLess(solution.primal_residual(), 1e-10)

except ImportError as exn:  # solver not installed
    warnings.warn(f"Skipping DAQP tests: {exn}")
