#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import unittest
import warnings

import numpy as np
import scipy.sparse as spa

from qpsolvers import Problem

from .problems import get_sd3310_problem

try:
    from qpsolvers.solvers.nppro_ import nppro_solve_problem, nppro_solve_qp

    class TestNPPro(unittest.TestCase):
        """Tests specific to NPPro."""

        def test_problem(self):
            problem = get_sd3310_problem()
            P, q, G, h, A, b, lb, ub = problem.unpack()
            self.assertIsNotNone(nppro_solve_qp(P, q, G, h, A, b, lb, ub))

        def test_multipliers_and_optimality(self):
            problem = get_sd3310_problem()
            solution = nppro_solve_problem(problem)
            self.assertTrue(solution.found)
            self.assertTrue(solution.is_optimal(1e-6))
            self.assertEqual(solution.extras["status"], "OPTIMAL")

        def test_sparse_matrices_give_the_same_solution(self):
            problem = get_sd3310_problem()
            P, q, G, h, A, b, lb, ub = problem.unpack()
            sP, sG, sA = (spa.csc_matrix(M) for M in (P, G, A))
            plain = nppro_solve_problem(problem)
            for sparse in (
                Problem(sP, q, sG, h, sA, b, lb, ub),
                Problem(P, q, sG, h, A, b, lb, ub),  # only one block sparse
            ):
                for presolve in (False, True):
                    solution = nppro_solve_problem(sparse, presolve=presolve)
                    self.assertTrue(solution.is_optimal(1e-6))
                    np.testing.assert_allclose(solution.x, plain.x, atol=1e-7)

        def test_presolve_gives_the_same_solution(self):
            problem = get_sd3310_problem()
            plain = nppro_solve_problem(problem)
            reduced = nppro_solve_problem(problem, presolve=True)
            self.assertTrue(reduced.is_optimal(1e-6))
            np.testing.assert_allclose(reduced.x, plain.x, atol=1e-7)

        def test_box_constraints(self):
            P = np.eye(3)
            q = np.array([-2.0, -2.0, 2.0])
            problem = Problem(P, q, lb=np.zeros(3), ub=np.ones(3))
            solution = nppro_solve_problem(problem)
            self.assertTrue(solution.is_optimal(1e-6))
            np.testing.assert_allclose(solution.x, [1.0, 1.0, 0.0])
            self.assertIsNotNone(solution.z_box)

        def test_positive_semidefinite_and_warm_start(self):
            P = np.diag([1.0, 0.0])
            q = np.array([-1.0, 1.0])
            lb, ub = np.full(2, -5.0), np.full(2, 5.0)
            problem = Problem(P, q, lb=lb, ub=ub)
            solution = nppro_solve_problem(problem, initvals=np.zeros(2))
            self.assertTrue(solution.is_optimal(1e-6))
            np.testing.assert_allclose(solution.x, [1.0, -5.0], atol=1e-6)

        def test_infeasible_problem_is_reported(self):
            P = np.eye(2)
            q = np.zeros(2)
            G = np.array([[1.0, 1.0], [-1.0, -1.0]])
            h = np.array([1.0, -3.0])
            solution = nppro_solve_problem(Problem(P, q, G, h))
            self.assertFalse(solution.found)
            self.assertEqual(solution.extras["status"], "INFEASIBLE")
            self.assertIn("certificate", solution.extras)

        def test_options_are_forwarded(self):
            problem = get_sd3310_problem()
            solution = nppro_solve_problem(problem, max_iter=1)
            self.assertFalse(solution.found)
            self.assertEqual(solution.extras["status"], "MAX_ITER")

        def test_generic_settings_are_translated(self):
            problem = get_sd3310_problem()
            solution = nppro_solve_problem(
                problem, eps_abs=1e-8, eps_rel=0.0, time_limit=0.0
            )
            self.assertTrue(solution.found)
            self.assertTrue(solution.is_optimal(1e-7))

        def test_impossible_bounds_are_infeasible(self):
            P = np.eye(2)
            q = np.zeros(2)
            for lb, ub in (
                (np.array([np.inf, 0.0]), None),
                (None, np.array([-np.inf, 0.0])),
            ):
                solution = nppro_solve_problem(Problem(P, q, lb=lb, ub=ub))
                self.assertFalse(solution.found)
                self.assertEqual(solution.extras["status"], "INFEASIBLE")
            G = np.ones((1, 2))
            solution = nppro_solve_problem(
                Problem(P, q, G, np.array([-np.inf]))
            )
            self.assertEqual(solution.extras["status"], "INFEASIBLE")

        def test_slightly_asymmetric_cost_matrix(self):
            P = np.array([[2.0, 1.0 + 1e-9], [1.0, 2.0]])
            q = np.array([-1.0, -1.0])
            solution = nppro_solve_problem(Problem(P, q))
            self.assertTrue(solution.found)

except ImportError as exn:  # solver not installed
    warnings.warn(f"Skipping NPPro tests: {exn}")
