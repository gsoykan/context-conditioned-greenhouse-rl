"""Online identification of model coefficients from routine climate measurements.

The estimators fit the model's own one-step prediction to measured transitions. For a candidate
value of a coefficient they predict the next state from the measured state, the applied controls
and the weather of each step, compare the state equations the coefficient enters (read off the
model, not declared by hand) with what was measured, and update the candidate by Gauss-Newton with
the exact derivative of the integrator. The cover heat-transfer coefficient and the radiative heat
load both enter the temperature balance only, so they are identified from the indoor temperature,
the outdoor weather and the controls: what a climate computer records in any greenhouse.

:class:`CoefficientEstimator` fits one coefficient and :class:`JointCoefficientEstimator` several at
once. :class:`OnlineEstimator` runs either causally along a season, refitting over a rolling window
after every step, as the estimated policy and the estimated-parameter MPC use it. The derivation,
the solver settings and the known bias of the method are given in the paper's appendix on the
physical estimator.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import casadi
import numpy as np
from lettuce_greenhouse_gym import MODEL_COEFFS, ParameterSet
from lettuce_greenhouse_gym.model.vanhenten import VanHentenLettuce
from lettuce_greenhouse_gym.variables.states import STATE
from numpy.typing import NDArray

BOUNDS = (0.05, 20.0)
"""The range an estimate is kept in, as multiples of the coefficient's nominal value: wide enough
for any value the experiments test, narrow enough that a window without information cannot send the
iterate to zero or infinity."""


def entered_rows(model: VanHentenLettuce, known: ParameterSet, name: str) -> tuple[int, ...]:
    """The state equations whose right-hand side depends on the coefficient ``name``.

    The dependency is read from the model's symbolic equations, with only ``name`` left symbolic,
    so a coefficient is looked for exactly where the model uses it.
    """
    x = casadi.SX.sym("x", STATE.size)
    u = casadi.SX.sym("u", model.controls.size)
    v = casadi.SX.sym("v", model.exogenous.size)
    theta = casadi.SX.sym("theta")
    c = casadi.SX(known.to_array())
    c[model.constants.idx(name)] = theta
    depends = casadi.which_depends(model.rhs(x, u, v, c, 0.0), theta, 1, True)
    rows = tuple(i for i, d in enumerate(depends) if d)
    if not rows:
        raise ValueError(f"{name} does not enter the dynamics; nothing to identify it from")
    return rows


def _check_window(x: NDArray[np.float64], u: NDArray[np.float64], v: NDArray[np.float64]) -> int:
    n = u.shape[0]
    if x.shape[0] != n + 1 or v.shape[0] != n:
        raise ValueError("x needs one more row than u and v")
    if n < 2:
        raise ValueError("at least two transitions are needed")
    return n


@dataclass(frozen=True, slots=True)
class Estimate:
    """One coefficient fitted to one window.

    ``stderr`` is in the coefficient's unit, from the residuals; it is large when the window carries
    little information about the coefficient, and it does not include the bias that measurement
    noise causes.
    """

    value: float
    stderr: float
    n_steps: int
    iterations: int
    converged: bool


class CoefficientEstimator:
    """Gauss-Newton prediction-error estimate of one coefficient through the model's integrator.

    ``known`` supplies every other coefficient (the model defaults if omitted) and the nominal
    value of ``name``. ``bounds`` keeps the iterate in a physical range, by default :data:`BOUNDS`
    times the nominal value. ``dt`` is the step of the measured transitions, in seconds.
    """

    def __init__(
        self,
        name: str,
        known: ParameterSet | None = None,
        *,
        dt: float = 1800.0,
        bounds: tuple[float, float] | None = None,
        max_iter: int = 20,
        tol: float = 1e-8,
    ) -> None:
        self.name = name
        self.known = known if known is not None else ParameterSet.from_defaults(MODEL_COEFFS)
        self.dt = dt
        self.max_iter = max_iter
        self.tol = tol
        model = VanHentenLettuce(self.known)
        nominal = self.known.get(name)
        self.bounds = bounds if bounds is not None else (BOUNDS[0] * nominal, BOUNDS[1] * nominal)
        self.rows = entered_rows(model, self.known, name)

        x = casadi.SX.sym("x", STATE.size)
        u = casadi.SX.sym("u", model.controls.size)
        v = casadi.SX.sym("v", model.exogenous.size)
        theta = casadi.SX.sym("theta")
        c = casadi.SX(self.known.to_array())
        c[model.constants.idx(name)] = theta
        pred = model.build_integrator(dt)(x, u, v, c)[list(self.rows)]
        self._predict = casadi.Function(
            "predict", [x, u, v, theta], [pred, casadi.jacobian(pred, theta)]
        )
        self._mapped: dict[int, casadi.Function] = {}

    def _batch(self, n: int) -> casadi.Function:
        if n not in self._mapped:
            self._mapped[n] = self._predict.map(n)
        return self._mapped[n]

    def estimate(
        self,
        x: NDArray[np.float64],
        u: NDArray[np.float64],
        v: NDArray[np.float64],
        start: float | None = None,
    ) -> Estimate:
        """Fit the coefficient to the transitions ``x[k] -> x[k+1]`` under ``u[k]`` and ``v[k]``.

        ``x`` has one more row than ``u`` and ``v``. Each state equation is weighted by the inverse
        spread of its measured one-step change, so equations of different units count alike. The
        iteration starts from ``start`` (the nominal value if omitted) and stops when an update
        moves the estimate by less than ``tol`` of its value.

        This is an equation-error method: each prediction starts from the *measured* previous
        state, so noise in the measurements biases the estimate, upward for an exchange coefficient,
        and more so as the signal shrinks.
        """
        x, u, v = (np.asarray(a, dtype=np.float64) for a in (x, u, v))
        n = _check_window(x, u, v)
        target = x[1:, list(self.rows)].T
        spread = np.std(np.diff(x[:, list(self.rows)], axis=0), axis=0)
        weight = 1.0 / np.maximum(spread, 1e-12)[:, None]
        batch = self._batch(n)
        theta = float(start) if start is not None else self.known.get(self.name)
        theta = float(np.clip(theta, *self.bounds))
        converged = False
        iterations = 0
        while iterations < self.max_iter:
            iterations += 1
            pred, jac = batch(x[:-1].T, u.T, v.T, np.full((1, n), theta))
            r = (np.asarray(pred) - target) * weight
            j = np.asarray(jac) * weight
            denom = float(np.sum(j * j))
            if denom <= 0.0:
                break
            step = -float(np.sum(r * j)) / denom
            new = float(np.clip(theta + step, *self.bounds))
            moved = abs(new - theta)
            theta = new
            if moved <= self.tol * max(abs(theta), 1e-12):
                converged = True
                break
        pred, jac = batch(x[:-1].T, u.T, v.T, np.full((1, n), theta))
        r = (np.asarray(pred) - target) * weight
        j = np.asarray(jac) * weight
        sigma2 = float(np.sum(r * r)) / max(r.size - 1, 1)
        jj = float(np.sum(j * j))
        stderr = float(np.sqrt(sigma2 / jj)) if jj > 0 else float("inf")
        return Estimate(theta, stderr, n, iterations, converged)


@dataclass(frozen=True, slots=True)
class JointEstimate:
    """Several coefficients fitted together to one window, with the conditioning of the fit.

    ``stderrs`` are in each coefficient's unit and infinite for a coefficient the window does not
    resolve. ``condition_number`` is that of the sensitivity matrix in relative units at the
    solution; ``rank_deficient`` records that some step was taken in the least-squares sense
    because the window could not separate the coefficients.
    """

    names: tuple[str, ...]
    values: tuple[float, ...]
    stderrs: tuple[float, ...]
    n_steps: int
    iterations: int
    converged: bool
    condition_number: float
    rank_deficient: bool

    def value_of(self, name: str) -> float:
        return self.values[self.names.index(name)]


class JointCoefficientEstimator:
    """Gauss-Newton prediction-error estimate of several coefficients at once.

    The residuals are those of :class:`CoefficientEstimator`, over the union of the equations the
    coefficients enter. The sensitivity matrix has one column per coefficient, scaled by its nominal
    value, so the update ``(J^T J) d = -J^T r`` is in relative units and its condition number is
    comparable across coefficients of different units. Two coefficients whose sensitivities are
    nearly proportional over the window cannot be told apart: above ``cond_limit`` the step is taken
    in the least-squares sense and the estimate is flagged rank-deficient. A Levenberg-Marquardt
    term, starting at ``damping`` and raised only when a step fails to reduce the residual, keeps a
    poorly conditioned window from diverging.
    """

    _backtracks = 6

    def __init__(
        self,
        names: Sequence[str],
        known: ParameterSet | None = None,
        *,
        dt: float = 1800.0,
        bounds: Mapping[str, tuple[float, float]] | None = None,
        max_iter: int = 20,
        tol: float = 1e-8,
        damping: float = 1e-9,
        cond_limit: float = 1e8,
    ) -> None:
        self.names = tuple(names)
        if not self.names:
            raise ValueError("at least one coefficient is needed")
        if len(set(self.names)) != len(self.names):
            raise ValueError("each coefficient may be named once")
        self.known = known if known is not None else ParameterSet.from_defaults(MODEL_COEFFS)
        self.dt = dt
        self.max_iter = max_iter
        self.tol = tol
        self.damping = damping
        self.cond_limit = cond_limit
        model = VanHentenLettuce(self.known)
        self.nominal = np.array([self.known.get(n) for n in self.names], dtype=np.float64)
        if np.any(self.nominal == 0.0):
            raise ValueError("a coefficient whose nominal value is zero has no relative scale")
        rows_by_name = {n: entered_rows(model, self.known, n) for n in self.names}
        self.rows = tuple(sorted(set().union(*rows_by_name.values())))
        given = bounds or {}
        self.bounds = np.array(
            [
                given.get(n, (BOUNDS[0] * value, BOUNDS[1] * value))
                for n, value in zip(self.names, self.nominal, strict=True)
            ],
            dtype=np.float64,
        )

        x = casadi.SX.sym("x", STATE.size)
        u = casadi.SX.sym("u", model.controls.size)
        v = casadi.SX.sym("v", model.exogenous.size)
        theta = casadi.SX.sym("theta", len(self.names))
        c = casadi.SX(self.known.to_array())
        for j, name in enumerate(self.names):
            c[model.constants.idx(name)] = theta[j]
        pred = model.build_integrator(dt)(x, u, v, c)[list(self.rows)]
        jac = casadi.jacobian(pred, theta)
        self._predict = casadi.Function(
            "predict", [x, u, v, theta], [pred, casadi.reshape(jac, jac.numel(), 1)]
        )
        self._mapped: dict[int, casadi.Function] = {}

    def _batch(self, n: int) -> casadi.Function:
        if n not in self._mapped:
            self._mapped[n] = self._predict.map(n)
        return self._mapped[n]

    def _design(
        self,
        x: NDArray[np.float64],
        u: NDArray[np.float64],
        v: NDArray[np.float64],
        theta: NDArray[np.float64],
        weight: NDArray[np.float64],
        target: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The weighted residual ``(rows, n)`` and the relative sensitivity ``(coefficients, N)``."""
        n = u.shape[0]
        p = len(self.names)
        pred, jac = self._batch(n)(x[:-1].T, u.T, v.T, np.tile(theta[:, None], (1, n)))
        r = (np.asarray(pred) - target) * weight
        j = np.asarray(jac).reshape(p, len(self.rows), n) * weight * self.nominal[:, None, None]
        return r, j.reshape(p, -1)

    def _condition_number(self, sensitivity: NDArray[np.float64]) -> float:
        sv = np.linalg.svd(sensitivity.T, compute_uv=False)
        return float(sv[0] / sv[-1]) if sv[-1] > 0.0 else float("inf")

    def _normal_inverse(
        self, sensitivity: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """The pseudo-inverse of the normal matrix, and which coefficients it leaves unresolved.

        It is built from the singular value decomposition of the sensitivity matrix, keeping the
        directions whose singular value is at least the largest over ``cond_limit``, the same cut
        as the rank check; inverting the normal matrix directly would square the condition number.
        A coefficient with a component in a dropped direction has unbounded variance.
        """
        _, sv, vt = np.linalg.svd(sensitivity.T, full_matrices=False)
        keep = sv * self.cond_limit >= sv[0] if sv[0] > 0.0 else np.zeros(sv.shape, dtype=bool)
        basis = vt.T
        inverse = (basis[:, keep] / sv[keep] ** 2) @ basis[:, keep].T
        unresolved = np.any(np.abs(basis[:, ~keep]) > 1e-12, axis=1)
        return inverse, unresolved

    def _step(
        self, a: NDArray[np.float64], g: NDArray[np.float64], lam: float, deficient: bool
    ) -> NDArray[np.float64]:
        """The Gauss-Newton step in relative units: damped, or least-squares when deficient."""
        if deficient:
            return np.linalg.lstsq(a, g, rcond=1.0 / self.cond_limit)[0]
        diagonal = np.diag(a)
        damped = a + np.diag(lam * np.maximum(diagonal, float(np.max(diagonal)) * 1e-12))
        try:
            return np.linalg.solve(damped, g)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(a, g, rcond=1.0 / self.cond_limit)[0]

    def estimate(
        self,
        x: NDArray[np.float64],
        u: NDArray[np.float64],
        v: NDArray[np.float64],
        start: Sequence[float] | NDArray[np.float64] | None = None,
    ) -> JointEstimate:
        """Fit every coefficient in ``names`` to the transitions ``x[k] -> x[k+1]``.

        Shapes, weighting, bounds and stopping follow :meth:`CoefficientEstimator.estimate`; the
        iteration stops when no coefficient moves by more than ``tol`` of its value. Fitting more
        coefficients gives the bias from measurement noise more directions to act in.
        """
        x, u, v = (np.asarray(a, dtype=np.float64) for a in (x, u, v))
        n = _check_window(x, u, v)
        p = len(self.names)
        if n * len(self.rows) < p:
            raise ValueError("fewer residuals than coefficients")
        target = x[1:, list(self.rows)].T
        spread = np.std(np.diff(x[:, list(self.rows)], axis=0), axis=0)
        weight = 1.0 / np.maximum(spread, 1e-12)[:, None]
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        theta = np.array(start, dtype=np.float64) if start is not None else self.nominal.copy()
        theta = np.clip(theta, lo, hi)
        r, s = self._design(x, u, v, theta, weight, target)
        cost = float(np.sum(r * r))
        lam = self.damping
        converged = False
        rank_deficient = False
        iterations = 0
        while iterations < self.max_iter:
            iterations += 1
            a = s @ s.T
            g = -(s @ r.ravel())
            if not np.any(np.diag(a) > 0.0):
                break
            cond = self._condition_number(s)
            deficient = not np.isfinite(cond) or cond > self.cond_limit
            rank_deficient = rank_deficient or deficient
            moved = 0.0
            accepted = False
            for _ in range(self._backtracks):
                candidate = np.clip(
                    theta + self._step(a, g, lam, deficient) * self.nominal, lo, hi
                )
                r_new, s_new = self._design(x, u, v, candidate, weight, target)
                cost_new = float(np.sum(r_new * r_new))
                if np.isfinite(cost_new) and cost_new <= cost:
                    moved = float(
                        np.max(np.abs(candidate - theta) / np.maximum(np.abs(candidate), 1e-12))
                    )
                    theta, r, s, cost = candidate, r_new, s_new, cost_new
                    accepted = True
                    break
                lam = max(lam, 1e-6) * 10.0
            if not accepted:
                break
            lam = max(lam / 10.0, self.damping)
            if moved <= self.tol:
                converged = True
                break
        cond = self._condition_number(s)
        sigma2 = float(np.sum(r * r)) / max(r.size - p, 1)
        inverse, unresolved = self._normal_inverse(s)
        stderrs = np.sqrt(sigma2 * np.clip(np.diag(inverse), 0.0, None)) * self.nominal
        stderrs[unresolved] = np.inf
        return JointEstimate(
            names=self.names,
            values=tuple(float(t) for t in theta),
            stderrs=tuple(float(e) for e in stderrs),
            n_steps=n,
            iterations=iterations,
            converged=converged,
            condition_number=cond,
            rank_deficient=rank_deficient,
        )


class OnlineEstimator:
    """A causal estimate along one season, refitted over the last ``window`` transitions.

    The estimate starts at the nominal values and holds them until ``window`` transitions have been
    measured; from then on it is refitted after every transition, starting from the previous
    estimate. ``sensor_sd`` maps a state name to the standard deviation of Gaussian noise added to
    its measurement, in the state's unit; the noise enters only what the estimator reads, never the
    plant or a controller's observation. ``seed`` fixes the noise.

    Call :meth:`reset` with the initial state of a season, then :meth:`observe` once per transition.
    """

    def __init__(
        self,
        estimator: CoefficientEstimator | JointCoefficientEstimator,
        *,
        window: int,
        sensor_sd: Mapping[str, float] | None = None,
        seed: int = 0,
    ) -> None:
        self.estimator = estimator
        self.window = max(window, 2)
        unknown = set(sensor_sd or {}) - set(STATE.names)
        if unknown:
            raise ValueError(f"unknown states {sorted(unknown)}")
        self._sd = np.array([(sensor_sd or {}).get(n, 0.0) for n in STATE.names], dtype=np.float64)
        self._seed = seed
        if isinstance(estimator, CoefficientEstimator):
            self.names: tuple[str, ...] = (estimator.name,)
            self.nominal = np.array([estimator.known.get(estimator.name)], dtype=np.float64)
        else:
            self.names = estimator.names
            self.nominal = estimator.nominal.copy()
        self.reset(np.zeros(STATE.size))

    def reset(self, state: NDArray[np.float64]) -> None:
        """Start a season from ``state``, measured without noise, with the nominal estimate."""
        self._rng = np.random.default_rng(self._seed)
        self._xs = [np.asarray(state, dtype=np.float64)]
        self._us: list[NDArray[np.float64]] = []
        self._vs: list[NDArray[np.float64]] = []
        self.estimate = self.nominal.copy()

    def observe(
        self,
        state: NDArray[np.float64],
        control: NDArray[np.float64],
        weather: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Record one transition into ``state`` under ``control`` and ``weather`` and refit.

        Returns the estimate available after the transition, one value per coefficient.
        """
        self._vs.append(np.asarray(weather, dtype=np.float64))
        self._us.append(np.asarray(control, dtype=np.float64))
        measured = np.asarray(state, dtype=np.float64)
        if self._sd.any():
            measured = measured + self._rng.normal(0.0, self._sd)
        self._xs.append(measured)
        if len(self._us) >= self.window:
            w = self.window
            x = np.array(self._xs[-(w + 1) :])
            u = np.array(self._us[-w:])
            v = np.array(self._vs[-w:])
            if isinstance(self.estimator, CoefficientEstimator):
                fit = self.estimator.estimate(x, u, v, float(self.estimate[0]))
                self.estimate = np.array([fit.value], dtype=np.float64)
            else:
                joint = self.estimator.estimate(x, u, v, self.estimate)
                self.estimate = np.asarray(joint.values, dtype=np.float64)
        return self.estimate


def settled_errors(
    estimates: Sequence[Sequence[float]] | NDArray[np.float64], truth: Sequence[float]
) -> tuple[float, ...]:
    """The identification error once the window has filled and settled, per coefficient.

    ``estimates`` holds one row per step and one column per coefficient; the error is the mean of
    ``|estimate - truth| / truth`` over the second half of the season.
    """
    e = np.asarray(estimates, dtype=np.float64)
    half = e.shape[0] // 2
    return tuple(
        float(np.mean((np.abs(e[:, j] - t) / abs(t))[half:])) for j, t in enumerate(truth)
    )
