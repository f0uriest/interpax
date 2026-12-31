Changelog
=========

- Fix ``PPoly.antiderivative`` and ``PPoly.integrate`` returning wrong values when
``axis != 0``, which also affected all the spline classes derived from ``PPoly``.
- Fix ``approx_df`` with ``method="cubic2"`` failing for the default ``axis=-1`` when
``bc_type`` is ``"natural"``, ``"clamped"`` or explicit derivative values.
- Fix ``fft_interp1d`` returning results in the wrong order along the trailing axes of
``f`` and along the shifts ``sx`` when either has more than one element.


v0.3.16
-------
- Adds ``RBFInterpolator``, a radial basis function interpolator for scattered data in
N dimensions with an API matching ``scipy.interpolate.RBFInterpolator``. Supports all
the scipy kernels, smoothing, and an added polynomial term. Passing ``neighbors``
builds the interpolant at each query point from only the nearest data points, using a
KD-tree from the new ``jaxkd`` dependency.
- Adds ``CubicSmoothingSpline``, a cubic smoothing spline for noisy data. The amount
of smoothing is set by a normalized parameter ``p`` in [0, 1], as in csaps, and all
the boundary conditions of ``CubicSpline`` are supported, including periodic.
- Lots of under the hood changes to reduce JIT compile overhead and speed up
constructing and evaluating splines.
- Adds ``even_spacing`` option to ``interpXd`` and ``InterpolatorXD``. If the knots are
evenly spaced, the interval containing each query point is computed directly instead
of by binary search. ``InterpolatorXD`` detects evenly spaced knots automatically by
default, once at construction. ``interpXd`` uses a binary search by default; pass True
to assume even spacing, or None to check on each call.
- The binary search used for unevenly spaced knots is unrolled, which is several times
faster on GPU.
- Bump maximum JAX version to 0.12.x
- Adds support for Python 3.15, drops support for Python 3.10

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.15...v0.3.16


v0.3.15
-------
- ``CubicSpline`` now supports ``bc_type="periodic"``.
- Adds ``PPoly.solve`` and ``PPoly.roots``. Since output shapes must be static, these
take a ``size`` argument for the number of roots to return and a ``fill_value`` for
padding when fewer roots exist.
- ``fft_interp2d`` now raises an error if only one of ``sx``, ``sy`` is given.
- Importing interpax no longer initializes the JAX backend.
- The ``axis`` keyword now works for ``interp1d``, ``interp2d``, ``interp3d`` and the
``Interpolator1D/2D/3D`` classes. For 2D and 3D it is a tuple giving the axes of ``f``
corresponding to each coordinate.
- Fix ``Interpolator1D/2D/3D`` with ``period`` giving different results from
``interp1d/2d/3d``. Derivatives for periodic data are now approximated using the
wrapped neighbors of every knot, so all copies of a knot share the same derivative.
- Bump minimum JAX version to 0.5.0

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.14...v0.3.15


v0.3.14
-------
- Fix reverse mode AD for monotonic splines of a constant function

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.13...v0.3.14


v0.3.13
-------
- Fix evaluation of monotonic slopes in 3D
- Fixes for type promotion with mixed dtypes
- Dependency updates

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.12...v0.3.13


v0.3.12
-------
- Dependency updates

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.11...v0.3.12


v0.3.11
-------
- Improved support for complex dtypes
- Dependency updates

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.10...v0.3.11


v0.3.10
-------
- Dependency updates

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.9...v0.3.10


v0.3.9
------
- Package is now typed (``py.typed``), with cleaned up type hints
- ``bc_type`` for cubic splines is traceable where possible
- Adds testing for Python 3.13

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.8...v0.3.9


v0.3.8
------
- Adds ``AbstractInterpolator`` base class
- ``cubic2`` splines use ``lineax`` for the tridiagonal solve
- Fixes for duplicate ``x`` points and complex ``y``
- Fix output shape of ``PPoly.integrate`` and of extrapolated values for scalar ``x``
- Bump minimum JAX version

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.7...v0.3.8


v0.3.7
------
- Interpolator ``method`` is now a static field of the pytree
- Fix installation from sdist

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.6...v0.3.7


v0.3.6
------
- Drop support for Python 3.9
- Fix installation on Windows

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.5...v0.3.6


v0.3.5
------
- Dependency updates

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.4...v0.3.5


v0.3.4
------
- Support NumPy v2

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.3...v0.3.4


v0.3.3
------
- Reverts the change to periodic interpolation from v0.3.2

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.2...v0.3.3


v0.3.2
------
- Fix periodic transformation to avoid ``dx == 0``
- Ensure ``check`` argument is passed through correctly

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.1...v0.3.2


v0.3.1
------
- Dependency updates

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.3.0...v0.3.1


v0.3.0
------
- Adds a number of classes that replicate most of the functionality of the
corresponding classes from scipy.interpolate :
  - ``scipy.interpolate.PPoly`` -> ``interpax.PPoly``
  - ``scipy.interpolate.Akima1DInterpolator`` -> ``interpax.Akima1DInterpolator``
  - ``scipy.interpolate.CubicHermiteSpline`` -> ``interpax.CubicHermiteSpline``
  - ``scipy.interpolate.CubicSpline`` -> ``interpax.CubicSpline``
  - ``scipy.interpolate.PchipInterpolator`` -> ``interpax.PchipInterpolator``
- Method ``"akima"`` now available for ``Interpolator.{1D, 2D, 3D}`` and corresponding
functions.
- Method ``"monotonic"`` now works in 2D and 3D, where it will preserve monotonicity
with respect to each coordinate individually.

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.2.4...v0.3.0


v0.2.4
------
- Fixes for scalar valued query points
- Fixes for interpolating vector valued functions

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.2.3...v0.2.4


v0.2.3
------
- Add type annotations

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.2.2...v0.2.3


v0.2.2
------
- Add ``approx_df`` to public API

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.2.1...v0.2.2


v0.2.1
------
- More efficient nearest neighbor search
- Correct slopes for linear interpolation in 2d, 3d
- Fix for cubic2 splines in 2d and 3d
Forward and reverse mode AD now fully working and tested

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.2.0...v0.2.1


v0.2.0
-------
- Adds convenience classes for spline interpolation that cache the derivative calculation.

**Full Changelog**: https://github.com/f0uriest/interpax/compare/v0.1.0...v0.2.0


v0.1.0
------
Initial release
