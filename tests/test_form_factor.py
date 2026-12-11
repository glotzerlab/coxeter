# Copyright (c) 2015-2026 The Regents of the University of Michigan.
# This file is from the coxeter project, released under the BSD 3-Clause License.

import math

import numpy as np
import pytest
import rowan
from hypothesis import given, settings
from hypothesis.extra.numpy import arrays
from hypothesis.strategies import floats
from scipy.special import j1, spherical_jn

from conftest import Random3DRotationStrategy
from coxeter.families import (
    PlatonicFamily,
    RegularNGonFamily,
    UniformPrismFamily,
)
from coxeter.shapes import (
    Circle,
    ConvexPolygon,
    ConvexPolyhedron,
    ConvexSpheropolygon,
    ConvexSpheropolyhedron,
    Ellipse,
    Ellipsoid,
    Polygon,
    Polyhedron,
    Sphere,
)

# General wavevectors covering zero, axis-aligned, and off-axis directions.
STANDARD_QS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 2.0, 3.0],
        [-2.1, 3.7, -1.4],
        [0.5, -0.8, 0.25],
    ],
    dtype=float,
)


def _analytical_sphere_form_factor(q, radius, center=(0.0, 0.0, 0.0), density=1.0):
    """Analytical sphere form factor via spherical Bessel function j_1.

    F(q) = rho * 3 * V * j_1(q * R) / (q * R) * exp(-i q . c).
    """
    q = np.atleast_2d(q)
    center = np.asarray(center, dtype=float)
    volume = (4.0 / 3.0) * np.pi * radius**3
    q_norm = np.linalg.norm(q, axis=-1)
    result = np.empty(len(q), dtype=np.complex128)
    zero_q = np.isclose(q_norm, 0.0)
    result[zero_q] = volume
    qr = q_norm[~zero_q] * radius
    result[~zero_q] = 3.0 * volume * spherical_jn(1, qr) / qr
    return result * density * np.exp(-1j * np.dot(q, center))


def _analytical_disk_form_factor(q, radius):
    """Analytical 2D disk form factor in the xy-plane.

    F(q) = 2 * pi * R^2 * J_1(q_par * R) / (q_par * R).
    """
    q = np.atleast_2d(q)
    q_par = np.hypot(q[:, 0], q[:, 1])
    area = np.pi * radius**2
    result = np.empty(len(q), dtype=np.complex128)
    zero_q = np.isclose(q_par, 0.0)
    result[zero_q] = area
    qr = q_par[~zero_q] * radius
    result[~zero_q] = 2.0 * area * j1(qr) / qr
    return result


def _analytical_truncated_square_pyramid_form_factor(q, half_base, half_top, height):
    """Analytical form factor of a centered truncated square pyramid.

    Base is [-half_base, half_base]^2 at z = 0, top is [-half_top, half_top]^2
    at z = height (Lazzari, J. Appl. Cryst. 35, 406-421, 2002; GISAXS Form
    Factor: Pyramid). Valid for wavevectors with qx != 0 and qy != 0.
    """
    q = np.atleast_2d(q)
    slope = (half_base - half_top) / height
    result = np.zeros(len(q), dtype=np.complex128)
    for idx, (qx, qy, qz) in enumerate(q):
        total = 0j
        for s1 in (1.0, -1.0):
            for s2 in (1.0, -1.0):
                q_comb = s1 * qx + s2 * qy
                k = qz + slope * q_comb
                # int_0^H exp(-i k z) dz = H * exp(-i k H / 2) * sinc(k H / (2 pi))
                z_integral = (
                    height
                    * np.exp(-0.5j * k * height)
                    * np.sinc(k * height / (2 * np.pi))
                )
                total += (-s1 * s2) * np.exp(1j * q_comb * half_base) * z_integral
        result[idx] = total / (qx * qy)
    return result


def _analytical_simplex_form_factor(q, vertices, measure, dim):
    """Analytical Fourier transform of a d-simplex (triangle or tetrahedron).

    For vertices v_0, ..., v_d and wavevectors where all q . v_k are distinct,
    the amplitude is
    i^d * d! * measure * sum_k exp(-i q . v_k) / prod_{j != k} (q . (v_k - v_j)).
    """
    q = np.atleast_2d(q)
    prefactor = (1j**dim) * math.factorial(dim)
    result = np.empty(len(q), dtype=np.complex128)
    for idx, q_vec in enumerate(q):
        phases = vertices @ q_vec
        total = 0j
        for k in range(dim + 1):
            denom = np.prod([phases[k] - phases[j] for j in range(dim + 1) if j != k])
            total += np.exp(-1j * phases[k]) / denom
        result[idx] = prefactor * measure * total
    return result


def _make_box(lx, ly, lz, center=(0.0, 0.0, 0.0)):
    """Create an axis-aligned rectangular box ConvexPolyhedron."""
    verts = np.array(
        [
            [x, y, z]
            for x in (-lx / 2, lx / 2)
            for y in (-ly / 2, ly / 2)
            for z in (-lz / 2, lz / 2)
        ],
        dtype=float,
    )
    box = ConvexPolyhedron(verts)
    box.center = center
    return box


def _make_nonconvex_l_polyhedron():
    """Create a non-convex L-shaped polyhedron ([0,2]^2x[0,1] minus [1,2]^2x[0,1])."""
    verts = np.array(
        [
            [0, 0, 0],
            [2, 0, 0],
            [2, 1, 0],
            [1, 1, 0],
            [1, 2, 0],
            [0, 2, 0],
            [0, 1, 0],
            [0, 0, 1],
            [2, 0, 1],
            [2, 1, 1],
            [1, 1, 1],
            [1, 2, 1],
            [0, 2, 1],
            [0, 1, 1],
        ],
        dtype=float,
    )
    faces = [
        [0, 6, 2, 1],
        [6, 5, 4, 3],
        [7, 8, 9, 13],
        [13, 10, 11, 12],
        [0, 1, 8, 7],
        [1, 2, 9, 8],
        [2, 3, 10, 9],
        [3, 4, 11, 10],
        [4, 5, 12, 11],
        [5, 6, 13, 12],
        [6, 0, 7, 13],
    ]
    return Polyhedron(verts, faces)


def _sample_shapes():
    """Return representative shapes implementing compute_form_factor_amplitude."""
    rect = Polygon(
        [[-1.0, -0.5, 0.0], [1.0, -0.5, 0.0], [1.0, 0.5, 0.0], [-1.0, 0.5, 0.0]]
    )
    convex_tri = ConvexPolygon([[0.0, 0.0, 0.0], [1.5, 0.2, 0.0], [0.4, 1.2, 0.0]])
    sphere = Sphere(1.2, center=[0.3, -0.4, 0.5])
    tet = PlatonicFamily.get_shape("Tetrahedron")
    box = _make_box(1.5, 2.0, 0.8, center=[-0.2, 0.4, 0.1])
    l_poly = _make_nonconvex_l_polyhedron()
    return [
        pytest.param(sphere, id="sphere"),
        pytest.param(rect, id="polygon_rect"),
        pytest.param(convex_tri, id="convex_polygon_tri"),
        pytest.param(tet, id="convex_polyhedron_tet"),
        pytest.param(box, id="convex_polyhedron_box"),
        pytest.param(l_poly, id="nonconvex_polyhedron_l"),
    ]


# ---------------------------------------------------------------------------
# Analytical GISAXS / literature form factor benchmarks
# ---------------------------------------------------------------------------


@given(
    radius=floats(0.1, 10.0),
    center=arrays(np.float64, (3,), elements=floats(-5.0, 5.0, width=64)),
    density=floats(0.1, 5.0),
)
def test_sphere_analytical_bessel(radius, center, density):
    """Compare Sphere form factor against the spherical Bessel j_1 formula."""
    sphere = Sphere(radius, center=center)
    actual = sphere.compute_form_factor_amplitude(STANDARD_QS, density=density)
    expected = _analytical_sphere_form_factor(
        STANDARD_QS, radius, center=center, density=density
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_sphere_first_zero_and_isotropy():
    """Verify the first form factor root (tan(qR) = qR) and rotational isotropy."""
    radius = 2.0
    sphere = Sphere(radius)
    # First positive root of j_1(x) = 0, i.e., tan(x) = x.
    first_root = 4.493409457909064
    q_mag = first_root / radius
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [-2.0, 3.0, -6.0],
        ]
    )
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    # At the first root, the form factor amplitude vanishes in every direction.
    np.testing.assert_allclose(
        sphere.compute_form_factor_amplitude(q_mag * directions),
        0.0,
        atol=1e-12,
    )
    # At fixed |q|, a centered sphere has identical real amplitude in all directions.
    vals = sphere.compute_form_factor_amplitude(1.7 * directions)
    np.testing.assert_allclose(vals.imag, 0.0, atol=1e-14)
    np.testing.assert_allclose(vals.real, vals[0].real, rtol=1e-13, atol=1e-13)


@given(
    lx=floats(0.2, 10.0),
    ly=floats(0.2, 10.0),
    density=floats(0.1, 5.0),
)
def test_rectangle_analytical_sinc(lx, ly, density):
    """Compare rectangular Polygon form factor against Lx * Ly * sinc * sinc."""
    verts = np.array(
        [
            [-lx / 2, -ly / 2, 0.0],
            [lx / 2, -ly / 2, 0.0],
            [lx / 2, ly / 2, 0.0],
            [-lx / 2, ly / 2, 0.0],
        ]
    )
    rect = Polygon(verts)
    expected = (
        density
        * lx
        * ly
        * np.sinc(STANDARD_QS[:, 0] * lx / (2 * np.pi))
        * np.sinc(STANDARD_QS[:, 1] * ly / (2 * np.pi))
    )
    np.testing.assert_allclose(
        rect.compute_form_factor_amplitude(STANDARD_QS, density=density),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_triangle_analytical_simplex():
    """Compare general 2D triangle form factor against the 2-simplex formula."""
    verts = np.array([[0.2, -0.3, 0.0], [1.7, 0.4, 0.0], [-0.5, 1.3, 0.0]])
    tri = Polygon(verts)
    qs = np.array(
        [
            [1.1, 2.3, 0.0],
            [-2.1, 3.7, 1.5],
            [0.5, -0.8, -2.0],
            [3.2, 0.9, 0.7],
        ]
    )
    expected = _analytical_simplex_form_factor(qs, verts, tri.area, dim=2)
    np.testing.assert_allclose(
        tri.compute_form_factor_amplitude(qs),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_regular_ngon_converges_to_disk():
    """Verify a high-N regular polygon converges to the analytical disk form factor."""
    ngon = RegularNGonFamily.get_shape(1000)
    radius = ngon.circumcircle_radius
    expected = _analytical_disk_form_factor(STANDARD_QS, radius)
    np.testing.assert_allclose(
        ngon.compute_form_factor_amplitude(STANDARD_QS),
        expected,
        rtol=1e-4,
        atol=1e-4,
    )


def test_nonconvex_polygon_l_shape():
    """Verify non-convex 2D Polygon equals difference of big and cutout squares."""
    l_poly = Polygon([[0, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0], [1, 2, 0], [0, 2, 0]])
    big_sq = Polygon([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]])
    cut_sq = Polygon([[1, 1, 0], [2, 1, 0], [2, 2, 0], [1, 2, 0]])
    expected = big_sq.compute_form_factor_amplitude(
        STANDARD_QS
    ) - cut_sq.compute_form_factor_amplitude(STANDARD_QS)
    np.testing.assert_allclose(
        l_poly.compute_form_factor_amplitude(STANDARD_QS),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@settings(deadline=None)
@given(
    lx=floats(0.2, 10.0),
    ly=floats(0.2, 10.0),
    lz=floats(0.2, 10.0),
    density=floats(0.1, 5.0),
)
def test_box_analytical_sinc(lx, ly, lz, density):
    """Compare rectangular box Polyhedron against the GISAXS box formula."""
    box = _make_box(lx, ly, lz)
    expected = (
        density
        * lx
        * ly
        * lz
        * np.sinc(STANDARD_QS[:, 0] * lx / (2 * np.pi))
        * np.sinc(STANDARD_QS[:, 1] * ly / (2 * np.pi))
        * np.sinc(STANDARD_QS[:, 2] * lz / (2 * np.pi))
    )
    np.testing.assert_allclose(
        box.compute_form_factor_amplitude(STANDARD_QS, density=density),
        expected,
        rtol=1e-11,
        atol=1e-11,
    )


def test_parallelepiped_affine_transform():
    """Verify affine scaling/shearing identity F_{A S}(q) = |det A| F_S(A^T q)."""
    # 3D parallelepiped as an affine image of the unit cube.
    cube = _make_box(1.0, 1.0, 1.0)
    a_mat = np.array([[1.5, 0.4, -0.2], [0.0, 1.2, 0.3], [0.1, -0.3, 0.9]])
    parallelepiped = ConvexPolyhedron(cube.vertices @ a_mat.T)
    expected = abs(np.linalg.det(a_mat)) * cube.compute_form_factor_amplitude(
        STANDARD_QS @ a_mat
    )
    np.testing.assert_allclose(
        parallelepiped.compute_form_factor_amplitude(STANDARD_QS),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )

    # 2D parallelogram as an affine image of the unit square in the xy-plane.
    square = Polygon([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]])
    a_2d = np.array([[1.4, 0.5, 0.0], [-0.2, 0.9, 0.0], [0.0, 0.0, 1.0]])
    parallelogram = Polygon(square.vertices @ a_2d.T)
    expected_2d = abs(
        np.linalg.det(a_2d[:2, :2])
    ) * square.compute_form_factor_amplitude(STANDARD_QS @ a_2d)
    np.testing.assert_allclose(
        parallelogram.compute_form_factor_amplitude(STANDARD_QS),
        expected_2d,
        rtol=1e-12,
        atol=1e-12,
    )


def test_tetrahedron_analytical_simplex():
    """Compare regular and irregular tetrahedra against the 3-simplex formula."""
    qs = np.array(
        [
            [1.1, 2.3, 3.7],
            [-2.1, 3.7, -1.4],
            [0.5, -0.8, 0.25],
            [2.4, -1.1, 0.9],
        ]
    )
    tet = PlatonicFamily.get_shape("Tetrahedron")
    expected = _analytical_simplex_form_factor(qs, tet.vertices, tet.volume, dim=3)
    np.testing.assert_allclose(
        tet.compute_form_factor_amplitude(qs),
        expected,
        rtol=1e-11,
        atol=1e-11,
    )

    irregular_verts = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.2, -0.1], [0.3, 1.8, 0.4], [-0.2, 0.5, 1.3]]
    )
    irregular_tet = ConvexPolyhedron(irregular_verts)
    expected_irr = _analytical_simplex_form_factor(
        qs, irregular_tet.vertices, irregular_tet.volume, dim=3
    )
    np.testing.assert_allclose(
        irregular_tet.compute_form_factor_amplitude(qs),
        expected_irr,
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.parametrize(
    ("half_base", "half_top", "height"),
    [
        pytest.param(2.0, 0.0, 1.5, id="full_square_pyramid"),
        pytest.param(2.0, 0.8, 1.5, id="truncated_square_pyramid"),
        pytest.param(1.3, 0.5, 2.7, id="tall_truncated_pyramid"),
    ],
)
def test_square_pyramid_and_frustum_analytical(half_base, half_top, height):
    """Compare square pyramid and truncated pyramid against the GISAXS formula."""
    base = [
        [-half_base, -half_base, 0.0],
        [half_base, -half_base, 0.0],
        [half_base, half_base, 0.0],
        [-half_base, half_base, 0.0],
    ]
    if half_top == 0.0:
        top = [[0.0, 0.0, height]]
    else:
        top = [
            [-half_top, -half_top, height],
            [half_top, -half_top, height],
            [half_top, half_top, height],
            [-half_top, half_top, height],
        ]
    pyramid = ConvexPolyhedron(np.array(base + top))
    qs = np.array(
        [
            [1.0, 2.0, 3.0],
            [-2.1, 3.7, -1.4],
            [0.5, -0.8, 0.25],
            [1.3, -2.7, 0.8],
        ]
    )
    expected = _analytical_truncated_square_pyramid_form_factor(
        qs, half_base, half_top, height
    )
    np.testing.assert_allclose(
        pyramid.compute_form_factor_amplitude(qs),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_octahedron_analytical():
    """Compare octahedron against the sum of two opposing analytical square pyramids."""
    half_base = 1.6
    height = 2.1
    verts = np.array(
        [
            [-half_base, -half_base, 0.0],
            [half_base, -half_base, 0.0],
            [half_base, half_base, 0.0],
            [-half_base, half_base, 0.0],
            [0.0, 0.0, height],
            [0.0, 0.0, -height],
        ]
    )
    octahedron = ConvexPolyhedron(verts)
    qs = np.array(
        [
            [1.0, 2.0, 3.0],
            [-2.1, 3.7, -1.4],
            [0.5, -0.8, 0.25],
            [1.3, -2.7, 0.8],
        ]
    )
    qs_neg_z = qs.copy()
    qs_neg_z[:, 2] *= -1.0
    expected = _analytical_truncated_square_pyramid_form_factor(
        qs, half_base, 0.0, height
    ) + _analytical_truncated_square_pyramid_form_factor(
        qs_neg_z, half_base, 0.0, height
    )
    actual = octahedron.compute_form_factor_amplitude(qs)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    # Centered octahedron is centrosymmetric, so F(q) is purely real.
    np.testing.assert_allclose(actual.imag, 0.0, atol=1e-13)


@pytest.mark.parametrize("n_sides", [3, 4, 5, 6, 8])
def test_prism_separability(n_sides):
    """Verify F_prism(qx, qy, qz) = F_base(qx, qy, 0) * H * sinc(qz * H / (2 pi))."""
    prism = UniformPrismFamily.get_shape(n_sides)
    prism.center = [0.0, 0.0, 0.0]
    z_min = prism.vertices[:, 2].min()
    z_max = prism.vertices[:, 2].max()
    height = z_max - z_min
    base_verts = prism.vertices[np.isclose(prism.vertices[:, 2], z_min)]
    base_poly = ConvexPolygon(base_verts)

    expected = (
        base_poly.compute_form_factor_amplitude(STANDARD_QS)
        * height
        * np.sinc(STANDARD_QS[:, 2] * height / (2 * np.pi))
    )
    np.testing.assert_allclose(
        prism.compute_form_factor_amplitude(STANDARD_QS),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_high_n_prism_converges_to_cylinder():
    """Verify a high-N prism converges to the analytical GISAXS cylinder form factor."""
    n_sides = 400
    radius = 1.5
    height = 2.4
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    base = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    verts = np.vstack(
        [
            np.column_stack([base, np.full(n_sides, -height / 2)]),
            np.column_stack([base, np.full(n_sides, height / 2)]),
        ]
    )
    prism = ConvexPolyhedron(verts)
    expected = (
        _analytical_disk_form_factor(STANDARD_QS, radius)
        * height
        * np.sinc(STANDARD_QS[:, 2] * height / (2 * np.pi))
    )
    np.testing.assert_allclose(
        prism.compute_form_factor_amplitude(STANDARD_QS),
        expected,
        rtol=1e-3,
        atol=1e-3,
    )


def test_spherical_polyhedron_converges_to_sphere():
    """Verify a finely tessellated spherical polyhedron converges to Sphere."""
    n_verts = 800
    indices = np.arange(n_verts) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n_verts)
    theta = np.pi * (1.0 + np.sqrt(5.0)) * indices
    pts = np.column_stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    )
    sphere_ref = Sphere(1.0)
    sph_poly = ConvexPolyhedron(pts)
    sph_poly.volume = sphere_ref.volume
    np.testing.assert_allclose(
        sph_poly.compute_form_factor_amplitude(STANDARD_QS),
        sphere_ref.compute_form_factor_amplitude(STANDARD_QS),
        rtol=1e-3,
        atol=1e-3,
    )


def test_nonconvex_polyhedron_l_shape():
    """Verify non-convex 3D Polyhedron equals difference of big and cutout boxes."""
    l_poly = _make_nonconvex_l_polyhedron()
    big_box = _make_box(2.0, 2.0, 1.0, center=(1.0, 1.0, 0.5))
    cut_box = _make_box(1.0, 1.0, 1.0, center=(1.5, 1.5, 0.5))
    expected = big_box.compute_form_factor_amplitude(
        STANDARD_QS
    ) - cut_box.compute_form_factor_amplitude(STANDARD_QS)
    np.testing.assert_allclose(
        l_poly.compute_form_factor_amplitude(STANDARD_QS),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# General mathematical properties and input edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", _sample_shapes())
def test_zero_q_and_upper_bound(shape):
    """Verify F(0) equals measure (volume/area) and |F(q)| <= F(0)."""
    measure = shape.area if isinstance(shape, Polygon) else shape.volume
    ff = shape.compute_form_factor_amplitude(STANDARD_QS)
    np.testing.assert_allclose(ff[0], measure, rtol=1e-12, atol=1e-12)
    assert np.all(np.abs(ff) <= measure * (1.0 + 1e-12))


@pytest.mark.parametrize("shape", _sample_shapes())
def test_density_linearity(shape):
    """Verify F(q; density) = density * F(q; 1) across all shapes."""
    base = shape.compute_form_factor_amplitude(STANDARD_QS, density=1.0)
    for density in (-2.5, 0.0, 3.7):
        scaled = shape.compute_form_factor_amplitude(STANDARD_QS, density=density)
        np.testing.assert_allclose(scaled, density * base, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", _sample_shapes())
def test_friedel_hermitian_symmetry(shape):
    """Verify F(-q) = conj(F(q)) for real-valued scattering density."""
    ff_pos = shape.compute_form_factor_amplitude(STANDARD_QS)
    ff_neg = shape.compute_form_factor_amplitude(-STANDARD_QS)
    np.testing.assert_allclose(ff_neg, np.conj(ff_pos), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "shape_name",
    ["Cube", "Octahedron", "Dodecahedron", "Icosahedron"],
)
def test_centrosymmetric_platonic_solids_are_real(shape_name):
    """Origin-centered centrosymmetric polyhedra must have real F(q)."""
    poly = PlatonicFamily.get_shape(shape_name)
    poly.center = [0.0, 0.0, 0.0]
    ff = poly.compute_form_factor_amplitude(STANDARD_QS)
    np.testing.assert_allclose(ff.imag, 0.0, atol=1e-12)


def test_translation_theorem():
    """Verify shifting a shape multiplies F(q) by exp(-i q . shift)."""
    shift_3d = np.array([1.3, -2.1, 0.7])

    # Sphere
    sphere = Sphere(1.4, center=[0.0, 0.0, 0.0])
    ff_s0 = sphere.compute_form_factor_amplitude(STANDARD_QS)
    sphere.center = shift_3d
    ff_s1 = sphere.compute_form_factor_amplitude(STANDARD_QS)
    np.testing.assert_allclose(
        ff_s1, ff_s0 * np.exp(-1j * (STANDARD_QS @ shift_3d)), rtol=1e-12, atol=1e-12
    )

    # Polyhedron
    tet = PlatonicFamily.get_shape("Tetrahedron")
    tet.center = [0.0, 0.0, 0.0]
    ff_t0 = tet.compute_form_factor_amplitude(STANDARD_QS)
    tet.center = shift_3d
    ff_t1 = tet.compute_form_factor_amplitude(STANDARD_QS)
    np.testing.assert_allclose(
        ff_t1, ff_t0 * np.exp(-1j * (STANDARD_QS @ shift_3d)), rtol=1e-12, atol=1e-12
    )

    # Polygon: in-plane shift applies phase; out-of-plane shift leaves F(q) invariant.
    poly = Polygon([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.0, 1.2, 0.0]])
    ff_p0 = poly.compute_form_factor_amplitude(STANDARD_QS)
    in_plane_shift = np.array([0.8, -1.4, 0.0])
    shifted_poly = Polygon(poly.vertices + in_plane_shift)
    ff_p1 = shifted_poly.compute_form_factor_amplitude(STANDARD_QS)
    np.testing.assert_allclose(
        ff_p1,
        ff_p0 * np.exp(-1j * (STANDARD_QS @ in_plane_shift)),
        rtol=1e-12,
        atol=1e-12,
    )
    out_of_plane_poly = Polygon(poly.vertices + np.array([0.0, 0.0, 3.2]))
    np.testing.assert_allclose(
        out_of_plane_poly.compute_form_factor_amplitude(STANDARD_QS),
        ff_p0,
        rtol=1e-12,
        atol=1e-12,
    )


def test_rotation_equivariance():
    """Verify F_{R(shape)}(q) = F_{shape}(R^{-1} q) under arbitrary 3D rotations."""
    rect = Polygon(
        [[-1.2, -0.7, 0.0], [1.2, -0.7, 0.0], [1.2, 0.7, 0.0], [-1.2, 0.7, 0.0]]
    )
    tet = PlatonicFamily.get_shape("Tetrahedron")

    @settings(deadline=None)
    @given(quat=Random3DRotationStrategy)
    def check_rotation(quat):
        qs_inv = rowan.rotate(rowan.conjugate(quat), STANDARD_QS)

        # 2D Polygon rotated into arbitrary 3D plane
        rot_rect = Polygon(rowan.rotate(quat, rect.vertices))
        np.testing.assert_allclose(
            rot_rect.compute_form_factor_amplitude(STANDARD_QS),
            rect.compute_form_factor_amplitude(qs_inv),
            rtol=1e-11,
            atol=1e-11,
        )

        # 3D Polyhedron
        rot_tet = ConvexPolyhedron(rowan.rotate(quat, tet.vertices))
        np.testing.assert_allclose(
            rot_tet.compute_form_factor_amplitude(STANDARD_QS),
            tet.compute_form_factor_amplitude(qs_inv),
            rtol=1e-11,
            atol=1e-11,
        )

    check_rotation()


def test_uniform_scaling_theorem():
    """Verify F_{lambda * S}(q) = lambda^d * F_S(lambda * q)."""
    sphere = Sphere(1.0)
    tri = Polygon([[0.0, 0.0, 0.0], [1.2, 0.3, 0.0], [0.2, 1.1, 0.0]])
    tet = PlatonicFamily.get_shape("Tetrahedron")

    @settings(deadline=None)
    @given(scale=floats(0.2, 5.0))
    def check_scaling(scale):
        # Sphere (d = 3)
        scaled_sphere = Sphere(scale)
        np.testing.assert_allclose(
            scaled_sphere.compute_form_factor_amplitude(STANDARD_QS),
            (scale**3) * sphere.compute_form_factor_amplitude(scale * STANDARD_QS),
            rtol=1e-12,
            atol=1e-12,
        )

        # Polygon (d = 2)
        scaled_tri = Polygon(scale * tri.vertices)
        np.testing.assert_allclose(
            scaled_tri.compute_form_factor_amplitude(STANDARD_QS),
            (scale**2) * tri.compute_form_factor_amplitude(scale * STANDARD_QS),
            rtol=1e-12,
            atol=1e-12,
        )

        # Polyhedron (d = 3)
        scaled_tet = ConvexPolyhedron(scale * tet.vertices)
        np.testing.assert_allclose(
            scaled_tet.compute_form_factor_amplitude(STANDARD_QS),
            (scale**3) * tet.compute_form_factor_amplitude(scale * STANDARD_QS),
            rtol=1e-11,
            atol=1e-11,
        )

    check_scaling()


@pytest.mark.parametrize("shape", _sample_shapes())
def test_input_shapes_and_single_q(shape):
    """Verify 1D single q, single-row 2D q, all-zero q, lists, and empty arrays."""
    q_single = np.array([1.2, -0.7, 0.4])
    ref = shape.compute_form_factor_amplitude(np.vstack([q_single, [0.0, 0.0, 0.0]]))

    # 1D array input
    res_1d = shape.compute_form_factor_amplitude(q_single)
    assert res_1d.shape == (1,)
    np.testing.assert_allclose(res_1d[0], ref[0], rtol=1e-12, atol=1e-12)

    # Single-row 2D array and Python list input
    res_2d = shape.compute_form_factor_amplitude(q_single[np.newaxis, :])
    assert res_2d.shape == (1,)
    np.testing.assert_allclose(res_2d[0], ref[0], rtol=1e-12, atol=1e-12)

    res_list = shape.compute_form_factor_amplitude([[1.2, -0.7, 0.4], [0.0, 0.0, 0.0]])
    assert res_list.shape == (2,)
    np.testing.assert_allclose(res_list, ref, rtol=1e-12, atol=1e-12)

    # Axis-aligned subset where only one q has nonzero in-plane projection on a face
    axis_qs = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    res_axis = shape.compute_form_factor_amplitude(axis_qs)
    assert res_axis.shape == (3,)
    for idx, q_vec in enumerate(axis_qs):
        np.testing.assert_allclose(
            res_axis[idx],
            shape.compute_form_factor_amplitude(q_vec)[0],
            rtol=1e-12,
            atol=1e-12,
        )

    # All-zero wavevectors
    measure = shape.area if isinstance(shape, Polygon) else shape.volume
    res_zero = shape.compute_form_factor_amplitude(np.zeros((2, 3)))
    assert res_zero.shape == (2,)
    np.testing.assert_allclose(res_zero, measure, rtol=1e-12, atol=1e-12)

    # Empty array
    res_empty = shape.compute_form_factor_amplitude(np.empty((0, 3)))
    assert res_empty.shape == (0,)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(Circle(1.0), id="circle"),
        pytest.param(Ellipse(1.0, 2.0), id="ellipse"),
        pytest.param(Ellipsoid(1.0, 2.0, 3.0), id="ellipsoid"),
        pytest.param(
            ConvexSpheropolygon([[0, 0], [1, 0], [1, 1], [0, 1]], 0.2),
            id="convex_spheropolygon",
        ),
        pytest.param(
            ConvexSpheropolyhedron(PlatonicFamily.get_shape("Cube").vertices, 0.2),
            id="convex_spheropolyhedron",
        ),
    ],
)
def test_unimplemented_shapes_raise_not_implemented(shape):
    """Verify shapes without form factor support raise NotImplementedError."""
    with pytest.raises(NotImplementedError):
        shape.compute_form_factor_amplitude(STANDARD_QS)
