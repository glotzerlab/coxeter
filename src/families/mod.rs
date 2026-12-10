//! Analytical and tabulated shape families.
//!
//! Analytical generators return Cartesian vertices. Catalogs provide named GSD
//! specifications in their original order.
//!
//! ```
//! use coxeter::families::{Catalog, Family423, RegularNGonFamily};
//!
//! assert_eq!(RegularNGonFamily::make_vertices(6)?.len(), 6);
//! assert_eq!(Family423::get_shape(1.0, 3.0)?.len(), 8);
//! assert!(Catalog::Platonic.load()?.get_shape("Cube").is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod planes;
mod tabulated;

pub use planes::*;
pub use tabulated::*;

use std::f64::consts::{PI, SQRT_2};
use std::fmt;

/// A Cartesian vertex.
pub type Vertex = [f64; 3];

/// An invalid analytical family parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidParameter(pub &'static str);

impl fmt::Display for InvalidParameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for InvalidParameter {}

pub(crate) fn ngon(
    n: i64,
    z: f64,
    area: Option<f64>,
    angle: f64,
) -> Result<Vec<Vertex>, InvalidParameter> {
    if n < 3 {
        return Err(InvalidParameter(
            "Cannot generate an n-gon with fewer than 3 vertices.",
        ));
    }
    let step = 2.0 * PI / n as f64;
    let radius = area.map_or(1.0, |area| (area / (0.5 * n as f64 * step.sin())).sqrt());
    if area.is_some_and(|area| area < 0.0) {
        return Err(InvalidParameter("math domain error"));
    }
    Ok((0..n)
        .map(|i| {
            let (sin, cos) = (i as f64 * step + angle).sin_cos();
            [radius * cos, radius * sin, z]
        })
        .collect())
}

macro_rules! regular_family {
    ($(#[$attr:meta])* $name:ident, $n:ident, $angle:ident, $body:block) => {
        $(#[$attr])*
        pub struct $name;

        impl $name {
            /// Generate vertices for a regular base with `n` sides.
            pub fn make_vertices($n: i64) -> Result<Vec<Vertex>, InvalidParameter> {
                if $n < 3 {
                    return ngon($n, 0.0, None, 0.0);
                }
                let $angle = PI / $n as f64;
                $body
            }
        }
    };
}

regular_family!(
    /// The family of convex regular polygons.
    RegularNGonFamily,
    n,
    _angle,
    { ngon(n, 0.0, Some(1.0), 0.0) }
);

regular_family!(
    /// The infinite family of uniform right prisms with unit volume.
    UniformPrismFamily,
    n,
    angle,
    {
        let h = (4.0 / n as f64 * angle.tan()).cbrt();
        let area = Some(1.0 / h);
        let mut vertices = ngon(n, -h / 2.0, area, 0.0)?;
        vertices.extend(ngon(n, h / 2.0, area, 0.0)?);
        Ok(vertices)
    }
);

regular_family!(
    /// The infinite family of uniform right antiprisms with unit volume.
    UniformAntiprismFamily,
    n,
    angle,
    {
        let half = angle / 2.0;
        let height_factor = (4.0 - half.cos().recip().powi(2)).sqrt();
        let side =
            (24.0 / (n as f64 * (half.tan().recip() + angle.tan().recip()) * height_factor)).cbrt();
        let area = Some(n as f64 / 4.0 * angle.tan().recip() * side.powi(2));
        let h = height_factor * side / 2.0;
        let mut vertices = ngon(n, -h / 2.0, area, angle)?;
        vertices.extend(ngon(n, h / 2.0, area, 0.0)?);
        Ok(vertices)
    }
);

regular_family!(
    /// The family of uniform right pyramids with unit volume.
    UniformPyramidFamily,
    n,
    angle,
    {
        let h = (3.0 * (4.0 - angle.sin().powi(-2)) / (n as f64 * angle.tan().recip())).cbrt();
        let mut vertices = ngon(n, -h / 4.0, Some(3.0 / h), 0.0)?;
        vertices.push([0.0, 0.0, 3.0 * h / 4.0]);
        Ok(vertices)
    }
);

regular_family!(
    /// The family of uniform right dipyramids with unit volume.
    UniformDipyramidFamily,
    n,
    angle,
    {
        let h = (1.5 * (4.0 - angle.sin().powi(-2)) / (n as f64 * angle.tan().recip())).cbrt();
        let mut vertices = ngon(n, 0.0, Some(1.5 / h), 0.0)?;
        vertices.extend([[0.0, 0.0, h], [0.0, 0.0, -h]]);
        Ok(vertices)
    }
);

regular_family!(
    /// The infinite family of canonical n-trapezohedra (antiprism duals).
    CanonicalTrapezohedronFamily,
    n,
    angle,
    {
        let half = angle / 2.0;
        let radius = 0.5 / angle.sin();
        let area = Some(radius.powi(2) * n as f64 / 2.0 * (2.0 * angle).sin());
        let factor = (4.0 - half.cos().recip().powi(2)).sqrt();
        let c = factor / (4.0 + 8.0 * angle.cos());
        let z = 0.25 * half.cos() / half.tan() / (3.0 * half).sin() * factor;
        let mut vertices = ngon(n, c, area, angle)?;
        let bottom = ngon(n, -c, area, 0.0)?;
        let short = (0..3)
            .map(|i| (vertices[0][i] - bottom[0][i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let long = short / (2.0 - 2.0 * angle.cos());
        let h = (2.0 * angle.cos() + 1.0).sqrt() / (8.0 * half.sin());
        let volume = 2.0 * n as f64 / 3.0 * short * long * h;
        vertices.extend(bottom);
        vertices.extend([[0.0, 0.0, z], [0.0, 0.0, -z]]);
        rescale(&mut vertices, volume);
        Ok(vertices)
    }
);

/// The infinite family of tetragonal disphenoids (irregular tetrahedra).
pub struct TetragonalDisphenoidFamily;

impl TetragonalDisphenoidFamily {
    /// Generate a unit-volume disphenoid from the dimensions of its enclosing cuboid.
    pub fn make_vertices(a: f64, b: f64, c: f64) -> [Vertex; 4] {
        let z = c / SQRT_2;
        let mut vertices = [[a, 0.0, -z], [-a, 0.0, -z], [0.0, b, z], [0.0, -b, z]];
        rescale(&mut vertices, 2.0 * SQRT_2 / 3.0 * (a * b * c));
        vertices
    }
}

fn rescale(vertices: &mut [Vertex], volume: f64) {
    let scale = volume.recip().cbrt();
    for coordinate in vertices.iter_mut().flatten() {
        *coordinate *= scale;
    }
}
