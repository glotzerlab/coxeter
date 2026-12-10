use std::collections::BTreeMap;

use hoomd_vector::{Cartesian, Cross, InnerProduct};

use super::InvalidParameter;

const TOLERANCE: f64 = 1e-6;
const S: f64 = (1.0 + 2.236_067_977_499_79) / 2.0;
const INV_S: f64 = 1.0 / S;
const S2: f64 = S * S;

/// Find vertices satisfying all half spaces `dot(normal, vertex) <= distance`.
pub fn intersect_half_spaces(
    planes: &[Cartesian<3>],
    distances: &[f64],
) -> Result<Vec<Cartesian<3>>, InvalidParameter> {
    if planes.len() != distances.len() {
        return Err(InvalidParameter("Expected one distance per plane."));
    }
    let mut vertices = BTreeMap::new();
    for (i, &p) in planes.iter().enumerate() {
        for (j, &q) in planes.iter().enumerate().skip(i + 1) {
            let pq = p.cross(&q);
            for (k, &r) in planes.iter().enumerate().skip(j + 1) {
                let det = pq.dot(&r);
                if det.abs() <= TOLERANCE {
                    continue;
                }
                let qr = q.cross(&r);
                let rp = r.cross(&p);
                let vertex = (qr * distances[i] + rp * distances[j] + pq * distances[k]) / det;
                if planes
                    .iter()
                    .zip(distances)
                    .all(|(&plane, &d)| plane.dot(&vertex) <= d + TOLERANCE)
                {
                    let key = vertex.coordinates.map(|x| {
                        let rounded = (x / TOLERANCE).round_ties_even();
                        // Preserve the ordering of floating-point coordinates, including large ones.
                        let bits = if rounded == 0.0 {
                            0
                        } else {
                            rounded.to_bits() as i64
                        };
                        bits ^ ((bits >> 63) & i64::MAX)
                    });
                    vertices.entry(key).or_insert(vertex);
                }
            }
        }
    }
    Ok(vertices.into_values().collect())
}

macro_rules! plane_family {
    ($(#[$attr:meta])* $name:ident, $b:expr, $a_max:expr, $c_min:expr, [$($normal:expr),+ $(,)?], $types:expr) => {
        $(#[$attr])*
        pub struct $name;

        impl $name {
            pub const PLANES: &'static [Cartesian<3>] = &[$(Cartesian { coordinates: $normal }),+];
            pub const PLANE_TYPES: &'static [usize] = $types;

            /// Generate vertices for the family's two independent offsets.
            pub fn get_shape(a: f64, c: f64) -> Result<Vec<Cartesian<3>>, InvalidParameter> {
                if !(1.0..=$a_max).contains(&a) {
                    return Err(InvalidParameter(
                        "The a parameter is outside the family range.",
                    ));
                }
                if !($c_min..=3.0).contains(&c) {
                    return Err(InvalidParameter(
                        "The c parameter is outside the family range.",
                    ));
                }
                Ok(Self::make_vertices(a, $b, c))
            }

            /// Generate vertices from three plane offsets.
            pub fn make_vertices(a: f64, b: f64, c: f64) -> Vec<Cartesian<3>> {
                let offsets = [a, b, c];
                let distances: Vec<_> = Self::PLANE_TYPES.iter().map(|&i| offsets[i]).collect();
                intersect_half_spaces(Self::PLANES, &distances).expect("one type per plane")
            }
        }
    };
}

include!("plane_data.rs");

/// The truncated tetrahedron family used in [Damasceno et al. (2012)](https://doi.org/10.1021/nn204012y).
pub struct TruncatedTetrahedronFamily;

impl TruncatedTetrahedronFamily {
    /// Generate vertices for a truncation in the inclusive range from zero to one.
    pub fn make_vertices(truncation: f64) -> Result<Vec<Cartesian<3>>, InvalidParameter> {
        if !(0.0..=1.0).contains(&truncation) {
            return Err(InvalidParameter("The truncation must be between 0 and 1."));
        }
        Ok(Family323Plus::make_vertices(
            1.0,
            1.0,
            3.0 - 2.0 * truncation,
        ))
    }
}
