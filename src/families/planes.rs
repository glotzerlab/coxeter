use std::collections::BTreeMap;

use super::{InvalidParameter, Vertex};

const TOLERANCE: f64 = 1e-6;
const S: f64 = 1.618_033_988_749_895;
const INV_S: f64 = 1.0 / S;
const S2: f64 = S * S;

fn dot(a: Vertex, b: Vertex) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross([x, y, z]: Vertex, [a, b, c]: Vertex) -> Vertex {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}

/// Find vertices satisfying all half spaces `dot(normal, vertex) <= distance`.
pub fn intersect_half_spaces(
    planes: &[Vertex],
    distances: &[f64],
) -> Result<Vec<Vertex>, InvalidParameter> {
    if planes.len() != distances.len() {
        return Err(InvalidParameter("Expected one distance per plane."));
    }
    let mut vertices = BTreeMap::new();
    for (i, &p) in planes.iter().enumerate() {
        for (j, &q) in planes.iter().enumerate().skip(i + 1) {
            let pq = cross(p, q);
            for (k, &r) in planes.iter().enumerate().skip(j + 1) {
                let det = dot(pq, r);
                if det.abs() <= TOLERANCE {
                    continue;
                }
                let qr = cross(q, r);
                let rp = cross(r, p);
                let vertex = std::array::from_fn(|axis| {
                    (distances[i] * qr[axis] + distances[j] * rp[axis] + distances[k] * pq[axis])
                        / det
                });
                if planes
                    .iter()
                    .zip(distances)
                    .all(|(&plane, &d)| dot(plane, vertex) <= d + TOLERANCE)
                {
                    let key = vertex.map(|x| {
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
    ($(#[$attr:meta])* $name:ident, $b:expr, $a_max:expr, $c_min:expr, $planes:expr, $types:expr) => {
        $(#[$attr])*
        pub struct $name;

        impl $name {
            pub const PLANES: &'static [Vertex] = $planes;
            pub const PLANE_TYPES: &'static [usize] = $types;

            /// Generate vertices for the family's two independent offsets.
            pub fn get_shape(a: f64, c: f64) -> Result<Vec<Vertex>, InvalidParameter> {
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
            pub fn make_vertices(a: f64, b: f64, c: f64) -> Vec<Vertex> {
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
    pub fn make_vertices(truncation: f64) -> Result<Vec<Vertex>, InvalidParameter> {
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
