use hoomd_vector::Cartesian;
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::families::*;

impl From<InvalidParameter> for PyErr {
    fn from(error: InvalidParameter) -> Self {
        PyValueError::new_err(error.0)
    }
}

type PyCoordinates = (f64, f64, f64);

#[inline]
fn coordinates(vector: Cartesian<3>) -> PyCoordinates {
    (vector[0], vector[1], vector[2])
}

#[pymodule]
mod _families {
    use super::*;

    #[pyfunction]
    fn regular_vertices(family: &str, n: i64) -> PyResult<Vec<PyCoordinates>> {
        let vertices = match family {
            "polygon" => RegularNGonFamily::make_vertices(n),
            "prism" => UniformPrismFamily::make_vertices(n),
            "antiprism" => UniformAntiprismFamily::make_vertices(n),
            "pyramid" => UniformPyramidFamily::make_vertices(n),
            "dipyramid" => UniformDipyramidFamily::make_vertices(n),
            "trapezohedron" => CanonicalTrapezohedronFamily::make_vertices(n),
            _ => return Err(PyValueError::new_err("Unknown regular family.")),
        }?;
        Ok(vertices.into_iter().map(coordinates).collect())
    }

    #[pyfunction]
    fn disphenoid_vertices(a: f64, b: f64, c: f64) -> [PyCoordinates; 4] {
        TetragonalDisphenoidFamily::make_vertices(a, b, c).map(coordinates)
    }

    #[pyfunction]
    fn ngon_vertices(
        n: i64,
        z: f64,
        area: Option<f64>,
        angle: f64,
    ) -> PyResult<Vec<PyCoordinates>> {
        Ok(ngon(n, z, area, angle)?
            .into_iter()
            .map(coordinates)
            .collect())
    }

    #[pyfunction]
    fn plane_data(family: &str) -> PyResult<(Vec<PyCoordinates>, &'static [usize])> {
        let (planes, types) = match family {
            "323+" => (Family323Plus::PLANES, Family323Plus::PLANE_TYPES),
            "423" => (Family423::PLANES, Family423::PLANE_TYPES),
            "523" => (Family523::PLANES, Family523::PLANE_TYPES),
            _ => return Err(PyValueError::new_err("Unknown plane family.")),
        };
        Ok((planes.iter().copied().map(coordinates).collect(), types))
    }

    #[pyfunction]
    fn plane_vertices(
        py: Python<'_>,
        planes: Vec<PyCoordinates>,
        distances: Vec<f64>,
    ) -> PyResult<Vec<PyCoordinates>> {
        let vertices = py.detach(|| {
            let planes: Vec<_> = planes.into_iter().map(Cartesian::from).collect();
            intersect_half_spaces(&planes, &distances)
        })?;
        Ok(vertices.into_iter().map(coordinates).collect())
    }

    #[pyfunction]
    fn catalog_json(filename: &str) -> Option<&'static str> {
        Catalog::from_filename(filename).map(Catalog::json)
    }

    #[pyfunction]
    fn published_families(doi: &str) -> Option<Vec<&'static str>> {
        DoiShapeRepository::from_doi(doi).map(|repository| {
            repository
                .families()
                .iter()
                .map(|family| match family {
                    PublishedFamily::Tabulated(Catalog::Science1220869) => "science1220869.json",
                    PublishedFamily::Family323Plus => "Family323Plus",
                    PublishedFamily::Family423 => "Family423",
                    PublishedFamily::Family523 => "Family523",
                    PublishedFamily::TruncatedTetrahedron => "TruncatedTetrahedronFamily",
                    PublishedFamily::Tabulated(_) => {
                        unreachable!("DOI catalog has no Python mapping")
                    }
                })
                .collect()
        })
    }
}
