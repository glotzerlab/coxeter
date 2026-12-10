use pyo3::{exceptions::PyValueError, prelude::*};

use crate::families::*;

impl From<InvalidParameter> for PyErr {
    fn from(error: InvalidParameter) -> Self {
        PyValueError::new_err(error.0)
    }
}

#[pymodule]
mod _families {
    use super::*;

    #[pyfunction]
    fn regular_vertices(family: &str, n: i64) -> PyResult<Vec<Vertex>> {
        let vertices = match family {
            "polygon" => RegularNGonFamily::make_vertices(n),
            "prism" => UniformPrismFamily::make_vertices(n),
            "antiprism" => UniformAntiprismFamily::make_vertices(n),
            "pyramid" => UniformPyramidFamily::make_vertices(n),
            "dipyramid" => UniformDipyramidFamily::make_vertices(n),
            "trapezohedron" => CanonicalTrapezohedronFamily::make_vertices(n),
            _ => return Err(PyValueError::new_err("Unknown regular family.")),
        }?;
        Ok(vertices)
    }

    #[pyfunction]
    fn disphenoid_vertices(a: f64, b: f64, c: f64) -> [Vertex; 4] {
        TetragonalDisphenoidFamily::make_vertices(a, b, c)
    }

    #[pyfunction]
    fn ngon_vertices(n: i64, z: f64, area: Option<f64>, angle: f64) -> PyResult<Vec<Vertex>> {
        Ok(ngon(n, z, area, angle)?)
    }

    #[pyfunction]
    fn plane_data(family: &str) -> PyResult<(&'static [Vertex], &'static [usize])> {
        match family {
            "323+" => Ok((Family323Plus::PLANES, Family323Plus::PLANE_TYPES)),
            "423" => Ok((Family423::PLANES, Family423::PLANE_TYPES)),
            "523" => Ok((Family523::PLANES, Family523::PLANE_TYPES)),
            _ => Err(PyValueError::new_err("Unknown plane family.")),
        }
    }

    #[pyfunction]
    fn plane_vertices(
        py: Python<'_>,
        planes: Vec<Vertex>,
        distances: Vec<f64>,
    ) -> PyResult<Vec<Vertex>> {
        Ok(py.detach(|| intersect_half_spaces(&planes, &distances))?)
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
