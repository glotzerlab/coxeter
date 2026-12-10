use serde_json::{Map, Value};

/// A tabulated shape family, used to generate families of named polyhedra.
pub struct TabulatedGSDShapeFamily {
    data: Map<String, Value>,
}

impl TabulatedGSDShapeFamily {
    pub fn new(data: Map<String, Value>) -> Self {
        Self { data }
    }

    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        serde_json::from_str(json).map(Self::new)
    }

    pub fn data(&self) -> &Map<String, Value> {
        &self.data
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.data.keys().map(String::as_str)
    }

    /// Look up a GSD specification by name.
    pub fn get_shape(&self, name: &str) -> Option<&Value> {
        self.data.get(name)
    }
}

macro_rules! catalogs {
    ($($variant:ident => $file:literal),+ $(,)?) => {
        /// Built-in GSD shape catalogs.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Catalog {
            $($variant),+
        }

        impl Catalog {
            pub fn from_filename(filename: &str) -> Option<Self> {
                match filename {
                    $($file => Some(Self::$variant),)+
                    _ => None,
                }
            }

            pub fn json(self) -> &'static str {
                match self {
                    $(Self::$variant => include_str!(concat!(
                        "../../coxeter/families/data/", $file
                    )),)+
                }
            }

            pub fn load(self) -> serde_json::Result<TabulatedGSDShapeFamily> {
                TabulatedGSDShapeFamily::from_json(self.json())
            }
        }
    };
}

catalogs! {
    Platonic => "platonic.json",
    Archimedean => "archimedean.json",
    Catalan => "catalan.json",
    Johnson => "johnson.json",
    PrismAntiprism => "prism_antiprism.json",
    PyramidDipyramid => "pyramid_dipyramid.json",
    Science1220869 => "science1220869.json",
}

/// Shape families associated with a publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishedFamily {
    Tabulated(Catalog),
    Family323Plus,
    Family423,
    Family523,
    TruncatedTetrahedron,
}

/// Look up families in publication order.
pub fn doi_shape_repositories(doi: &str) -> Option<&'static [PublishedFamily]> {
    use PublishedFamily::*;
    match doi {
        "10.1126/science.1220869" => Some(&[Tabulated(Catalog::Science1220869)]),
        "10.1103/PhysRevX.4.011024" => Some(&[Family323Plus, Family423, Family523]),
        "10.1021/nn204012y" => Some(&[TruncatedTetrahedron]),
        _ => None,
    }
}
