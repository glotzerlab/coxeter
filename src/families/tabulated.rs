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

/// Publications with shape families available in coxeter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoiShapeRepository {
    /// [Damasceno et al. (2012), Science](https://doi.org/10.1126/science.1220869).
    Damasceno2012Science,
    /// [Chen et al. (2014)](https://doi.org/10.1103/PhysRevX.4.011024).
    Chen2014,
    /// [Damasceno et al. (2012), ACS Nano](https://doi.org/10.1021/nn204012y).
    Damasceno2012AcsNano,
}

impl DoiShapeRepository {
    /// Find the repository associated with a DOI.
    pub fn from_doi(doi: &str) -> Option<Self> {
        match doi {
            "10.1126/science.1220869" => Some(Self::Damasceno2012Science),
            "10.1103/PhysRevX.4.011024" => Some(Self::Chen2014),
            "10.1021/nn204012y" => Some(Self::Damasceno2012AcsNano),
            _ => None,
        }
    }

    /// Return the publication's shape families in order.
    pub fn families(self) -> &'static [PublishedFamily] {
        use PublishedFamily::*;
        match self {
            Self::Damasceno2012Science => &[Tabulated(Catalog::Science1220869)],
            Self::Chen2014 => &[Family323Plus, Family423, Family523],
            Self::Damasceno2012AcsNano => &[TruncatedTetrahedron],
        }
    }
}
