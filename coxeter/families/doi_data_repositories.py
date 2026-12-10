# Copyright (c) 2015-2026 The Regents of the University of Michigan.
# This file is from the coxeter project, released under the BSD 3-Clause License.

"""Generate shapes from published works.

The goal of this module is to produce shapes that were used in scientific
papers. Some of these papers use some tabulated set of shapes, while others
use some analytically defined class of shapes. The
:class:`~coxeter.families.ShapeFamily` is sufficiently flexible to handle
both. The primary API offered by this module is the DOI_SHAPE_REPOSITORIES dictionary,
which maps DOIs to a list of associated shape families.
"""

import os
from collections import defaultdict

from .. import _families
from .plane_shape_families import (
    Family323Plus,
    Family423,
    Family523,
    TruncatedTetrahedronFamily,
)
from .tabulated_shape_family import TabulatedGSDShapeFamily

_DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data")
_FAMILY_TYPES = {
    family.__name__: family
    for family in (Family323Plus, Family423, Family523, TruncatedTetrahedronFamily)
}


def _doi_shape_collection_factory(doi):
    """Produce the default shape family for a given key.

    This function is the factory used in a custom defaultdict for generating
    :class:`~coxeter.families.ShapeFamily` instances based on a given
    key when that key has not yet been seen. The purpose of using this factory
    is to delay the loading of files until they are requested. Without it, all
    files would be loaded when coxeter is imported, which introduces noticeable
    and unnecessary lag.
    """
    families = _families.published_families(doi) if isinstance(doi, str) else None
    if families is None:
        raise KeyError(
            "Provided DOI is not associated with any known data or shape families."
        )
    return [
        TabulatedGSDShapeFamily._from_catalog(name)
        if name.endswith(".json")
        else _FAMILY_TYPES[name]()
        for name in families
    ]


class _KeyedDefaultDict(defaultdict):
    """A defaultdict that passes the key to the default_factory.

    This class is used so that data files are read the first time data is
    requested for shapes corresponding to a given key.
    """

    def __missing__(self, key):
        ret = self[key] = self.default_factory(key)
        return ret
