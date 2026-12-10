# Copyright (c) 2015-2026 The Regents of the University of Michigan.
# This file is from the coxeter project, released under the BSD 3-Clause License.

"""Define tabulated shape families.

Tabulated shape families are defined by a dictionary of data that can be
converted into a shape by some well-defined schema. One example is the `GSD
shape schema <gsd:shapes>`, which defines how to translates dictionaries with
the appropriate formatting into a shape. These shape families may be
constructed from a JSON file that can be read into a dictionary with the
appropriate formatting.
"""

import json

from .. import _families
from ..shape_getters import from_gsd_type_shapes
from .shape_family import ShapeFamily


class TabulatedGSDShapeFamily(ShapeFamily):
    """A tabulated shape family, used to generate families of named polyhedra.

    The values of the dictionary used to construct this class must adhere to
    the :ref:`GSD shape spec <gsd:shapes>`. Each mapping may contain additional
    data, which is ignored when the class is called to actually produce
    :class:`~coxeter.shapes.Shape` objects.

    Args:
        data (Mapping):
            A dictionary containing valid shape definitions.
    """

    def __init__(self, data):
        self._data = data
        self._shape_names = [*data.keys()]
        self._shape_specs = [*data.values()]

    @property
    def data(self):  # noqa: D102
        return self._data

    @property
    def names(self):
        """A list of names for the shapes in the family, in alphabetical order."""
        return self._shape_names

    @classmethod
    def _from_json_file(cls, filename, classname=None, docstring=None):
        with open(filename) as f:
            return cls._from_data(json.load(f), classname, docstring)

    @classmethod
    def _from_catalog(cls, filename, classname=None, docstring=None):
        return cls._from_data(
            json.loads(_families.catalog_json(filename)), classname, docstring
        )

    @classmethod
    def _from_data(cls, data, classname, docstring):
        family = cls(data=data)
        if classname is not None:
            family.__name__ = classname
        if docstring is not None:
            family.__doc__ = docstring
        return family

    def get_shape(self, name):
        """Use the class's data to produce a shape for the given name.

        Args:
            name (str):
                The key of the desired shape in the data dict.

        Returns
        -------
            :class:`~.ConvexPolyhedron`: The requested shape.
        """
        return from_gsd_type_shapes(self.data[name])

    def __iter__(self):
        """Iterate over the names and geometries associated with the class.

        Yields
        ------
            tuple[str, :class:`~.ConvexPolyhedron`]:
                An iterator of shape names and the related polyhedron objects.
        """
        for key in self.names:
            yield (key, self.get_shape(key))
