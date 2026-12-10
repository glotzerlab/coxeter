# Copyright (c) 2015-2026 The Regents of the University of Michigan.
# This file is from the coxeter project, released under the BSD 3-Clause License.

from setuptools import setup
from setuptools_rust import Binding, RustExtension

setup(
    rust_extensions=[
        RustExtension("coxeter._families", features=["python"], binding=Binding.PyO3)
    ],
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
    zip_safe=False,
)
