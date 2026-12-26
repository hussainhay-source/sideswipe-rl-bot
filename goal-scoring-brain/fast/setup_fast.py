"""Build the C++ observation engine:  python fast/setup_fast.py build_ext --inplace"""
import os
import numpy as np
from setuptools import Extension, setup

np_dir = os.path.dirname(np.__file__)
here = os.path.dirname(os.path.abspath(__file__))
setup(
    name="gsbfast",
    ext_modules=[Extension(
        "gsbfast", [os.path.join(here, "gsbfast.cpp")],
        include_dirs=[np.get_include()],
        library_dirs=[os.path.join(np_dir, "random", "lib"), os.path.join(np_dir, "_core", "lib")],
        libraries=["npyrandom", "npymath"],
        extra_compile_args=["/O2", "/std:c++17", "/fp:precise", "/EHsc"],
    )],
)
