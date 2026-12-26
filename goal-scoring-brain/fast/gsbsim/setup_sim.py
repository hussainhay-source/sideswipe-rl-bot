"""Build gsbsim (Box2D 2.3 + the GSB physics):  python fast/gsbsim/setup_sim.py build_ext --inplace"""
import glob
import os

from setuptools import Extension, setup

here = os.path.dirname(os.path.abspath(__file__))
b2 = os.path.join(here, "..", "third_party", "box2d_src", "box2d-py-2.3.8")
src = [os.path.join(here, "gsbsim.cpp")]
for sub in ("Collision", "Collision/Shapes", "Common", "Dynamics", "Dynamics/Contacts", "Dynamics/Joints", "Rope"):
    src += glob.glob(os.path.join(b2, "Box2D", sub, "*.cpp"))
setup(name="gsbsim", ext_modules=[Extension("gsbsim", src, include_dirs=[b2], language="c++",
                                             extra_compile_args=["/EHsc"])])
