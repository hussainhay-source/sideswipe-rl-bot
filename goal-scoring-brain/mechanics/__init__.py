"""Action V2 mechanics extensions layered on the vendored PhysicsGym.

The vendored files are never modified.  This package contains:

* :mod:`mechanics.vehicle` - a corrected jump/dodge/air-roll controller and an
  oriented arena clamp that allows real wall contact.
* :mod:`mechanics.contact` - car/ball contact capture with manifold points.
* :mod:`mechanics.shots` - shot classification and collision-triggered shot
  impulses (Red/Gold/Purple aliases over verified Jump/Dodge/Critical geometry).
"""

from .contact import CarBallContact, MechanicsContactListener
from .shots import ShotMechanicsLayer, ShotResult, ShotType
from .vehicle import MechanicsVehicle

__all__ = [
    "CarBallContact",
    "MechanicsContactListener",
    "MechanicsVehicle",
    "ShotMechanicsLayer",
    "ShotResult",
    "ShotType",
]
