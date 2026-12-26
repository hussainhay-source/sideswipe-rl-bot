"""Training components for GSB Training V1.

* :mod:`training.opponents` - rule based opponents of different strength.
* :mod:`training.ppo` - a dependency-free PPO implementation in NumPy for a
  factorised ``MultiDiscrete`` action space.
* :mod:`training.vec_env` - a small synchronous vectorised environment.
"""

__all__ = ["opponents", "ppo", "vec_env"]
