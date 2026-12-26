# Third-party parts

The MIT licence in `LICENSE` covers this project's own code. It does not cover the parts below.

| Part | Where | Licence |
|---|---|---|
| RLS2D-PhysicsGym (2D simulator) | `goal-scoring-brain/vendor/` | MIT (its own LICENSE file) |
| pybox2d / Box2D sources | `goal-scoring-brain/fast/third_party/` | zlib-style (its own LICENSE files) |
| `vision/best.pt` | YOLO11s, trained with Ultralytics | AGPL-3.0 (Ultralytics) |

Physics numbers in the simulator, `mechanics/game_rules.py` and the `expert`
scripted opponent in `training/opponents.py` were derived from studying the game.
No game files, game code or game images are included.

This is an unofficial fan project. It is not affiliated with or endorsed by
Psyonix or Epic Games. Rocket League Sideswipe is their trademark.
