# AGENTS.md

Instructions for coding agents (Claude Code, Cursor, Codex, etc.) working in this repo. Read this before changing anything.

## What this is

A drone swarm controlled by hand gestures. A webcam feeds MediaPipe hand tracking, the hand pose becomes a gesture, a small grammar turns gestures into swarm commands ("select drone 2, then move it forward"), and the commands drive simulated Crazyflie quadrotors in PyBullet. Real drones come later through the same backend interface.

## Architecture

```
webcam ──> hand_tracker.py ──> gestures.classify() ──> grammar.GestureGrammar ──> commands.SwarmCommander ──> swarm backend
           (MediaPipe)         (landmarks -> gesture)  (gestures -> commands)     (commands -> targets)        (targets -> flight)
```

| Module | Job | Imports allowed |
|---|---|---|
| `gesture_swarm/gestures.py` | 21 landmarks -> `GestureReading` (gesture, confidence, pointer, direction) | numpy only |
| `gesture_swarm/grammar.py` | Debounce, select-then-command, hover override, timeouts -> `Command`s | stdlib only |
| `gesture_swarm/commands.py` | `Command` -> per-drone target positions, arena clamp, separation | numpy only |
| `gesture_swarm/swarm.py` | Backends: `KinematicSwarm` (no physics), `PyBulletSwarm` (gym-pybullet-drones + PID) | numpy; PyBullet imported lazily |
| `gesture_swarm/pipeline.py` | Ties grammar + commander + backend; steps the sim in real time; logs latency | no OpenCV, no MediaPipe |
| `gesture_swarm/hud.py` | All drawing (hand, status, top-down map, 3D panel) | OpenCV |
| `gesture_swarm/hand_tracker.py` | MediaPipe Tasks `HandLandmarker` (VIDEO mode), model download | MediaPipe |
| `gesture_swarm/app.py` | The interactive app: camera or keyboard input, window, main loop | everything |
| `gesture_swarm/synthetic.py` | Fake hands for tests and scripted demos | numpy |
| `scripts/scripted_demo.py` | Headless scripted run rendered to a GIF | everything |

## Conventions

- World frame: meters and seconds, x right, y forward, z up. Image coordinates are normalized 0..1 with y pointing down. `Arena.to_world()` converts between them.
- `Command.targets is None` means every drone.
- Keep `gestures`, `grammar`, `commands`, and `pipeline` free of OpenCV and MediaPipe so they stay fast to test.
- Python 3.12+, type hints, dataclasses. No global state.

## Hard rules

1. Run `python -m pytest -q` before and after every change. Everything must pass.
2. OPEN_PALM means "everyone hover, clear selection" from any state, with the shortest debounce. Never weaken this. It's the safety override.
3. Anything slow (ML inference beyond the hand landmarker, LLM calls, file I/O) stays off the main loop. The loop has to keep up with the camera.
4. New gesture: add its shape to `synthetic.py`, add tests in `tests/test_gestures.py`, then add the rule. New command: test it in `tests/test_commands.py` and `tests/test_grammar.py`.
5. Keep the gesture table in `README.md` in sync with the code.
6. Work in small, reviewable steps. When you finish a roadmap item, tick it in `docs/ROADMAP.md`.

## Commands

```bash
./setup.sh                                          # venv + deps + tests
source .venv/bin/activate
python -m pytest -q                                 # tests (PyBullet test skips if not installed)
python -m gesture_swarm.app --input keyboard        # no webcam: keys stand in for gestures
python -m gesture_swarm.app                         # webcam + PyBullet sim
python -m gesture_swarm.app --backend kinematic     # webcam + lightweight sim
python scripts/scripted_demo.py                     # render docs/demo_sim.gif headless
```

## Where to start

Pick the first unchecked item in `docs/ROADMAP.md`.
