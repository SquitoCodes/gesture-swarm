# Gesture Swarm

Control a drone swarm with hand gestures. A webcam feeds MediaPipe hand tracking, a gesture grammar turns hand shapes into swarm commands, and simulated Crazyflie 2.x quadrotors fly them in PyBullet. Real drones are next.

![Scripted run in simulation](docs/demo_sim.gif)

*Scripted run: drawn hands stand in for the webcam so the whole chain can be tested headless. Webcam demo coming.*

## How it works

1. **Hand tracking.** MediaPipe's Hand Landmarker finds 21 points on your hand in every frame.
2. **Gesture.** Distance ratios between those points decide which fingers are extended, which gives one of six gestures. Ratios don't change with hand size or rotation.
3. **Grammar.** A gesture only counts after it's held for a moment, so the in-between frames never fire commands. You can pick **who** first (pinch a drone), then say **what**.
4. **Commander.** Commands become target positions, kept inside the arena and spaced apart.
5. **Flight.** Each simulated drone runs its own PID position controller toward its target.

| Gesture | Command | Notes |
|---|---|---|
| Open palm | Everyone hovers, selection clears | Safety override. Works from any state, fastest to trigger |
| Thumbs up | Take off | Selected drone, or everyone |
| Fist | Land | Hold for 1 second so it can't fire by accident |
| Peace sign | Next formation (circle, line) | |
| Point | Move in the pointing direction | Continuous while you point |
| Pinch | Select the drone nearest the pinch point | Next commands go only to that drone. Expires after 3 s idle |

## Quickstart (macOS or Linux, Python 3.12+)

```bash
./setup.sh                      # venv, dependencies, runs the tests
source .venv/bin/activate

python -m gesture_swarm.app --input keyboard    # no webcam needed: keys stand in for gestures
python -m gesture_swarm.app                     # webcam + PyBullet sim
python -m gesture_swarm.app --backend kinematic # webcam + lightweight sim (faster)
```

- On macOS, give your terminal (or Cursor / VS Code) camera access in System Settings > Privacy & Security > Camera.
- If `pybullet` fails to build on macOS, run `xcode-select --install` first.
- The hand model downloads to `models/` on first run.
- On quit, the app prints capture-to-command latency (mean, p95, max).

## Tests

```bash
python -m pytest -q
```

Every layer is tested with synthetic hands, including an end-to-end run from gestures to a landed swarm and a real PyBullet takeoff.

## Layout

```
gesture_swarm/   gestures, grammar, commands, swarm backends, pipeline, HUD, app
tests/           unit and end-to-end tests
scripts/         scripted_demo.py renders a headless run to a GIF
docs/            ROADMAP.md, demo GIF
AGENTS.md        architecture and rules for coding agents
```

## Built with AI agents

This repo is set up for agentic development. `AGENTS.md` (and `CLAUDE.md`) give coding agents the architecture, the safety rules, and the commands, and `docs/ROADMAP.md` is the task list they work from.

## Roadmap

Real-hand tuning, a learned PyTorch gesture classifier, few-shot "teach it a gesture" mode, collision avoidance, then ESP32 or Crazyflie hardware. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Credits

Simulation: [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) (MIT). Hand tracking: [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
