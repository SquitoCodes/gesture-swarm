# Roadmap

Ordered so each step builds on the last. Tick items as they land.

## v0: simulation pipeline (done)

- [x] Rule-based gesture classifier on MediaPipe landmarks (palm, fist, point, pinch, peace, thumbs up)
- [x] Gesture grammar: debounce, select-then-command, hover override, selection timeout, hold-to-land
- [x] Commander: takeoff, land, hover, move, circle/line formations, arena limits, target separation
- [x] Backends: kinematic (no physics) and PyBullet Crazyflie 2.x with PID control
- [x] App with webcam or keyboard input, HUD, top-down map, 3D panel, latency logging
- [x] Tests for every layer, plus a headless scripted demo

## 1. Make it work with a real hand

- [ ] Run with the webcam and tune `GestureConfig` thresholds until all six gestures are reliable
- [ ] `scripts/record_gestures.py`: press a key to label, save each frame's 21 landmarks + label to CSV
- [ ] Learned classifier in PyTorch: small MLP on wrist-relative, palm-scaled landmarks. Report accuracy and a confusion matrix against the rule-based one. Add a `Classifier` interface so the app can switch between them, and keep the rules as a fallback.
- [ ] Measure end-to-end latency (capture -> command is already logged; add command -> drone motion) and put the numbers in the README
- [ ] Record a real demo GIF (webcam + sim side by side) and replace `docs/demo_sim.gif`

## 2. Better swarm behavior

- [ ] Real collision avoidance (ORCA / velocity obstacles) instead of only separating targets
- [ ] More formations: grid, V, follow-the-leader
- [ ] Pinch-and-drag: while pinching, the selected drone follows the pinch point
- [ ] Two hands: left hand selects, right hand commands

## 3. Teach it new gestures (the AI part)

- [ ] Gesture embeddings (triplet or contrastive loss) so a new gesture can be added from about 10 examples, matched by nearest neighbor, with no retraining
- [ ] Teach mode in the app: record examples, name the gesture, bind it to a command
- [ ] Motion gestures (swipe, circle) with a small temporal model (GRU or 1D CNN) over about 1 second of landmarks
- [ ] LLM layer, off the control loop: bind combos in plain English ("pinch then circle means orbit me") and accept mission commands ("sweep the room")

## 4. Real drones

- [ ] Hardware backend with the same `SwarmBackend` interface: ESP32 drones (ESP-Drone firmware, ESP-NOW link) or Crazyflies
- [ ] Indoor positioning from an overhead webcam with AprilTags on the drones
- [ ] Safety outside the vision loop: geofence, battery checks, a kill switch that works even if the app freezes
