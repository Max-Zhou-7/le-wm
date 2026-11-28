
## Demo video (2026-11-28, test split, frozen models, no tuning)
- `hot3d_tools/demo.py <lance_dir> <fisheye_dir> figs/demo --seconds 15 --gif-seconds 5` (CPU node, ~1 min).
  Output figs/demo/ (Mac + `~/hot3d_results/demo/`): demo_<seg>.mp4 (15 s, 10 fps), .gif (5 s, half size), _still.png, demo_info.json.
- Clips by rule: head_only / interaction window (g8 labels) whose DINOv2 head_hands forecast wrist error is closest to the
  segment median (P0003_743d3087 row 7582, 14.4 cm; P0003_ebdc6ff7 row 22533, 14.1 cm). Clip starts 5 cycles before
  (interaction: 2, recording/50 ms rule).
- Pattern 1 real + 7 dropped. Forecast history = last real frame + the model's own earlier forecasts (gap_eval uses real
  history), so demo errors are not the eval numbers. Damped Kalman = GT wrists at real frames in the last 1 s, frozen g8
  params (100, .1, .5); its error is ~0 at real frames by design. Frames rotated 90 deg cw for display only.
