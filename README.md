# From COLMAP to One Forward Pass: How Depth Anything 3 Turns Any Views into 3D

Robot Perception (ROB-GY 6203, NYU, Fall 2026), Creative-2, Team 16: Ruoheng Sun, Yuxuan Luo.

An interactive web demo of Depth Anything 3 (DA3; Lin et al., arXiv:2511.10647). It ties DA3 to the course
lectures on stereo, multi-view geometry, SfM (COLMAP) and RGB-D.

Live page: https://leven-luo.github.io/robot-perception-creative2/

## What is on the page

| Section | What you can do |
|---|---|
| Ray explorer | Drag a pixel and see the 3D point P = t + D·d. Switch between two views, and change the focal length and a hidden world scale. |
| Why rays | How DA3's depth-ray output relates to back-projection with K⁻¹ (Lecture 6), and how cameras are recovered from rays. |
| Real DA3 run | Real output of DA3-BASE on four rendered views of a room with known ground truth: depth, error and confidence maps, a fused 3D point cloud you can rotate, and depth and pose errors. |
| Classical vs one pass | Step-by-step comparison of an SfM pipeline (matching, RANSAC, bundle adjustment) with DA3. |
| Scale and error | Stereo depth error Z²/(f·B) and the scale ambiguity of a single image. |
| Paper results, robotics uses, quiz | Numbers quoted from the paper's tables, where this matters for robots, and a four-question quiz. |

The ray explorer and pipeline cards are schematics computed in the browser. Only the "Real DA3 run" section shows
model output. The four input images are synthetic renders from our own script, not photographs.

## Files

| File | Purpose |
|---|---|
| `index.html` | The whole page: HTML, CSS and JavaScript, with no build step and no libraries. |
| `results.json` | Numbers for the real-run section, written by `experiment.py`. |
| `points.bin` | Fused point cloud, 45,000 points × 16 bytes (xyz float32, rgb uint8, view index uint8). |
| `view*.jpg`, `pred*.jpg`, `gt*.jpg`, `err*.jpg`, `conf*.jpg`, `single*.jpg` | Per-view images: input, DA3 depth, true depth, relative error, confidence, and depth from running that view alone. |
| `render_scene.py` | NumPy ray tracer that renders the room from four cameras and saves exact depth, K and poses. |
| `experiment.py` | Runs DA3-BASE on those images, scores it against ground truth and writes the web assets above. |

## Open the page locally

The page loads `results.json` and `points.bin` with `fetch`, so open it through a local server, not as a `file://` page:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000 in a browser.

## Reproduce the real DA3 run

Tested on an Apple Silicon Mac (PyTorch MPS) with Python 3.12; on other machines it falls back to the CPU.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy opencv-python addict
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
pip install -e Depth-Anything-3 --no-deps
# if an import fails, install the missing package listed in Depth-Anything-3's requirements

python render_scene.py scene          # writes scene/view0-3.png and scene/gt.npz
python experiment.py scene web        # downloads DA3-BASE (~540 MB) on first run, writes the assets into web/
```

Copy the files in `web/` next to `index.html` to update the page. Two workarounds for machines without CUDA are
already in `experiment.py`: it sets `KMP_DUPLICATE_LIB_OK=TRUE` and stubs `torch.cuda.is_bf16_supported`.

## Sources

- H. Lin et al., "Depth Anything 3: Recovering the Visual Space from Any Views," arXiv:2511.10647, 2025.
- Official code and weights: https://github.com/ByteDance-Seed/Depth-Anything-3 and https://huggingface.co/depth-anything/DA3-BASE (Apache-2.0).
- Robot Perception lecture slides, Dr. Chen Feng, NYU, Fall 2026.

## AI use

Claude (Anthropic, Claude Code) helped write the page, the scripts and this README, and ran the experiment.
