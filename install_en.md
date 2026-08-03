# DGX Spark: Isaac Sim / Isaac Lab Installation and Robot RL Command Guide

Terminal commands, in order, for setting up a fresh NVIDIA DGX Spark (GB10,
ARM64): installing Isaac Sim, running robot demos, installing Isaac Lab,
training a locomotion policy with PPO, and exporting the policy for
sim-to-real deployment. Every command in this guide was verified on real
hardware.

---

## 0. Preflight checks

```bash
# Architecture (must be aarch64)
uname -m

# GPU / driver (recommended driver for Isaac Sim 6.0.1: 580.159.03)
# Warning: R590-series drivers have a known RTX renderer crash issue
nvidia-smi

# GLIBC version (2.35 or later required for manylinux_2_35 wheels)
ldd --version

# Free disk space (about 50 GB recommended)
df -h /home
```

## 1. Python environment (conda)

A system python3.12 venv fails during install because psutil and
PyOpenGL-accelerate are built from source and Python.h is missing.
Conda's Python ships its own headers, so no sudo is needed.

```bash
# Install miniforge first if you do not have it (skip otherwise)
# curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
# bash Miniforge3-Linux-aarch64.sh

conda create -n venv_sim -y python=3.12
conda activate venv_sim
pip install --upgrade pip
```

## 2. Install PyTorch + Isaac Sim

```bash
# CUDA 13 (cu130) build of PyTorch
pip install -U torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130

# Isaac Sim 6.0.1 full package (several GB download, takes a while)
pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com
```

Required environment variables before running. Add them to `~/.bashrc`.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
# Mandatory on aarch64: without it the app exits immediately due to
# shared-library load ordering
export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1
```

## 3. Verify the installation

### 3-1. Headless smoke test

```bash
python - <<'EOF'
import os
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
from isaacsim.simulation_app import SimulationApp
app = SimulationApp({"headless": True})
print("=== SimulationApp started OK ===")
import omni.usd
from pxr import UsdGeom
ctx = omni.usd.get_context(); ctx.new_stage()
UsdGeom.Cube.Define(ctx.get_stage(), "/World/TestCube")
for _ in range(3):
    app.update()
print("=== Stage update OK ===")
app.close()
EOF
```

### 3-2. GUI run (with a monitor or remote desktop)

```bash
# First launch takes several minutes for RTX shader compilation.
# After that the viewport renders at around 110 FPS.
DISPLAY=:1 isaacsim
```

## 4. Robot demo: Spot locomotion + onboard sensors

Uses the pretrained policy examples shipped with Isaac Sim 6.0
(isaacsim.robot.policy.examples). Note the 6.0 API changes: policy commands
must be torch tensors (not numpy), and many legacy omni.isaac.* modules were
removed.

```bash
# Warehouse environment + Spot quadruped (scripts in isaac_demo/scripts/)
python isaac_demo/scripts/spot_warehouse_demo.py

# Mount a camera + RTX LiDAR on Spot, collect RGB / depth / point clouds
python isaac_demo/scripts/spot_sensors_demo.py

# Visualize the collected data (RGB / Depth / LiDAR BEV)
python isaac_demo/scripts/visualize_sensors.py
```

Core policy-call snippet:

```python
from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
import torch
spot = SpotFlatTerrainPolicy(prim_path="/World/Spot", position=[0, 0, 0.8])
# In the physics callback: [vx, vy, wz] command as a torch tensor
spot.forward(step_size, torch.tensor([0.7, 0.0, 0.35]))
```

## 5. Install Isaac Lab

The version matching Isaac Sim 6.0 is the 3.0.0b2 line. Training scripts are
not included in the pip package, so clone the repository as well.

```bash
pip install "isaaclab[all]==3.0.0b2.post1" --extra-index-url https://pypi.nvidia.com

cd ~
git clone --depth 1 https://github.com/isaac-sim/IsaacLab.git
```

## 6. Reinforcement learning (PPO, ANYmal-D quadruped)

```bash
cd ~/IsaacLab

# Short validation run: 2048 parallel envs x 100 iterations
# (pure training time about 1 min 35 s on GB10)
LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 \
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Flat-Anymal-D-v0 --headless \
  --num_envs 2048 --max_iterations 100

# Full run: 4096 parallel envs x 500 iterations
# (about 8 minutes, mean reward reaches about 22)
LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 \
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Flat-Anymal-D-v0 --headless \
  --num_envs 4096 --max_iterations 500

# Training curves (add --host 0.0.0.0 for remote browser access)
tensorboard --logdir logs/rsl_rl/anymal_d_flat
```

## 7. Play the trained policy and record video

```bash
# Find the latest checkpoint
ls -t logs/rsl_rl/anymal_d_flat/*/model_*.pt | head -3

# Play 16 robots and record an mp4 (saved under logs/.../videos/play/)
LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 \
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Flat-Anymal-D-v0 --num_envs 16 \
  --checkpoint logs/rsl_rl/anymal_d_flat/<RUN>/model_499.pt \
  --headless --video --video_length 300
```

## 8. Sim-to-real: export the deployable model

Running play.py automatically exports JIT and ONNX models. Copy the file to
the robot's onboard computer (Jetson class) and run it in a 50 Hz control
loop; inference takes under 1 ms.

```bash
ls logs/rsl_rl/anymal_d_flat/<RUN>/exported/
# policy.pt    (TorchScript JIT)
# policy.onnx  (ONNX - for embedded deployment)
```

Minimal deployment loop outline:

```python
import torch
policy = torch.jit.load("policy.pt")
# At 50 Hz: sensors -> assemble 48-dim observation (includes the 3-dim
# velocity command) -> 12-dim joint targets -> PD controller
action = policy(obs)
```

Checklist before touching real hardware:

- Retrain with generous domain randomization (friction, mass, motor gains,
  sensor noise)
- Calibrate actuators against measurements (actuator network)
- Use a support harness and an emergency stop; start at low speed

## 9. Troubleshooting summary

| Symptom | Cause / fix |
|---------|-------------|
| App exits immediately with library-load warnings | Missing `LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1` |
| Python.h missing during pip install | Use conda Python 3.12 instead of a system venv |
| RTX crash in the GUI | R590-series driver issue; switch to 580.159.03 |
| SpotFlatTerrainPolicy TypeError (name argument) | Signature changed in 6.0; remove the name argument |
| Type error in policy forward with numpy input | Pass the command as a torch tensor |
| omni.isaac.* import fails | Modules reorganized in 6.0; use isaacsim.* paths |

## References

- Isaac Sim installation docs: https://docs.isaacsim.omniverse.nvidia.com/
- Isaac Lab docs: https://isaac-sim.github.io/IsaacLab/
- Arm Learning Path (DGX Spark + Isaac): https://learn.arm.com/learning-paths/laptops-and-desktops/dgx_spark_isaac_robotics/
- rsl_rl (PPO implementation): https://github.com/leggedrobotics/rsl_rl

---

## Appendix. How long would this take a human? (by skill level)

The estimate is grounded in where time actually went during this setup.
Fixed waiting time (multi-GB downloads, first shader compilation, training
runs) is about 1.5-2 hours for everyone. What separates people is pitfall
debugging time. This setup hit five pitfalls: the R590 driver crash, the
missing Python.h header, the libgomp preload, pairing Isaac Sim and Isaac
Lab versions, and the 6.0 API changes. None of them produce error messages
that point directly at the cause, so each one typically requires forum or
issue-tracker searching.

| Stage | Advanced (fluent Linux+ML) | Intermediate (Linux ok, new to Isaac) | Beginner (no Linux) |
|-------|------|------|------|
| 0-1. Checks, conda env | 15 min | 30 min - 1 h | half a day (learning terminal/conda) |
| 2. Isaac Sim install | 1 h (incl. waits) | 2-4 h (1-2 pitfalls like Python.h) | 1-3 days (every error is a wall) |
| 3. Verification | 30 min | 1-2 h (libgomp, driver pitfalls) | 1-2 days (incl. remote GUI setup) |
| 4. Robot demos | 1-2 h | half a day - 1 day (stale example code) | 2-4 days |
| 5-7. Isaac Lab + training | 1-2 h | half a day - 1 day (version pairing) | 2-3 days |
| 8. Sim-to-real export | 30 min | 1-2 h | needs separate study |
| **Total** | **0.5-1 day** | **2-4 days** | **1-2 weeks or more** |

Notes:

- The biggest variable is search skill: the same error takes one person
  10 minutes on a forum and another person two days.
- With a verified command sequence and pitfall list like this document,
  each level roughly halves; even beginners come down to about 2-3 days.
- For reference, this particular setup was done together with an AI coding
  agent and reached trained-RL results in about half a day of active work.
  The largest saving was pitfall debugging (root-causing, forum searching,
  code fixes) shrinking to minutes.
