# codex_v1: Physics-Guided Optical Spiking ResNet

This folder contains a new optical-front-end + SNN architecture built on top of your previous idea, but with the physics and training logic corrected.

The design goal is:

- stay close to `ResNet18`-class accuracy on MedMNIST-style tasks
- narrow the gap to `ResNet50` through a stronger residual SNN backbone
- improve robustness under `Gaussian blur` and `defocus blur`
- reduce electronic compute through sparse spike propagation after the optical stem

It does **not** claim fixed performance numbers before training. It gives you a physically consistent and experimentally fair framework to test that hypothesis.

## 1. What Changed Relative to Your Old Version

Your previous main branch had four core issues:

1. The main model used a `phase-only` optical layer, so `p` did not work and `w0` had no gradient.
2. The optical output used `|E|` while the README described optical intensity. This version uses `|E|^2`.
3. The training/evaluation path mixed validation and test logic, and some SNN resets were missing.
4. The ResNet baseline in standard torchvision form is unfair on `32x32` inputs because `7x7 stride=2 + maxpool` over-downsamples tiny images.

This new version fixes all four.

## 2. Model Overview

The new model is `OpticalSpikingResNet`, defined in:

- `models/optical_frontend.py`
- `models/spiking_backbone.py`
- `models/hybrid_model.py`

The pipeline is:

1. Resize the image to the optical simulation plane, default `32x32`.
2. Convert RGB to luminance **only for the optical branch**.
3. Apply a bank of physically defined Laguerre-Gaussian filters in the Fourier domain.
4. Convert the filtered complex field back to optical intensity.
5. Use a step-wise mode router to present different optical mode mixtures over SNN time steps.
6. Fuse `raw image channels + optical mode channels`.
7. Feed the sequence into a residual spiking backbone with temporal attention aggregation.

This means the model keeps:

- raw color information for histology-like datasets
- physics-based optical edge/texture channels
- sparse spike computation after the stem

## 3. Optical Front-End

The transfer function implemented here is:

```math
H_{p}^{l}(u,v) \propto
\left(\frac{\sqrt{2}\rho}{w_0}\right)^{|l|}
\cdot L_{p}^{|l|}\left(\frac{2\rho^2}{w_0^2}\right)
\cdot \exp\left(-\frac{\rho^2}{w_0^2}\right)
\cdot \exp(i l \phi)
```

where:

- `rho, phi` are polar coordinates in the spatial-frequency plane
- `l` is the topological charge
- `p` is the radial index
- `w0` is a learnable beam waist
- `L_p^{|l|}` is the associated Laguerre polynomial

The code then computes:

```math
I(x,y) = |\mathcal{F}^{-1}(\mathcal{F}(x)\cdot H_p^l)|^2
```

This is the correct optical intensity branch, not phase-only magnitude.

### Optical Mode Bank

Default modes:

- `(0, 0)` low-pass / context
- `(1, 0)` first-order edge
- `(-1, 0)` opposite chirality edge
- `(2, 0)` finer edge / higher spatial frequency
- `(0, 1)` ring texture
- `(1, 1)` corner-texture hybrid

Each mode has:

- its own learnable `w0`
- its own learnable optical gain

That is physically reasonable for a programmable SLM / mask bank.

## 4. Why the New Architecture Is More Plausible

### 4.1 Raw RGB is preserved

The optical branch uses luminance, but the backbone still receives raw RGB channels. This is important for datasets such as `PathMNIST`, where stain/color cues matter.

### 4.2 Time multiplexing is not fake anymore

Instead of pretending different `(l, p)` settings are useful while accidentally making them identical, this version uses a true multi-mode bank plus a learnable step router:

- each time step sees the same raw image
- each time step receives a different optical mode weighting
- the router can adapt those weights from the input luminance statistics

### 4.3 The SNN is not just “CNN + LIF”

The backbone is residual and multi-stage:

- dense analog stem
- spiking residual blocks
- global pooling
- spiking head
- temporal attention aggregation over steps

This is much closer to the design logic used by stronger deep SNN papers than a plain shallow stack.

### 4.4 Robustness augmentation is optical, not generic only

The training data path includes `RandomOpticsAugment`, which samples from:

- Gaussian blur
- Zernike-inspired defocus blur
- Gaussian noise

The defocus kernel is generated from a circular pupil with a defocus phase term, rather than only using a generic image-space blur.

## 5. Files

### Core Models

- `models/optical_frontend.py`
  Physical LG optical bank and step-wise routing.

- `models/spiking_backbone.py`
  Residual SNN backbone with temporal attention.

- `models/hybrid_model.py`
  Full hybrid optical + SNN model.

- `models/ann_baselines.py`
  Fair `ResNet18` and `ResNet50` baselines adapted to `32x32`.

### Data and Corruptions

- `data/medmnist_data.py`
  MedMNIST loading and transform building.

- `data/optical_corruptions.py`
  Gaussian blur, Gaussian noise, and physics-inspired defocus blur.

### Utilities

- `utils/metrics.py`
  Criterion and accuracy/AUC computation.

- `utils/checkpoint.py`
  Save/load helpers.

- `utils/energy.py`
  MAC/AC proxy energy profiler.

### Scripts

- `train_hybrid.py`
  Train the optical SNN.

- `train_baseline.py`
  Train `ResNet18` or `ResNet50`.

- `evaluate_robustness.py`
  Evaluate corruption robustness on the test set.

- `compare_energy.py`
  Compare ANN dense MACs and hybrid sparse AC/MAC proxy energy.

- `run_pathmnist_experiment.py`
  One-click Python experiment orchestrator for `hybrid + resnet18 + resnet50`.

- `run_pathmnist_experiment.ps1`
  Windows PowerShell entrypoint for the full `PathMNIST` suite.

- `run_paper_experiments.py`
  Paper-grade experiment orchestrator for `main + seed sweep + optical ablation + temporal ablation + cross-dataset + robustness + energy`.

- `run_paper_experiments.sh`
  Bash entrypoint for the full paper suite.

- `EXPERIMENT_CHECKLIST.md`
  Full required experiment list before writing the paper.

- `README_paper.md`
  Submission-oriented story, claims, reviewer concerns, and strongest contribution framing.

- `demo_forward.py`
  Minimal forward sanity test.

## 6. Recommended Workflow

### 6.0 One-Click PathMNIST Suite

If you want the full controlled experiment in one command, use:

```powershell
python codex_v1/run_pathmnist_experiment.py `
  --python-exe D:\anaconda3\envs\torch\python.exe `
  --data-root ./medmnist_data `
  --experiment-root ./experiments/pathmnist_full `
  --device cuda
```

Or on Windows PowerShell:

```powershell
.\codex_v1\run_pathmnist_experiment.ps1 `
  -PythonExe D:\anaconda3\envs\torch\python.exe `
  -DataRoot ./medmnist_data `
  -ExperimentRoot ./experiments/pathmnist_full `
  -Device cuda
```

This runner will:

1. train `hybrid`
2. train `resnet18`
3. train `resnet50`
4. evaluate robustness for all three
5. run energy comparison
6. write an aggregated final comparison table

Key outputs:

- `experiments/pathmnist_full/hybrid/summary.json`
- `experiments/pathmnist_full/resnet18/summary.json`
- `experiments/pathmnist_full/resnet50/summary.json`
- `experiments/pathmnist_full/reports/hybrid_robustness.csv`
- `experiments/pathmnist_full/reports/resnet18_robustness.csv`
- `experiments/pathmnist_full/reports/resnet50_robustness.csv`
- `experiments/pathmnist_full/reports/energy_report.json`
- `experiments/pathmnist_full/reports/pathmnist_comparison.csv`
- `experiments/pathmnist_full/reports/pathmnist_comparison.json`

The runner also writes:

- `experiment_config.json`
  fixed experiment manifest

- `last_*.pth`
  resume checkpoints for interrupted training

### 6.0b Paper-Grade Experiment Suite

For the full submission-oriented matrix, use:

```bash
python codex_v1/run_paper_experiments.py \
  --python-exe D:/anaconda3/envs/torch/python.exe \
  --data-root ./medmnist_data \
  --experiment-root ./experiments/paper_suite \
  --groups main,seed_sweep,optical_ablation,temporal_ablation,cross_dataset,robustness,energy \
  --main-dataset pathmnist \
  --cross-datasets bloodmnist,dermamnist,tissuemnist \
  --seeds 42,43,44 \
  --device cuda
```

Or through bash:

```bash
PYTHON_EXE=D:/anaconda3/envs/torch/python.exe \
bash codex_v1/run_paper_experiments.sh \
  --data-root ./medmnist_data \
  --experiment-root ./experiments/paper_suite \
  --groups all \
  --device cuda
```

This suite writes:

- `paper_main_comparison.csv`
- `paper_seed_summary.csv`
- `paper_optical_ablation.csv`
- `paper_temporal_ablation.csv`
- `paper_cross_dataset.csv`
- `paper_report.json`

### 6.1 Sanity Check

```bash
python codex_v1/train_hybrid.py --dry-run --device cpu
python codex_v1/train_baseline.py --dry-run --device cpu
```

### 6.2 Train the Hybrid Optical SNN

```bash
python codex_v1/train_hybrid.py ^
  --data pathmnist ^
  --data-root ./medmnist_data ^
  --batch-size 128 ^
  --epochs 120 ^
  --time-steps 4 ^
  --image-size 32 ^
  --optics-augment-prob 0.35 ^
  --output-dir ./outputs_hybrid_pathmnist
```

### 6.3 Train Fair ANN Baselines

```bash
python codex_v1/train_baseline.py ^
  --model resnet18 ^
  --data pathmnist ^
  --data-root ./medmnist_data ^
  --batch-size 128 ^
  --epochs 120 ^
  --image-size 32 ^
  --output-dir ./outputs_resnet18_pathmnist
```

```bash
python codex_v1/train_baseline.py ^
  --model resnet50 ^
  --data pathmnist ^
  --data-root ./medmnist_data ^
  --batch-size 96 ^
  --epochs 120 ^
  --image-size 32 ^
  --output-dir ./outputs_resnet50_pathmnist
```

### 6.4 Evaluate Robustness

```bash
python codex_v1/evaluate_robustness.py ^
  --model-type hybrid ^
  --checkpoint ./outputs_hybrid_pathmnist/best_hybrid.pth ^
  --data pathmnist ^
  --data-root ./medmnist_data ^
  --output-csv ./reports/hybrid_robustness.csv
```

For ANN baselines:

```bash
python codex_v1/evaluate_robustness.py ^
  --model-type resnet18 ^
  --checkpoint ./outputs_resnet18_pathmnist/best_resnet18.pth ^
  --data pathmnist ^
  --data-root ./medmnist_data ^
  --output-csv ./reports/resnet18_robustness.csv
```

### 6.5 Compare Energy Proxy

```bash
python codex_v1/compare_energy.py ^
  --data pathmnist ^
  --data-root ./medmnist_data ^
  --hybrid-checkpoint ./outputs_hybrid_pathmnist/best_hybrid.pth ^
  --resnet18-checkpoint ./outputs_resnet18_pathmnist/best_resnet18.pth ^
  --resnet50-checkpoint ./outputs_resnet50_pathmnist/best_resnet50.pth ^
  --output-json ./reports/energy_report.json
```

## 7. Training Notes

### Good default settings

- `time_steps = 4`
  Start here. It gives meaningful optical multiplexing without excessive latency.

- `image_size = 32`
  Good for MedMNIST. If you move to larger inputs, increase stage width carefully.

- `optics_augment_prob = 0.25 ~ 0.40`
  This is the main robustness lever.

- `batch_size = 96 ~ 128`
  Reasonable for `32x32` under a mid-size GPU.

### If accuracy is below target

Try, in order:

1. train for more epochs, e.g. `150-200`
2. increase `time_steps` from `4` to `6`
3. increase `head_dim`
4. widen `stage_channels`
5. reduce optics augmentation probability slightly if clean accuracy drops too much

### If robustness is good but clean accuracy drops too much

Try:

1. lower `optics_augment_prob`
2. keep defocus/noise but reduce strong Gaussian blur frequency
3. train hybrid and ResNet baselines with identical clean augmentations outside the optics-specific branch

## 8. Energy Interpretation

`compare_energy.py` reports a **proxy**, not board-level real power:

- dense ANN layers are counted as `MAC`
- sparse spike-driven layers are approximated as `AC`
- default energy constants follow the widely used `45nm` MAC/AC proxy from Horowitz-style estimates
- the optical front-end is treated as passive optical hardware, so FFT/IFFT simulation cost is **not** included in the energy total

This is the right interpretation if your real target is an optical front-end plus neuromorphic / sparse electronic backend.

## 9. Expected Experimental Story

If training is stable, the expected comparison should look like this:

- clean accuracy:
  Hybrid close to `ResNet18`, possibly below `ResNet50` unless tuned heavily

- Gaussian blur / defocus blur:
  Hybrid should degrade more slowly because it already receives optical edge/texture views and has been trained with optics-aware corruption

- energy proxy:
  Hybrid should show lower electronic compute than dense CNN baselines because only the stem stays dense and the deeper pipeline becomes spike sparse

Whether the hybrid reaches “within a few points of ResNet50” depends on:

- dataset
- training budget
- time steps
- augmentation schedule
- channel width

So treat this code as a strong research baseline, not a guaranteed final optimum.

## 10. Literature Used for the Redesign

These are the papers that most directly shaped this implementation:

1. Fang et al., *Deep Residual Learning in Spiking Neural Networks*, NeurIPS 2021.
   Official page: https://proceedings.neurips.cc/paper/2021/hash/afe434653a898da20044041262b3ac74-Abstract.html

2. Cui et al., *STAA-SNN: Spatio-Temporal Axial Attention in Spiking Neural Networks*, CVPR 2025.
   OpenAccess: https://openaccess.thecvf.com/content/CVPR2025/html/Cui_STAA-SNN_Spatio-Temporal_Axial_Attention_in_Spiking_Neural_Networks_CVPR_2025_paper.html

3. Muller et al., *Classification Robustness to Common Optical Aberrations*, ICCV Workshops 2023.
   OpenAccess: https://openaccess.thecvf.com/content/ICCV2023W/AROW/html/Muller_Classification_Robustness_to_Common_Optical_Aberrations_ICCVW_2023_paper.html

4. Wang et al., *Optical-Vortex-Convolution-Enhanced Neural Network*, Laser & Photonics Reviews, 2025.
   DOI: https://doi.org/10.1002/lpor.202500927

5. Horowitz, *Computing's Energy Problem (and what we can do about it)*, ISSCC 2014.
   DOI: https://doi.org/10.1109/ISSCC.2014.6757323

## 11. Practical Caveats

- The code is verified for import, dry-run forward pass, grayscale/RGB input, and energy profiling.
- It has **not** been run here through a full multi-epoch MedMNIST training job.
- If you want the next step, the right follow-up is:
  train `hybrid + resnet18 + resnet50` on the same split, then run `evaluate_robustness.py` and `compare_energy.py`.
