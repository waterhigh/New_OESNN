# Optical SNN Paper Experiment Checklist

This file is the strict experiment list for pushing the project toward a NeurIPS-level submission.

Use it as a gate, not as a suggestion list.

## A. Main Comparison

These are the minimum headline experiments.

- `hybrid` on `PathMNIST`
- `resnet18` on `PathMNIST`
- `resnet50` on `PathMNIST`
- identical input resolution
- identical train/val/test split
- identical random seed for the first headline table
- identical clean augmentation budget outside the optics-specific branch

Report:

- clean test accuracy
- clean test AUC
- blur robustness summary
- energy proxy summary

## B. Statistical Reliability

These are mandatory if you want the paper to look serious.

- repeat `hybrid`, `resnet18`, `resnet50` with at least `3` seeds
- report `mean +- std`
- include per-seed raw numbers in appendix or supplementary material

Recommended:

- seeds: `42, 43, 44`

## C. Core Ablations

These are the most important ablations for causal interpretation.

### C1. Optical Formulation

- `full` LG
- `phase_only`
- `amplitude_only`
- `pure_snn` with optical branch disabled
- `optical_only` with raw image disabled

Question answered:

- is the gain from true LG optics, from phase only, or from simply adding another branch?

### C2. Temporal Design

- `T=1`
- `T=2`
- `T=4`
- `T=6`
- temporal attention on
- temporal attention off

Question answered:

- is time multiplexing genuinely useful?

### C3. Routing Design

- learned router
- fixed router
- uniform router

Question answered:

- does adaptive mode routing matter?

### C4. Optical Parameter Learning

- learnable `w0`
- fixed `w0`
- learnable gain
- fixed gain

Question answered:

- do the optical parameters learn useful task-specific filters?

### C5. Mode Bank Design

- `full`
- `minimal`
- `edge_only`
- `texture_only`

Question answered:

- which physical modes matter most?

## D. Robustness Experiments

These are central to your paper story.

- Gaussian blur severity `1-5`
- defocus blur severity `1-5`
- Gaussian noise severity `1-5`

Recommended additions:

- brightness shift
- contrast shift
- motion blur

Report:

- full severity curve
- mean blur accuracy
- worst-case accuracy
- relative drop from clean

## E. Cross-Dataset Generalization

You should not stay on one dataset.

Required minimum:

- `PathMNIST`
- `BloodMNIST`
- `DermaMNIST`
- `TissueMNIST`

Recommended:

- at least one non-medical dataset such as `CIFAR-10`

Question answered:

- is the method specific to one pathology dataset, or a broader blur-robust visual mechanism?

## F. Energy and Efficiency

Current code supports energy proxy. That is useful, but not enough by itself.

Required:

- MAC/AC proxy
- total energy proxy
- model parameter count
- latency or throughput

Recommended:

- spike density by stage
- activation sparsity by time step
- GPU wall-clock latency per image
- if available, actual power measurements on one hardware platform

## G. Optical Mechanism Analysis

These are high-value figures for reviewers.

- learned `w0` values across runs
- optical transfer functions visualization
- response maps for representative clean/blurred samples
- gate values over time for different classes
- compare `(l, p)` responses under blur

Question answered:

- are the physical modes doing what the paper claims?

## H. Failure Cases

Do not omit these.

- classes where hybrid still underperforms CNN
- samples where optics hurts clean accuracy
- cases where blur robustness gain disappears

## I. Fairness Checks

- same image size across compared models
- no test-set model selection
- same optimizer family when possible
- same epoch budget unless justified
- same number of seeds
- same corruption generator for all models

## J. Final Paper Tables

The paper should contain at least:

1. Main comparison table
2. Seed mean/std table
3. Optical ablation table
4. Temporal ablation table
5. Cross-dataset generalization table
6. Robustness severity curve figure
7. Energy comparison table
8. Mechanism visualization figure
