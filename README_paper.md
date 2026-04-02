# README_paper: How To Turn This Into A Submission-Grade Story

This file is not a user manual. It is the paper-positioning document.

## 1. The Strongest Version of the Story

The most defensible story is:

> A physics-guided optical front-end improves blur robustness by converting degraded images into multiple structured frequency-selective views, and a residual spiking backend integrates those views with sparse temporal computation, yielding a better robustness-efficiency tradeoff than dense CNN baselines.

That statement is much stronger than:

- "SNNs are naturally robust"
- "optical processing always improves classification"
- "we proved real hardware energy savings"

Do not oversell those weaker claims unless you have hardware evidence.

## 2. What Is Actually Novel Here

If the implementation is clean and the experiments are complete, your novelty is the combination of:

1. A physically meaningful LG optical bank rather than arbitrary learned image-space preprocessing.
2. Time-multiplexed multi-mode optical observations instead of one fixed optical transform.
3. A residual SNN backend that can integrate those mode-conditioned observations sparsely over time.
4. A robustness target focused on optical degradations, especially Gaussian blur and defocus blur, where the physics prior is relevant.

The novelty is **not** simply:

- "using SNN on medical data"
- "using Fourier filters"
- "adding attention"

Reviewers will have seen those individually. Your case is strongest when the paper argues that the **combination is mechanistically aligned with the corruption model**.

## 3. The Central Mechanism You Need To Prove

The paper must show all three links:

### Link A: The optical bank extracts degradation-resistant views

Evidence:

- mode response visualizations
- better retention of edge/texture structure under blur
- full LG beats phase-only and amplitude-only

### Link B: Time multiplexing matters

Evidence:

- `T=1,2,4,6` study
- learned routing beats fixed/uniform routing
- temporal attention improves aggregation

### Link C: The SNN gives efficiency without erasing the robustness benefit

Evidence:

- hybrid beats or matches dense CNN on blur robustness
- hybrid is competitive on clean accuracy
- hybrid has lower AC/MAC proxy than dense baselines

If you cannot prove all three links, the story weakens significantly.

## 4. The Best Claims To Put In The Abstract

If the experiments support them, the strongest claims are:

- the optical front-end is physically interpretable and task-adaptive
- the proposed hybrid model improves robustness to Gaussian and defocus blur
- the hybrid preserves competitive clean accuracy against strong CNN baselines
- the spiking backend reduces electronic compute through sparse temporal inference

Avoid putting this in the abstract unless proven:

- "state of the art"
- "real-time and ultra-low-power" without latency/power data
- "general robustness" if you only tested blur and noise

## 5. What Reviewers Will Attack First

### 5.1 "This is just extra preprocessing"

Response required:

- optical-only ablation
- pure SNN ablation
- full LG vs phase-only vs amplitude-only

### 5.2 "This is unfair to the CNN baseline"

Response required:

- fair `32x32` ResNet stem
- equal image size
- equal train budget
- equal evaluation pipeline
- multi-seed statistics

### 5.3 "The robustness gain comes from augmentation, not optics"

Response required:

- train with and without optics augmentation
- same clean augmentations for baselines
- show full LG still helps beyond augmentation alone

### 5.4 "Energy is not real"

Response required:

- explicitly call it energy proxy
- report AC/MAC assumptions
- add latency and spike sparsity
- if possible, add one real hardware measurement or deployment proxy

### 5.5 "It only works on a tiny benchmark"

Response required:

- multiple MedMNIST datasets
- at least one out-of-domain small-scale dataset if possible

## 6. The Complete Experimental Storyline

The paper should unfold in this order:

### Stage 1. Motivation

- dense CNNs are sensitive to blur and optical degradations
- blur destroys high-frequency cues
- optical physics offers structured frequency-selective transforms
- SNNs offer sparse temporal integration

### Stage 2. Method

- define the LG optical bank
- define optical intensity output
- define time-multiplexed routing
- define residual spiking backbone
- define robustness-aware training setup

### Stage 3. Main Results

- hybrid vs resnet18 vs resnet50 on PathMNIST
- clean accuracy
- blur robustness
- energy proxy

### Stage 4. Mechanism Validation

- ablations on optical formulation
- ablations on temporal routing
- ablations on mode bank
- learned parameter analysis

### Stage 5. Generalization

- more MedMNIST datasets
- maybe one non-medical dataset

### Stage 6. Limitations

- no physical hardware prototype yet
- energy is a proxy
- current scale is still modest

That is a coherent conference story.

## 7. What Makes This More NeurIPS-Like

To move from an application paper toward a stronger conference paper, the work needs:

1. clear mechanism-driven hypothesis
2. strong ablations
3. statistical reliability
4. broad enough evaluation
5. analysis, not just benchmark numbers

The codebase now supports the first four categories structurally, but the paper quality still depends on whether you actually run and report the full suite.

## 8. Which Script To Use

For the submission-grade suite, use:

- `run_paper_experiments.py`
- `run_paper_experiments.sh`

Example:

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

Or:

```bash
bash codex_v1/run_paper_experiments.sh \
  --python-exe D:/anaconda3/envs/torch/python.exe \
  --data-root ./medmnist_data \
  --experiment-root ./experiments/paper_suite \
  --groups all \
  --device cuda
```

## 9. Expected Deliverables Before Writing

You should not start writing the paper seriously before you have:

- `paper_main_comparison.csv`
- `paper_seed_summary.csv`
- `paper_optical_ablation.csv`
- `paper_temporal_ablation.csv`
- `paper_cross_dataset.csv`
- robustness CSVs
- energy report JSON
- qualitative mode-response figures

## 10. Practical Recommendation

The shortest path to a credible submission is:

1. run `main`
2. run `seed_sweep`
3. run `optical_ablation`
4. run `temporal_ablation`
5. run `robustness`
6. run `energy`
7. only then add `cross_dataset`

If the `main + seed + optical ablation` results are weak, do not waste time polishing the story. Fix the model first.
