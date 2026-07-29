# PIVOT

**PIVOT is a hierarchical point-to-object graph world model for predicting multi-rigid-body dynamics under pushing actions and supporting model-predictive manipulation.**

It combines local point-level dynamics with object-level relational propagation, then uses the learned model inside Cross-Entropy Method (CEM) planning.

![PIVOT architecture](figures/architecture.svg)

## Why hierarchical point-to-object graphs?

A point graph captures local geometry and rigid motion, but long interaction chains require reasoning between objects. PIVOT encodes point histories, pools point features into object nodes, propagates messages through an object-level Interaction Network, and conditions the point decoder on the resulting relational context. An optional SE(2) projection guarantees rigid predicted objects during autoregressive rollout.

## Task

![Planar pushing task](figures/task.svg)

The model observes four point-cloud states and a push action, predicts the next state, and is rolled out autoregressively for up to 40 steps. Evaluation covers N=6, 8, and 10 objects and unseen ring, staggered, bottleneck, and branching layouts.

## Frozen-confirmation results

The final configuration and five checkpoint hashes were frozen before generating 15 new confirmation conditions containing 1,350 trajectories. None of these trajectories was used for training or hyperparameter selection.

| Metric | PIVOT vs lower-only | PIVOT vs flat graph |
|---|---:|---:|
| H40 OOD trajectory error | **-39.8%** | **-54.5%** |
| H40 non-target prediction error | **-37.5%** | -47.8% |
| H40 rotation error | competitive (-0.7%) | **-13.1%** |
| Non-rigid Procrustes residual | effectively eliminated | effectively eliminated |

The flat graph baseline becomes numerically unstable in several longer OOD rollouts. Cross markers labelled `DIVERGED` denote non-finite predictions; they are not silently omitted from the presentation.

![OOD point error](figures/ood_point_vs_horizon.png)

![OOD rotation error](figures/ood_rotation_vs_horizon.png)

![Object-count scaling at H40](figures/count_scaling_h40.png)

### CEM planning

Across N=6/8/10 and five seeds, PIVOT improved strict goal success by **10.4 percentage points**, reduced target-position error by **48.2%**, target-rotation error by **22.4%**, and collateral non-target displacement by **13.2%** relative to lower-only.

![CEM planning success](figures/cem_success_by_count.png)

## Repository layout

```text
PIVOT/
├── configs/           # frozen model and CEM settings
├── data/              # Pymunk generation and point-graph datasets
├── model/             # point encoder, object Interaction Network, PIVOT
├── training/          # mixed-precision training
├── evaluation/        # single-step and H1-H40 rollout evaluation
├── planning/          # CEM model-predictive planning
├── scripts/           # frozen-confirmation and analysis queues
├── results/           # compact CSV/JSON result artifacts
├── figures/           # architecture and final plots
└── tests/             # structural/permutation checks
```

## Installation

```bash
git clone https://github.com/daydayupang-maker/PIVOT.git
cd PIVOT
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Minimal reproduction

Generate a propagation-balanced N=6 dataset:

```bash
python data/generate_unbiased_balanced_dataset.py \
  --out artifacts/data_n6 --per-bucket-train 300 --per-bucket-val 60 \
  --per-bucket-test 60 --steps 50 --num-objects 6 \
  --arena-protocol fixed_density --seed 3000
```

Train PIVOT:

```bash
python training/train.py --data artifacts/data_n6 --out artifacts/pivot_seed0 \
  --epochs 20 --batch-size 128 --lr 0.0005 --model-type full \
  --pooling mean --object-input hidden --upper-aggregation mean \
  --fusion-mode film --upper-edge-weighting soft --near-threshold 0.14 \
  --upper-message-scale 0.5 --rotation-loss-weight 0.01 \
  --rigidity-loss-weight 0.1 --device cuda --amp --cache-data --seed 0
```

Evaluate a 40-step rollout with rigid projection:

```bash
python evaluation/rollout.py --data artifacts/data_n6 \
  --checkpoint artifacts/pivot_seed0/best.pt --split test \
  --out-json artifacts/pivot_seed0/rollout.json \
  --horizons 1 5 10 20 40 --batch-size 128 --device cuda --amp \
  --num-objects-override 6 --rigid-output-projection
```

Run CEM planning:

```bash
python planning/cem_planning.py --data artifacts/data_n6 \
  --checkpoints pivot=artifacts/pivot_seed0/best.pt \
  --rigid-projection-models pivot --planner cem --num-scenes 18 \
  --horizon 20 --candidates 64 --cem-iterations 4 \
  --device cuda --amp --out artifacts/cem_n6_seed0.csv
```

## Baselines

- **Lower-only:** identical point encoder/decoder without object-level messages.
- **Flat graph:** cross-object point messages in one graph without point-to-object hierarchy.
- **Upper interventions:** disable or perturb upper messages while retaining the trained lower path.
- **Pooling ablations:** mean, max, sum, and mean/variance point-to-object aggregation.

## Scope and limitations

PIVOT is evaluated in a 2D Pymunk rigid-body simulator and is not presented as a vision-to-control or real-robot system. SE(2) projection is an explicit physical constraint, not an emergent learned guarantee. Rotation is better than the flat baseline but only competitive with lower-only. The results support the hierarchical architecture against controlled graph baselines; they are not a claim of universal state-of-the-art performance.

## License

MIT. See [LICENSE](LICENSE).
