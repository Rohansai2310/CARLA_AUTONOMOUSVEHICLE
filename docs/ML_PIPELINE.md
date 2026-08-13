# Machine-Learning Pipeline

## 1. Purpose

The learned component predicts steering angle from a forward RGB image. It is
one input to steering fusion; it does not independently control throttle,
braking, routing or safety behavior.

## 2. Dataset

The loader expects AgentHuman HDF5 files under:

```text
dataset/AgentHuman/
├── SeqTrain/*.h5
└── SeqVal/*.h5
```

Each file must contain:

- `rgb`: image samples.
- `targets`: control/metadata vectors.

`STEERING_INDEX = 0` selects the steering target. Additional configured indices
identify throttle, brake, speed and navigation command fields, although the
current model trains only steering.

## 3. Preprocessing

For every sample:

1. The image is resized to `200×88`.
2. RGB channel order is retained.
3. Pixels are converted to `float32` and divided by 255.

The runtime applies the same preprocessing before CNN inference.

## 4. Augmentation

Training samples can receive:

- Horizontal flip with steering-sign inversion.
- Random brightness adjustment.
- Synthetic shadow.
- Horizontal/vertical translation with steering correction.

Augmentation improves robustness but must preserve label meaning. Validation
data is not augmented.

## 5. Model

The model follows an NVIDIA-style end-to-end steering architecture:

```text
Input 88×200×3
→ Conv 24, 5×5, stride 2, ELU
→ Conv 36, 5×5, stride 2, ELU
→ Conv 48, 5×5, stride 2, ELU
→ Conv 64, 3×3, ELU
→ Conv 64, 3×3, ELU
→ Flatten
→ Dense 100, ELU + Dropout 0.5
→ Dense 50, ELU
→ Dense 10, ELU
→ Dense 1, linear steering output
```

Training uses Adam with learning rate `1e-4`, mean-squared error loss and mean
absolute error as a metric.

## 6. Training

```bash
cd src
python3 train.py
```

Configured defaults:

- Batch size: 64.
- Maximum epochs: 40.
- Early stopping patience: 8 epochs.
- Learning-rate reduction after 3 stagnant validation epochs.
- Best-model checkpointing on validation loss.

Outputs include:

- `models/checkpoints/best_model.keras`.
- CSV training log.
- Loss curve.
- MAE curve.

## 7. Evaluation

```bash
cd src
python3 evaluate.py
```

The evaluator reports validation MSE, MAE and RMSE. These measure steering
prediction error, not end-to-end driving safety. A strong project evaluation
should report both offline model error and closed-loop CARLA outcomes.

## 8. Single-sample inference

```bash
cd src
python3 inference.py
```

The script selects a random validation sample, prints ground-truth and predicted
steering, and displays the image.

## 9. Runtime integration

`carla/controller.py` loads the checkpoint in inference-only mode. XLA/JIT is
disabled for runtime stability. The predicted steering is clamped, smoothed and
rate-limited before entering `SteeringFusion`.

CNN limitations:

- Performance depends on similarity between training and CARLA runtime images.
- A low offline loss does not guarantee stable closed-loop driving.
- The model does not understand route intent, obstacles or traffic rules.
- Pure pursuit and safety overrides remain essential deterministic anchors.

## 10. Recommended experiment table

For a report, compare at least:

| Controller | Route completion | Collisions | Mean lateral error | Steering smoothness |
|---|---:|---:|---:|---:|
| CNN only | | | | |
| Pure pursuit only | | | | |
| Vision + pure pursuit | | | | |
| Full fusion | | | | |

Run each controller on the same map, route, weather, traffic seed and target
speed. Repeat runs rather than reporting one successful video.
