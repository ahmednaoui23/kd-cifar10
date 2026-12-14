# Knowledge Distillation on CIFAR-10

Compressing a ResNet18 teacher into a CNN **118x smaller**, using soft targets in PyTorch.

## Results

| Model | Parameters | Test accuracy |
|---|---|---|
| Teacher (ResNet18) | 11,173,962 | 92.29% |
| Student, labels only | 94,762 | 78.85% |
| **Student, distilled** | **94,762** | **82.13%** |

Distillation adds **+3.28 points** to the same student, closing about 24% of the gap to the teacher.

<p align="center">
  <img src="assets/accuracy.png" alt="Test accuracy per epoch" width="700">
</p>

## Method

The student learns from two signals:

`loss = alpha * T^2 * KL(teacher || student at temperature T) + (1 - alpha) * CrossEntropy(student, labels)`

The teacher's softened probabilities show how similar the classes look to it, which a one-hot label does not.

| Setting | Value |
|---|---|
| Temperature `T` / weight `alpha` | 4.0 / 0.7 |
| Epochs | 15 for every model |
| Optimizer | SGD, momentum 0.9, Nesterov, weight decay 5e-4 |
| Schedule | One-cycle (max LR: teacher 0.1, student 0.05) |
| Augmentation | Random crop, horizontal flip |
| Precision | Mixed (float16) on a Colab T4 GPU |

## Usage

```bash
pip install -r requirements.txt

python train.py teacher     # must run first
python train.py student     # baseline
python train.py distill     # --temperature 4 --alpha 0.7
```

CIFAR-10 is downloaded automatically on the first run.

## Project structure

```
src/
  data.py       loaders and augmentation
  models.py     teacher and student
  losses.py     distillation loss
  engine.py     training and evaluation
train.py        command-line entry point
notebooks/      original Colab experiment
results/        measured accuracies
assets/         figures
```

## Limitations

- One run with one seed, so the variance of the gain is unknown.
- `T` and `alpha` were not tuned.
- No separate validation set; the reported figure is the final-epoch test accuracy.
- The figures come from the Colab notebook. Re-running the scripts may give slightly different numbers.

## Next steps

- Sweep `T` and `alpha`
- Repeat over several seeds
- Compare latency and model size, then try quantization

## Reference

Hinton, Vinyals, Dean. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015.
