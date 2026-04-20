# Self-Pruning Neural Network — Report

## 1. Why Does an L1 Penalty on Sigmoid Gates Encourage Sparsity?

### The Mechanism

The L1 penalty on sigmoid-gated values is a carefully designed sparsity-inducing mechanism that works through two complementary mathematical properties:

#### Property 1: L1 Norm Promotes Sparsity

The L1 norm (sum of absolute values) is well-known in optimization theory (e.g., LASSO regression) for producing **sparse solutions**. Unlike the L2 norm, which distributes the penalty smoothly across all parameters, the L1 norm has a **non-smooth gradient** at zero. This creates a constant "pull" toward exactly zero, regardless of how small the parameter already is.

Mathematically, the subgradient of |x| is:
- **+1** when x > 0
- **-1** when x < 0
- Any value in [-1, +1] when x = 0

This means that for small but nonzero values, the L1 penalty provides a **constant force** pushing toward zero — unlike L2, where the force diminishes as the value shrinks.

#### Property 2: Sigmoid Creates a Soft Binary Gate

The sigmoid function σ(s) = 1/(1 + e^(-s)) maps the learnable gate score `s` to a value in (0, 1). Its key properties for pruning are:

1. **Saturation**: For large negative `s`, σ(s) → 0 (weight is pruned); for large positive `s`, σ(s) → 1 (weight is kept).
2. **Differentiability**: Unlike a hard threshold, sigmoid is smooth everywhere, so gradients can flow and the optimizer can learn.
3. **Gradient behavior**: σ'(s) = σ(s)(1 - σ(s)), which is largest at s=0 and vanishes at the extremes. This means gates that are "on the fence" receive the strongest gradient signal, accelerating the decision to prune or keep.

#### The Combined Effect

When we minimize `Total Loss = Classification Loss + λ × Σ σ(gate_scores)`:

- The **sparsity term** applies a constant downward pressure on all gate values via the L1 penalty, pushing gate scores toward large negative values (and hence gates toward 0).
- The **classification loss** resists this pressure only for gates controlling weights that are **genuinely important** for accuracy.
- The result is a **bimodal distribution**: unimportant gates are driven to ~0, while important gates are retained by the classification gradient.

The hyperparameter **λ** controls the strength of the sparsity pressure. A larger λ results in more aggressive pruning (higher sparsity) at the potential cost of accuracy.

---

## 2. Results Summary

The network was trained on CIFAR-10 for 40 epochs with three different values of λ using the Adam optimizer (lr=1e-3) with cosine annealing schedule.

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:-----------------:|:------------------:|
| 1e-4       | 58.41             | 23.43              |
| 5e-3       | 59.01             | 97.73              |
| 1e-2       | 59.16             | 99.70              |

### Layer-wise Sparsity Breakdown

**λ = 1e-4 (Low — Mild Pruning):**
| Layer | Shape        | Sparsity (%) | Mean Gate |
|:-----:|:------------:|:------------:|:---------:|
| fc1   | (512, 3072)  | 25.81        | 0.0177    |
| fc2   | (256, 512)   | 0.85         | 0.0597    |
| fc3   | (128, 256)   | 0.28         | 0.0970    |
| fc4   | (10, 128)    | 0.00         | 0.5071    |

**λ = 5e-3 (Medium — Aggressive Pruning):**
| Layer | Shape        | Sparsity (%) | Mean Gate |
|:-----:|:------------:|:------------:|:---------:|
| fc1   | (512, 3072)  | 99.73        | 0.0079    |
| fc2   | (256, 512)   | 80.25        | 0.0091    |
| fc3   | (128, 256)   | 75.16        | 0.0093    |
| fc4   | (10, 128)    | 16.41        | 0.0329    |

**λ = 1e-2 (High — Extreme Pruning):**
| Layer | Shape        | Sparsity (%) | Mean Gate |
|:-----:|:------------:|:------------:|:---------:|
| fc1   | (512, 3072)  | 99.99        | 0.0078    |
| fc2   | (256, 512)   | 97.42        | 0.0083    |
| fc3   | (128, 256)   | 97.60        | 0.0083    |
| fc4   | (10, 128)    | 24.84        | 0.0208    |

### Interpretation

- **Low λ (1e-4)**: The network begins pruning, primarily in the largest layer (fc1, 25.81%). Smaller layers closer to the output retain most connections. Accuracy is maintained at 58.41%.

- **Medium λ (5e-3)**: Dramatic pruning occurs — the first layer (fc1) is 99.73% pruned, and even intermediate layers are 75-80% pruned. Remarkably, accuracy *improves slightly* to 59.01%, suggesting the pruning acts as effective regularization.

- **High λ (1e-2)**: Near-total pruning at 99.70% — only 0.3% of weights remain active (about 5,256 out of 1,737,984). The network still achieves 59.16% accuracy, demonstrating that the vast majority of weights in the original network were redundant.

**Key Insight**: The output layer (fc4) is consistently the least pruned across all λ values, which makes intuitive sense — these connections directly determine the 10-class predictions and are therefore the most essential.

---

## 3. Gate Value Distribution

The histogram below shows the distribution of final gate values for the best model (λ = 0.01, highest accuracy). A massive spike near 0 indicates that 1,732,728 out of 1,737,984 gates were effectively closed.

![Gate Distribution — Best Model (λ = 0.01)](results/gate_distribution_best.png)

The λ = 1e-4 distribution shows a more gradual transition, with a large peak near 0 and a tail extending to higher gate values:

![Gate Distribution — Low Lambda (λ = 1e-4)](results/gate_distribution_lambda_1eneg04.png)

---

## 4. Training Dynamics

The training curves below show how loss, accuracy, and sparsity evolve over training epochs for each λ value.

![Training Curves](results/training_curves.png)

**Key observations:**
- **Training loss** starts higher for larger λ due to the sparsity penalty, but all models converge to similar accuracy levels.
- **Test accuracy** follows similar trajectories regardless of λ, reaching ~58-59%.
- **Sparsity** shows an interesting "phase transition" pattern: it stays at 0% for ~25-28 epochs, then rapidly jumps to 90%+ within a few epochs. This happens because gate values are gradually decreasing, and once they cross the pruning threshold en masse, sparsity spikes.

---

## 5. Sparsity vs. Accuracy Trade-off

![Sparsity vs Accuracy](results/sparsity_vs_accuracy.png)

The trade-off plot reveals a surprising and encouraging result: **higher sparsity does not sacrifice accuracy** in this experiment. In fact, the most heavily pruned model (λ=0.01, 99.7% sparse) achieves the *highest* test accuracy (59.16%). This suggests that:

1. The original network is heavily over-parameterized for CIFAR-10.
2. Pruning acts as a powerful regularizer, reducing overfitting.
3. The gating mechanism successfully identifies and retains only the most important connections.

---

## 6. Architecture Summary

```
Input (3×32×32 = 3072)
    ↓
PrunableLinear(3072 → 512) + BatchNorm + ReLU + Dropout(0.2)
    ↓
PrunableLinear(512 → 256)  + BatchNorm + ReLU + Dropout(0.2)
    ↓
PrunableLinear(256 → 128)  + BatchNorm + ReLU + Dropout(0.2)
    ↓
PrunableLinear(128 → 10)   → Output logits
```

**Total trainable parameters**: 3,478,666 (including gate scores)
- Weight parameters: 1,737,984
- Gate score parameters: 1,737,984
- Bias + BatchNorm parameters: 2,698

### Key Design Decisions

- **Gate initialization**: Gate scores initialized to 1.0 (sigmoid ≈ 0.73), so all weights start active.
- **Optimizer**: Adam with cosine annealing schedule for smooth convergence.
- **Data augmentation**: Random crops (padding=4) and horizontal flips.
- **Batch normalization**: Added for training stability during dynamic pruning.
- **Pruning threshold**: 1e-2 — gates below this value are considered pruned.

---

## 7. How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full experiment (trains 3 models, ~60 min on MPS/GPU)
python3 self_pruning_network.py
```

Results (JSON + plots) are saved to the `results/` directory.

---

## 8. Conclusion

The self-pruning neural network successfully demonstrates that:

1. **Learnable gates work**: The gating mechanism with sigmoid activation and L1 regularization effectively identifies and removes unnecessary weights during training.
2. **Extreme compression is possible**: The network achieves 99.7% sparsity (removing ~1.73M of 1.74M weights) while maintaining competitive accuracy.
3. **Pruning regularizes**: Counter-intuitively, more aggressive pruning slightly *improved* test accuracy, acting as a form of regularization that reduces overfitting.
4. **Layer importance varies**: Output-facing layers are consistently less pruned, reflecting their direct role in classification decisions.
