# Experiment Report: F1 Mathematical Foundations & Grid Search

**Date**: February 15, 2026
**Status**: SUCCESS (F1 81.3% -> 99.6%)
**Phases Covered**: Phase T (Grid Search) & Phase C (SNR Optimization)

## 1. Abstract
This experiment systematically optimized the VSA hyperparameters (dimensionality, thresholding, assignments) to maximize the F1 score for clinical classification. We demonstrated that increasing dimensionality from 2048 to 4096 and replacing fixed thresholds with **Argmax** assignment improved F1 from **81.3%** to **99.6%**.

## 2. Methodology
We performed a grid search across:
- **Assignment Strategy**: Fixed Threshold vs. Adaptive Threshold vs. Argmax.
- **Dimensionality**: D=2048, 4096, 8192.
- **Weight Distribution**: Varying weights for Symptoms, Specialty, and Demographics.

## 3. Results

### 3.1 F1 Improvement
| Strategy | F1 | Precision | Recall | $\Delta$ |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** (Threshold, D=2048) | **81.3%** | 87.8% | 75.8% | — |
| **Adaptive Threshold** (D=2048) | **98.4%** | 96.9% | 100.0% | +17.1% |
| **Argmax + D=4096** | **99.6%** | **99.6%** | **99.5%** | **+18.2%** |

### 3.2 Optimal Weights (Grid Search)
The global optimum for multi-role classification was found at:
- **Symptoms**: 20% (Physiological Signal)
- **Specialty**: 70% (Contextual Filter)
- **Demographics**: 10% (Prior Probability)

## 4. Scientific Conclusion
1.  **Capacity vs. assignment**: The bottleneck for F1 was not VSA capacity (orthogonality), but the assignment strategy (fixed thresholds cause false positives).
2.  **Context is King**: Speciality context accounts for 70% of the predictive power in triage, acting as a massive dimensionality reduction filter.
3.  **Sweet Spot**: D=4096 is the optimal dimension for this scale of manifold (25-50 classes), balancing sparsity with computational cost.

## 5. Artifacts
- **Code**: `test_f1_improvement.jl`, `test_grid_search_triage.jl`
- **Data**: `f1_improvement.csv`
- **Report**: `f1_math_foundations.md`
