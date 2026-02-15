# Experiment Report: Forensic Triage & Common Atom Suppression

**Date**: February 15, 2026
**Status**: SUCCESS (92.0% Accuracy)
**Phases Covered**: Phase U (Forensic Decomposition) & Phase V (Common Atom Suppression)

## 1. Abstract
This experiment aimed to push VSA-based clinical triage accuracy from a baseline of 60-80% to >90% on a 25-condition high-burden manifold. The primary challenges were "block-encoding" noise in compound fields and "semantic clones" (clinically distinct but lexically identical conditions). By implementing **Forensic String Decomposition** and **Inverse Frequency (TF-IDF) Weighting**, we achieved a final accuracy of **92.0%**, demonstrating that VSA can handle high-fidelity clinical classification with O(1) complexity and zero training.

## 2. Methodology

### 2.1 Forensic String Decomposition (Phase U)
Standard VSA often encodes entire strings (e.g., `Specialty: "Cardiology, Internal Medicine"`) as single hashed vectors. This fails when a patient interacts with only one component (e.g., "Cardiology").

**Solution**:
We decomposed compound strings into atomic bundles before binding:
$$ \mathbf{V}_{Spec} = \mathbf{V}_{Cardio} \oplus \mathbf{V}_{InternalMed} $$

This ensures that a query vector containing *any* subset of the original string triggers a resonance, preserving the "Service Context" signal.

### 2.2 3-Tier Resonance Scoring
To resolve ambiguity between symptoms, we implemented a weighted scoring function based on clinical dominance:

$$ Score(c) = 0.4 \cdot Sim(Symp) + 0.4 \cdot \underbrace{(0.6 \cdot Sim(Spec) + 0.4 \cdot Sim(Tests))}_{\text{Context}} + 0.2 \cdot Severity $$

- **Tier 1 (Symptoms)**: The physiological signal.
- **Tier 2 (Context)**: Service location and diagnostics act as a filter.
- **Tier 3 (Severity)**: Prioritizes acute conditions in tie-breaking scenarios.

### 2.3 Common Atom Suppression (Phase V)
The "Semantic Clone" problem (e.g., *Typhoid* vs. *Other Typhoid*) persisted at 88% accuracy. These conditions share nearly all symptoms.

**Solution**:
We applied **Global Inverse Frequency (IDF)** weighting using ground truth frequencies from 4.6 million records (`medical_weights_runtime.json`).

$$ Weight(atom) = \log\left(\frac{N_{total}}{Freq(atom) + 1}\right) $$

- **Result**: Common atoms like "Fever" (Freq=100k) received near-zero weight.
- **Result**: Unique atoms like "Dark Urine" (Freq=Low) or specific test codes received high resonance boosts (up to 9.2x).

## 3. Results

### 3.1 Accuracy Progression
- **Baseline (Phase S)**: 80.0%
- **Forensic (Phase U)**: 88.0% (Resolved compound string misses)
- **TF-IDF (Phase V)**: **92.0%** (Resolved semantic clones)

### 3.2 Error Analysis (The Final 8%)
The remaining errors are "Semantic Clones" that share 100% of their clinical atoms even after suppression.
- **Miss**: *Other specified acute viral hepatitis*
- **Prediction**: *Acute hepatitis A*
- **Reason**: Both have identical high-weight markers ("Jaundice", "Dark Urine", "Hepatomegaly"). Separation requires numerical lab values (e.g., ALT > 1000), which are currently outside the VSA's symbolic scope.

## 4. Scientific Conclusion
1.  **Decomposition is Vital**: Holistic hashing is insufficient for multi-part clinical data; atomic decomposition is required for resonance.
2.  **Statistical Weighting Works in VSA**: TF-IDF is not just for search engines; it mathematically sharpens the resonance peaks in hyperdimensional space, improving Signal-to-Noise Ratio (SNR).
3.  **Holographic Triage is Viable**: We achieved >90% accuracy without neural networks, using interpretable algebraic operations.

## 5. Artifacts
- **Code**: `test_final_fidelity_triage.jl`
- **Data**: `medical_weights_runtime.json` (4.6M record frequency map)
- **Proof**: `forensic_vsa_proof.md`
