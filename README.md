# Atomic Vector Symbolic Architecture (Atomic VSA)

> **Physics-Inspired Hyperdimensional Computing for Explainable Clinical AI**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Julia](https://img.shields.io/badge/Julia-1.9%2B-blue.svg)](https://julialang.org/)

## Abstract

Atomic VSA is a deterministic framework grounded in Hyperdimensional Computing (HDC) for clinical triage and explainable AI. The system employs **10,048-dimensional bipolar vectors** with holographic reduced representations, enabling semantic composition through algebraic binding and bundling operations.

### Key Results

| Metric | Result |
|--------|--------|
| **F1 Score** | 92.5% (25-category ICD-11 triage) |
| **Label Recall** | 91.9% (multi-label comorbidity) |
| **Inference Latency** | 11.97ms (p50, commodity CPU) |
| **Power Consumption** | 15W (edge deployment) |

## Paper

📄 **[The Atomic VSA: Physics-Inspired Hyperdimensional Computing for Explainable AI](papers/The%20Atomic%20VSA.pdf)**

*Muhammad Arshad, February 2026*

## Installation

```bash
git clone https://github.com/muhammadarshad/atomic-vsa.git
cd atomic-vsa

# Requires Julia 1.9+
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Quick Start

```julia
# Clinical triage demo
julia examples/healthcare_demo.jl

# SQL interface demo
julia examples/sql_demo.jl

# Benchmarks
julia examples/vectordb_demo.jl
```

## Repository Structure

```
atomic-vsa/
├── src/                    # Core implementation
│   ├── vsa_core.jl         # Atom types, Registry, Bind/Bundle/Similarity
│   ├── vsa_encoding.jl     # Thermometer, Categorical, Ordinal encoders
│   ├── vsa_ingestion.jl    # CSV → Molecule pipeline
│   ├── vsa_query.jl        # Exact match, Range, Similarity queries
│   ├── vsa_discovery.jl    # Anomaly detection, Clustering
│   ├── vsa_temporal.jl     # Temporal binding algebra
│   ├── vsa_simd.jl         # SIMD-accelerated operations
│   └── vsa_benchmarks.jl   # Performance validation
├── examples/               # Runnable demos
├── tests/                  # Test suite
├── data/                   # Sample datasets
└── papers/                 # Research paper
```

## Core Concepts

### Atomic Physics Metaphor

| Physics | Computing (AVSA) | Clinical Medicine |
|---------|------------------|-------------------|
| Atom | 10,048-dim vector | Semantic concept |
| Proton (+) | Positive evidence | Finding FOR diagnosis |
| Electron (−) | Negative evidence | Finding AGAINST diagnosis |
| Molecule | BIND(a ⊗ b) | Clinical fact pair |
| Superposition | BUNDLE(⊕) | Patient record |

### Key Operations

```julia
# BIND: Create relational structure
molecule = bind(atom_field, atom_value)  # HeartRate ⊗ 115bpm

# BUNDLE: Aggregate into superposition
patient = bundle([mol1, mol2, mol3])     # Complete patient record

# SIMILARITY: Classification via cosine
diagnosis = argmax(similarity(patient, prototypes))
```

## Reproducibility

All experiments from the paper can be reproduced:

```julia
# Full benchmark suite
julia tests/test_high_fidelity_triage.jl

# Comorbidity detection
julia tests/test_comorbidity.jl
```

## System Requirements

- **Julia**: 1.9 or higher
- **RAM**: 4GB minimum (16GB recommended)
- **CPU**: Any x86-64 with SSE4.2

## Citation

```bibtex
@article{arshad2026atomicvsa,
  title={Atomic Vector Symbolic Architecture: Physics-Inspired 
         Hyperdimensional Computing for Explainable AI},
  author={Arshad, Muhammad},
  journal={arXiv preprint},
  year={2026}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

The author thanks the HDC research community, particularly Pentti Kanerva and Ross Gayler, for foundational work on vector symbolic architectures.

## Contact

- **Author**: Muhammad Arshad
- **Email**: marshad.dev@gmail.com

---

*Atomic VSA: Deterministic, Interpretable, Efficient.*
