#!/usr/bin/env julia
# ═══════════════════════════════════════════════════════════════════════
# SDR SPARSITY SWEEP: Finding the Optimal Active Bit Combination
# ═══════════════════════════════════════════════════════════════════════
# 
# PURPOSE: Sweep different sparsity levels (k active bits) at D=10048
# and measure:
#   1. Expected Overlap (pairwise similarity of random SDR atoms)
#   2. False Positive Rate (probability of collision)
#   3. Capacity Bound (combinatorial C(D, k))
#   4. Storage Efficiency (bytes per atom at each k)
#
# OUTPUT: CSV file for paper figures + console summary
# ═══════════════════════════════════════════════════════════════════════

using Random
using Statistics

const D = 10048   # Our manifold dimension

# --- SDR Generation ---

"""Generate a random SDR atom: k active bits out of D total dimensions."""
function generate_sdr(d::Int, k::Int; rng=Random.default_rng())
    indices = sort(randperm(rng, d)[1:k])
    return Set(indices)
end

# --- Overlap Measurement ---

"""
Compute overlap between two SDR atoms.
Overlap = |A ∩ B| / k  (normalized by sparsity)
For truly random SDRs, expected overlap = k/D
"""
function sdr_overlap(a::Set{Int}, b::Set{Int}, k::Int)
    return length(intersect(a, b)) / k
end

# --- Combinatorial Capacity ---

"""
Compute log10 of C(D, k) using Stirling's approximation.
This is the number of distinct SDR atoms possible.
"""
function log10_capacity(d::Int, k::Int)
    # log10(C(D,k)) = [logfactorial(D) - logfactorial(k) - logfactorial(D-k)] / log(10)
    # Using sum of logs for numerical stability (no external deps)
    log_comb = sum(log(i) for i in (d-k+1):d) - sum(log(i) for i in 1:k)
    return log_comb / log(10)
end

# --- Main Sweep ---

function run_sparsity_sweep()
    println("═" ^ 70)
    println("SDR SPARSITY SWEEP — D = $D")
    println("═" ^ 70)
    println()

    # Sparsity levels to test (active bits)
    k_values = [25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 750, 1000]
    
    # Number of random SDR pairs to measure overlap
    n_pairs = 1000
    rng = MersenneTwister(42)  # Reproducible

    results = []

    println("  k (active bits) │ Sparsity % │ Expected Overlap │ Measured Overlap ± σ │ log₁₀(Capacity) │ Bytes/Atom │ Dense 1024-D")
    println("  ────────────────┼────────────┼──────────────────┼──────────────────────┼─────────────────┼────────────┼─────────────")

    for k in k_values
        # 1. Generate many random SDR pairs and measure overlap
        overlaps = Float64[]
        for _ in 1:n_pairs
            a = generate_sdr(D, k; rng=rng)
            b = generate_sdr(D, k; rng=rng)
            push!(overlaps, sdr_overlap(a, b, k))
        end

        measured_mean = mean(overlaps)
        measured_std  = std(overlaps)
        expected_overlap = k / D  # Theoretical expected overlap

        # 2. Combinatorial capacity
        cap = log10_capacity(D, k)

        # 3. Storage: k indices × 4 bytes (UInt32)
        sdr_bytes = k * 4
        dense_1024_bytes = 1024 * 4  # Comparison: dense Float32 at 1024-D

        # 4. Sparsity percentage
        sparsity_pct = (k / D) * 100

        push!(results, (
            k = k,
            sparsity_pct = sparsity_pct,
            expected_overlap = expected_overlap,
            measured_mean = measured_mean,
            measured_std = measured_std,
            log10_capacity = cap,
            sdr_bytes = sdr_bytes,
            dense_1024_bytes = dense_1024_bytes
        ))

        println("  $(lpad(k, 16)) │ $(lpad(round(sparsity_pct, digits=2), 10)) │ $(lpad(round(expected_overlap, digits=6), 16)) │ $(lpad(round(measured_mean, digits=6), 10)) ± $(lpad(round(measured_std, digits=4), 6)) │ $(lpad(round(cap, digits=1), 15)) │ $(lpad(sdr_bytes, 10)) │ $(lpad(dense_1024_bytes, 11))")
    end

    println()
    println("═" ^ 70)
    println("ANALYSIS")
    println("═" ^ 70)

    # Find the sweet spot: highest capacity with overlap < 0.05
    best = nothing
    for r in results
        if r.measured_mean < 0.05
            if best === nothing || r.log10_capacity > best.log10_capacity
                best = r
            end
        end
    end

    if best !== nothing
        println()
        println("  ★ OPTIMAL ACTIVE BIT COUNT: k = $(best.k)")
        println("    Sparsity:         $(round(best.sparsity_pct, digits=2))%")
        println("    Measured Overlap:  $(round(best.measured_mean, digits=6)) ± $(round(best.measured_std, digits=4))")
        println("    Capacity:         10^$(round(best.log10_capacity, digits=1)) distinct atoms")
        println("    Storage:          $(best.sdr_bytes) bytes/atom (vs $(best.dense_1024_bytes) bytes dense 1024-D)")
        println("    Compression:      $(round(best.dense_1024_bytes / best.sdr_bytes, digits=1))× smaller than dense")
    end

    # --- SNR Analysis: How many σ between signal and noise? ---
    println()
    println("═" ^ 70)
    println("SIGNAL-TO-NOISE RATIO (SDR)")
    println("═" ^ 70)
    println()

    # For each k, measure: similarity of SAME atom (signal=1.0) vs random pairs (noise)
    println("  k (active bits) │ Signal (self) │ Noise (random) │ SNR (σ)")
    println("  ────────────────┼───────────────┼────────────────┼────────")

    for r in results
        k = r.k
        noise_mean = r.measured_mean
        noise_std  = r.measured_std
        signal = 1.0  # Self-similarity is always 1.0 for SDR

        snr = noise_std > 0 ? (signal - noise_mean) / noise_std : Inf
        println("  $(lpad(k, 16)) │ $(lpad(signal, 13)) │ $(lpad(round(noise_mean, digits=4), 14)) │ $(lpad(round(snr, digits=2), 7))")
    end

    # --- Write CSV for paper ---
    csv_path = joinpath(@__DIR__, "data", "paper_assets", "sdr_sparsity_sweep.csv")
    mkpath(dirname(csv_path))
    
    open(csv_path, "w") do f
        println(f, "k,sparsity_pct,expected_overlap,measured_overlap,measured_std,log10_capacity,sdr_bytes,dense_1024_bytes")
        for r in results
            println(f, "$(r.k),$(round(r.sparsity_pct, digits=4)),$(round(r.expected_overlap, digits=6)),$(round(r.measured_mean, digits=6)),$(round(r.measured_std, digits=6)),$(round(r.log10_capacity, digits=2)),$(r.sdr_bytes),$(r.dense_1024_bytes)")
        end
    end
    println()
    println("  📄 CSV saved: $csv_path")
    println()

    return results
end

# --- Execute ---
results = run_sparsity_sweep()
