# ==============================================================================
# SCIENTIFIC PAPER PROOF (Phase K)
# Empirical Validation of the Holographic Clinical Manifold
# ==============================================================================

using Printf
using Dates
using Statistics

# 1. Load the Unified Suite
include("src/HolographicVSA.jl")
using .HolographicVSA

const DATA_DIR = joinpath(@__DIR__, "data", "real")
const RAM_DIM = 10048

function run_paper_proof()
    println("="^80)
    println("  VSA EVIDENCE SUITE — SCIENTIFIC PROOF GENERATION")
    println("  $(Dates.now())")
    println("="^80)
    println()

    # --- SECTION A: DATA LOADING ---
    println("─── SECTION A: DATALOADING (18K Records) ──────────")
    engine = VSAEngine(RAM_DIM)
    
    # We'll load the dx_treatment table for the majority of stats (13k records)
    dx_path = joinpath(DATA_DIR, "dx_treatment.csv")
    println("  Loading $dx_path...")
    
    t_load = @elapsed begin
        table, n = csv_to_table(engine.reg, dx_path; dim=RAM_DIM)
        engine.tables["dx"] = table
    end
    @printf("  ✓ Loaded %d records in %.2f s\n\n", n, t_load)
    
    # --- SECTION B: RESONANCE SEPARABILITY ---
    println("─── SECTION B: RESONANCE SEPARABILITY (Empirical SNR) ──")
    hits, noise = compute_separability(table, 50)
    
    ascii_hist(hits, 10, "Hits Distribution (Record vs Self)")
    ascii_hist(noise, 10, "Noise Distribution (Record vs Random Others)")
    
    # Statistical Summary
    mean_hit = mean(hits)
    std_hit = std(hits)
    mean_noise = mean(noise)
    std_noise = std(noise)
    
    # Signal-to-Noise Ratio (Empirical)
    # SNR = (mean_hit - mean_noise) / std_noise
    vsa_snr = (mean_hit - mean_noise) / std_noise
    
    @printf("\n  Empirical SNR Analysis:\n")
    @printf("    Mean Hit:       %.4f (±%.4f)\n", mean_hit, std_hit)
    @printf("    Mean Noise:     %.4f (±%.4f)\n", mean_noise, std_noise)
    @printf("    Effective SNR:  %.2f σ\n", vsa_snr)
    
    if vsa_snr > 10
        println("  ✓ Separability Proof: Hits and Noise are statistically distinct (>10σ).")
    end
    println()
    
    # --- SECTION C: LATENCY QUANTILE PROFILE ---
    println("─── SECTION C: LATENCY QUANTILE PROFILE (Nano-Latency) ─")
    q = bench_vsa_latency(table, 100)
    
    @printf("  Holographic Retrieval Latency (N=%d, D=%d):\n", n, RAM_DIM)
    @printf("    P50 (Median):   %.3f ms\n", q.p50)
    @printf("    P90:            %.3f ms\n", q.p90)
    @printf("    P99:            %.3f ms\n", q.p99)
    @printf("    Arithmetic Mean: %.3f ms\n", q.mean)
    
    if q.p99 < 50
        println("  ✓ Consistency Proof: Performance handles tail latency reliably.")
    end
    println()
    
    # --- SECTION E: BLIND PATTERN DISCOVERY ---
    println("─── SECTION E: BLIND PATTERN DISCOVERY (Zero-Cue) ──")
    println("  Identifying clinical 'Hubs' from 13,018 global records autonomously...")
    
    # We probe the 'Specialist Department' sector without cues
    # The system "hears" the strongest signals in the data sea
    # We probe clinical categories without cues
    # The system "hears" the strongest signals in the data sea
    println("  Scanning for Department Hubs...")
    found_depts = blind_manifold_mining(table, "cat_specialist_department"; top_k=5)
    
    @printf("  Top Department Hubs Identified:\n")
    for (i, hub) in enumerate(found_depts)
        @printf("    Rank %d: %-25s (Resonance: %.4f)\n", i, hub.label, hub.resonance)
    end
    
    println("\n  Scanning for Medicine Hubs...")
    found_meds = blind_manifold_mining(table, "cat_medicines"; top_k=5)
    
    @printf("  Top Medicine Hubs Identified:\n")
    for (i, hub) in enumerate(found_meds)
        @printf("    Rank %d: %-25s (Resonance: %.4f)\n", i, hub.label, hub.resonance)
    end
    
    if !isempty(found_depts) && found_depts[1].resonance > 0.02
        println("\n  ✓ Blind Identity Proof: Manifold identified real patterns with zero cues.")
    end
    println()
    
    # --- SECTION F: EXPORT ASSETS ---
    println("─── SECTION D: EXPORT ASSETS FOR PAPER ─────────────")
    
    # Export Latency Data
    export_to_csv("paper_latency_dist.csv", ["percentile", "latency_ms"], 
                  [[50, 90, 99], [q.p50, q.p90, q.p99]])
                  
    # Export SNR Summary
    export_to_csv("paper_snr_summary.csv", ["metric", "value"],
                  [["mean_hit", "mean_noise", "snr_sigma"], [mean_hit, mean_noise, vsa_snr]])

    println("\n" * "="^80)
    println("  SCIENTIFIC PROOF GENERATION COMPLETE")
    println("="^80)
end

run_paper_proof()
