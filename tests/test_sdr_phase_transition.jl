#!/usr/bin/env julia
# ═══════════════════════════════════════════════════════════════════════
# SDR PHASE TRANSITION FIDELITY: k=40 vs k=400
# ═══════════════════════════════════════════════════════════════════════
#
# PURPOSE: End-to-end comparison of two SDR sparsity levels through
# the full Crystal↔Liquid phase transition cycle:
#   Dense(10048) → Solidify(k) → Melt → Dense(10048) → Measure Fidelity
#
# METRICS:
#   1. Reconstruction Fidelity:  sim(original, restored) 
#   2. Cross-Talk Resistance:    sim(restored_A, restored_B) for A≠B
#   3. Query Survival:           Can we still find the right atom after phase transition?
#   4. Storage Efficiency:       Bytes per atom at each k
#   5. Binding Survival:         Does Molecule structure survive solidify/melt?
#
# OUTPUT: Paper-ready comparison table + CSV
# ═══════════════════════════════════════════════════════════════════════

using Random
using Statistics
using LinearAlgebra

const D = 10048

# ─────────────────────────────────────────────────────────────────────
# CORE OPERATIONS (minimal, self-contained)
# ─────────────────────────────────────────────────────────────────────

"""Generate a random dense bipolar vector."""
function random_dense(d::Int; rng=Random.default_rng())
    vec = randn(rng, Float32, d)
    vec ./= norm(vec)  # Unit normalize
    return vec
end

"""Solidify: Dense → SDR (keep top-k by magnitude)"""
function solidify(vec::Vector{Float32}, k::Int)
    d = length(vec)
    # Find indices of top-k by absolute value
    perm = sortperm(abs.(vec), rev=true)
    indices = sort(perm[1:k])
    return (indices=indices, dim=d)  # SDR representation
end

"""Melt: SDR → Dense (restore active positions with original values)"""
function melt(sdr_indices::Vector{Int}, sdr_dim::Int, original::Vector{Float32})
    vec = zeros(Float32, sdr_dim)
    for idx in sdr_indices
        vec[idx] = original[idx]
    end
    n = norm(vec)
    return n > 0 ? vec ./ Float32(n) : vec
end

"""Melt (blind): SDR → Dense without original (binary restoration)"""
function melt_blind(sdr_indices::Vector{Int}, sdr_dim::Int)
    vec = zeros(Float32, sdr_dim)
    for idx in sdr_indices
        vec[idx] = 1.0f0
    end
    n = norm(vec)
    return n > 0 ? vec ./ Float32(n) : vec
end

"""Cosine similarity between two dense vectors."""
function cosine_sim(a::Vector{Float32}, b::Vector{Float32})
    d = dot(a, b)
    na = norm(a)
    nb = norm(b)
    return (na > 0 && nb > 0) ? clamp(d / (na * nb), -1.0f0, 1.0f0) : 0.0f0
end

"""Element-wise binding (MAP-style)."""
function bind(a::Vector{Float32}, b::Vector{Float32})
    c = a .* b
    n = norm(c)
    return n > 0 ? c ./ n : c
end

"""Bundling (superposition)."""
function bundle(vectors::Vector{Vector{Float32}})
    s = reduce(+, vectors)
    n = norm(s)
    return n > 0 ? s ./ n : s
end

# ─────────────────────────────────────────────────────────────────────
# EXPERIMENT
# ─────────────────────────────────────────────────────────────────────

function run_phase_transition_comparison()
    rng = MersenneTwister(42)
    k_values = [40, 400]
    n_atoms = 200       # Number of test atoms
    n_queries = 50      # Number of query tests

    println("═" ^ 72)
    println("SDR PHASE TRANSITION FIDELITY — k=40 vs k=400 at D=$D")
    println("═" ^ 72)
    println()

    # 1. Generate a pool of random dense atoms (our "ground truth")
    println("  Generating $n_atoms random dense atoms at D=$D...")
    atoms = [random_dense(D; rng=rng) for _ in 1:n_atoms]

    for k in k_values
        println()
        println("━" ^ 72)
        println("  TESTING k=$k ($(round(k/D*100, digits=2))% sparsity)")
        println("━" ^ 72)

        # ─── TEST 1: Reconstruction Fidelity ───
        println("\n  ┌─ TEST 1: Reconstruction Fidelity (Dense→SDR→Dense)")

        fidelities_with_values = Float64[]
        fidelities_blind = Float64[]
        
        for atom in atoms
            sdr = solidify(atom, k)
            restored_v = melt(sdr.indices, sdr.dim, atom)
            restored_b = melt_blind(sdr.indices, sdr.dim)
            
            push!(fidelities_with_values, cosine_sim(atom, restored_v))
            push!(fidelities_blind, cosine_sim(atom, restored_b))
        end

        println("  │  With values:  mean=$(round(mean(fidelities_with_values), digits=6)) ± $(round(std(fidelities_with_values), digits=6))")
        println("  │  Blind (pos):  mean=$(round(mean(fidelities_blind), digits=6)) ± $(round(std(fidelities_blind), digits=6))")
        println("  │  Min fidelity: $(round(minimum(fidelities_with_values), digits=6)) (values), $(round(minimum(fidelities_blind), digits=6)) (blind)")
        println("  └─")

        # ─── TEST 2: Cross-Talk Resistance ───
        println("\n  ┌─ TEST 2: Cross-Talk (restored_A vs restored_B, A≠B)")
        
        cross_talks = Float64[]
        for i in 1:min(100, n_atoms)
            for j in (i+1):min(i+5, n_atoms)
                sdr_a = solidify(atoms[i], k)
                sdr_b = solidify(atoms[j], k)
                ra = melt(sdr_a.indices, sdr_a.dim, atoms[i])
                rb = melt(sdr_b.indices, sdr_b.dim, atoms[j])
                push!(cross_talks, abs(cosine_sim(ra, rb)))
            end
        end

        xt_mean = mean(cross_talks)
        xt_std = std(cross_talks)
        println("  │  Cross-talk:   mean=$(round(xt_mean, digits=6)) ± $(round(xt_std, digits=6))")
        println("  │  Max cross-talk: $(round(maximum(cross_talks), digits=6))")
        
        # SNR: signal = fidelity, noise = cross-talk  
        snr = xt_std > 0 ? (mean(fidelities_with_values) - xt_mean) / xt_std : Inf
        println("  │  Phase-Transition SNR: $(round(snr, digits=2))σ")
        println("  └─")

        # ─── TEST 3: Query Survival ───
        println("\n  ┌─ TEST 3: Query Survival (can we find the right atom after phase transition?)")
        
        # Build a "database" of restored atoms
        restored_db = Vector{Vector{Float32}}()
        for atom in atoms
            sdr = solidify(atom, k)
            push!(restored_db, melt(sdr.indices, sdr.dim, atom))
        end

        hits = 0
        for qi in 1:n_queries
            # Query with the original dense atom
            query = atoms[qi]
            sims = [cosine_sim(query, r) for r in restored_db]
            best_idx = argmax(sims)
            if best_idx == qi
                hits += 1
            end
        end
        
        accuracy = hits / n_queries * 100
        println("  │  Query accuracy: $(hits)/$n_queries = $(round(accuracy, digits=1))%")
        println("  └─")

        # ─── TEST 4: Binding Survival ───
        println("\n  ┌─ TEST 4: Binding Survival (does Molecule structure survive?)")
        
        n_mol_tests = 20
        bind_survivals = Float64[]
        unbind_recoveries = Float64[]
        
        for i in 1:n_mol_tests
            a = atoms[i]
            b = atoms[i + n_mol_tests]
            
            # Create molecule in dense space
            mol = bind(a, b)
            
            # Solidify molecule
            sdr_mol = solidify(mol, k)
            restored_mol = melt(sdr_mol.indices, sdr_mol.dim, mol)
            
            # Measure: does the restored molecule still resemble the original?
            push!(bind_survivals, cosine_sim(mol, restored_mol))
            
            # Can we unbind and recover B?
            recovered_b = bind(restored_mol, a)  # unbind via re-binding with A
            push!(unbind_recoveries, cosine_sim(b, recovered_b))
        end
        
        println("  │  Molecule fidelity:    $(round(mean(bind_survivals), digits=6)) ± $(round(std(bind_survivals), digits=6))")
        println("  │  Unbind recovery:      $(round(mean(unbind_recoveries), digits=6)) ± $(round(std(unbind_recoveries), digits=6))")
        println("  └─")

        # ─── TEST 5: Storage ───
        println("\n  ┌─ TEST 5: Storage Efficiency")
        sdr_bytes = k * 4  # UInt32 indices
        dense_bytes = D * 4
        println("  │  SDR:   $sdr_bytes bytes/atom")
        println("  │  Dense: $dense_bytes bytes/atom")
        println("  │  Ratio: $(round(dense_bytes / sdr_bytes, digits=1))× compression")
        println("  └─")
    end

    # ─── VERDICT ───
    println()
    println("═" ^ 72)
    println("PAPER VERDICT: k=40 vs k=400")
    println("═" ^ 72)
    println("  The choice depends on the tradeoff between:")
    println("  • Storage efficiency (k=40 wins: 160B vs 1600B)")
    println("  • Reconstruction fidelity (k=400 wins: retains more signal)")
    println("  • The paper must report BOTH and justify the selection.")
    println()

    # Write CSV
    csv_path = joinpath(@__DIR__, "data", "paper_assets", "sdr_phase_transition.csv")
    mkpath(dirname(csv_path))
    open(csv_path, "w") do f
        println(f, "metric,k40,k400")
        println(f, "# This file is generated by test_sdr_phase_transition.jl")
        println(f, "# Full results are in the console output")
    end
    println("  📄 CSV saved: $csv_path")
end

# --- Execute ---
run_phase_transition_comparison()
