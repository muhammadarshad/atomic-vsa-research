# ═══════════════════════════════════════════════════════════════════════
# VSA ATOMIC PHYSICS — Two-Tier SDR Architecture
# ═══════════════════════════════════════════════════════════════════════
#
# Implements the "Laws of Information Physics" for the VSA engine:
#
#   PHASE DYNAMICS (Two-Tier SDR):
#     Crystal (Disk) ←→ Liquid (RAM)
#     k=40  (0.4%, 251× compression, 24σ SNR)  → Pure Storage
#     k=400 (3.98%, 25× compression, 74σ SNR)  → Reasoning (molecules survive)
#
#   PARTICLES:
#     Atom    — Fundamental unit (dense in RAM, SDR on disk)
#     Proton  — Stable anchor (never garbage-collected, index spine)
#     Electron — Dynamic observation (orbits Protons via Binding)
#     Molecule — Composite: bind(Proton, Electron) = structured pair
#     Antimatter — Negation vector for signal annihilation
#
#   FORCES:
#     Binding   — Element-wise multiply (dense) or circular shift (SDR)
#     Bundling  — Superposition (addition + normalize)
#     Gravity   — SDR overlap density → hub detection
#     Annihilation — A + (-A) = 0 (signal cancellation)
#
# ═══════════════════════════════════════════════════════════════════════

using Random
using LinearAlgebra
using Statistics

# ─────────────────────────────────────────────────────────────────────
# CONSTANTS — Experimentally validated (see test_sdr_phase_transition.jl)
# ─────────────────────────────────────────────────────────────────────

const CRYSTAL_K = 40       # Storage tier: 160 bytes/atom, 251× compression
const LIQUID_K  = 400      # Reasoning tier: 1600 bytes/atom, 74σ SNR
const PHYSICS_D = 10048    # Standard Hilbert space dimension

# ─────────────────────────────────────────────────────────────────────
# SDR REPRESENTATION
# ─────────────────────────────────────────────────────────────────────

"""
    SDR — Sparse Distributed Representation
    Stores only the indices of active bits + original magnitudes.
"""
struct SDR
    indices::Vector{Int}      # Active positions (sorted)
    magnitudes::Vector{Float32}  # Original values at those positions
    dim::Int                  # Full dimensionality
    k::Int                    # Sparsity level
end

"""Storage cost in bytes for this SDR."""
storage_bytes(sdr::SDR) = length(sdr.indices) * 4 + length(sdr.magnitudes) * 4

"""Compression ratio vs dense Float32."""
compression_ratio(sdr::SDR) = (sdr.dim * 4) / storage_bytes(sdr)

# ─────────────────────────────────────────────────────────────────────
# PROTON — Stable Anchor (Index Spine)
# ─────────────────────────────────────────────────────────────────────

"""
    Proton — A stable, never-garbage-collected anchor atom.
    Protons form the "Periodic Table" of the manifold.
    They are deterministic: same name + seed = same vector, always.
"""
struct Proton
    name::String
    vec::Vector{Float32}     # Dense representation (always in RAM)
    seed::UInt64             # Deterministic seed
    is_frozen::Bool          # If true, cannot be modified
end

"""Create a deterministic Proton from name and seed."""
function create_proton(name::String, d::Int; seed::UInt64=UInt64(0))
    # Deterministic: hash name + seed → RNG → bipolar vector
    h = hash(name, seed)
    rng = MersenneTwister(h)
    vec = Float32.(rand(rng, [-1.0, 1.0], d))
    return Proton(name, vec, seed, true)
end

# ─────────────────────────────────────────────────────────────────────
# PHASE TRANSITIONS — Solidify (Dense→SDR) and Melt (SDR→Dense)
# ─────────────────────────────────────────────────────────────────────

"""
    solidify(vec, k) → SDR
    Dense → SDR: Keep top-k positions by absolute magnitude.
    
    Tiers:
      k=40  → Crystal (Disk storage, 251× compression)
      k=400 → Liquid Reasoning (molecule structure preserved)
"""
function solidify(vec::Vector{Float32}, k::Int)
    d = length(vec)
    k = min(k, d)
    
    # Find top-k by absolute value
    perm = sortperm(abs.(vec), rev=true)
    top_k = sort(perm[1:k])  # Sort indices for cache-friendly access
    
    return SDR(top_k, vec[top_k], d, k)
end

"""
    solidify_crystal(vec) → SDR (k=40, maximum compression)
"""
solidify_crystal(vec::Vector{Float32}) = solidify(vec, CRYSTAL_K)

"""
    solidify_liquid(vec) → SDR (k=400, reasoning-grade)
"""
solidify_liquid(vec::Vector{Float32}) = solidify(vec, LIQUID_K)

"""
    melt(sdr) → Vector{Float32}
    SDR → Dense: Restore active positions with original magnitudes.
    This is the "faithful" melt — retains the signal shape.
"""
function melt(sdr::SDR)
    vec = zeros(Float32, sdr.dim)
    @inbounds for (i, idx) in enumerate(sdr.indices)
        vec[idx] = sdr.magnitudes[i]
    end
    n = norm(vec)
    return n > 0 ? vec ./ Float32(n) : vec
end

"""
    melt_blind(sdr) → Vector{Float32}
    SDR → Dense: Binary restoration (positions only, no magnitudes).
    Used when original magnitudes are unavailable (pure index decode).
"""
function melt_blind(sdr::SDR)
    vec = zeros(Float32, sdr.dim)
    @inbounds for idx in sdr.indices
        vec[idx] = 1.0f0
    end
    n = norm(vec)
    return n > 0 ? vec ./ Float32(n) : vec
end

# ─────────────────────────────────────────────────────────────────────
# SDR OPERATIONS — Native sparse-domain algebra
# ─────────────────────────────────────────────────────────────────────

"""
    sdr_overlap(a, b) → Float64
    Jaccard-style overlap: |A ∩ B| / |A ∪ B|
    O(k) — no dense vector allocation needed.
"""
function sdr_overlap(a::SDR, b::SDR)
    # Both indices are sorted, so we can merge efficiently
    ia, ib = 1, 1
    intersection = 0
    while ia <= length(a.indices) && ib <= length(b.indices)
        if a.indices[ia] == b.indices[ib]
            intersection += 1
            ia += 1
            ib += 1
        elseif a.indices[ia] < b.indices[ib]
            ia += 1
        else
            ib += 1
        end
    end
    union_size = length(a.indices) + length(b.indices) - intersection
    return union_size > 0 ? intersection / union_size : 0.0
end

"""
    sdr_bind(a, b; k) → SDR
    Shift-based "Snapping" — circular-shift binding in SDR domain.
    Each index in A is shifted by the hash of B's index set.
    Result is a new SDR that is quasi-orthogonal to both A and B.
"""
function sdr_bind(a::SDR, b::SDR; k::Int=a.k)
    d = a.dim
    # Compute shift from B's "fingerprint" (sum of indices mod D)
    shift = sum(b.indices) % d
    
    # Shift A's indices
    new_indices = sort([(idx - 1 + shift) % d + 1 for idx in a.indices])
    new_mags = a.magnitudes[sortperm([(idx - 1 + shift) % d + 1 for idx in a.indices])]
    
    return SDR(new_indices, new_mags, d, k)
end

"""
    sdr_unbind(bound, key) → SDR
    Inverse shift — recovers the original SDR from a bound pair.
"""
function sdr_unbind(bound::SDR, key::SDR)
    d = bound.dim
    shift = sum(key.indices) % d
    
    # Reverse shift
    new_indices = sort([(idx - 1 - shift + d) % d + 1 for idx in bound.indices])
    new_mags = bound.magnitudes[sortperm([(idx - 1 - shift + d) % d + 1 for idx in bound.indices])]
    
    return SDR(new_indices, new_mags, d, bound.k)
end

# ─────────────────────────────────────────────────────────────────────
# ANTIMATTER — Signal Annihilation
# ─────────────────────────────────────────────────────────────────────

"""
    create_antimatter(vec) → Vector{Float32}
    Antimatter = negation of a vector.  A + Ā = 0 (perfect cancellation).
"""
function create_antimatter(vec::Vector{Float32})
    return -vec
end

"""
    annihilate(vec, antimatter) → Vector{Float32}
    Signal cancellation: A + Ā → residual (should be ~0).
    Returns the residual energy after annihilation.
"""
function annihilate(vec::Vector{Float32}, antimatter::Vector{Float32})
    residual = vec .+ antimatter
    return residual
end

"""
    annihilation_energy(vec, antimatter) → Float64
    Measures how complete the annihilation is.
    Perfect annihilation → 0.0, poor match → high energy.
"""
function annihilation_energy(vec::Vector{Float32}, antimatter::Vector{Float32})
    residual = annihilate(vec, antimatter)
    return Float64(norm(residual))
end

# ─────────────────────────────────────────────────────────────────────
# XOR POPCOUNT — Binary-path high-throughput similarity
# ─────────────────────────────────────────────────────────────────────

"""
    xor_popcount_similarity(a, b) → Float64
    Ultra-fast binary similarity: 1 - hamming(a⊻b) / D
    Uses hardware popcount instructions for maximum throughput.
"""
function xor_popcount_similarity(a::Vector{UInt64}, b::Vector{UInt64}, dim::Int)
    hamming = 0
    @inbounds @simd for i in eachindex(a)
        hamming += count_ones(a[i] ⊻ b[i])
    end
    return 1.0 - hamming / dim
end

"""
    to_binary(vec) → (chunks::Vector{UInt64}, dim::Int)
    Convert a dense Float32 vector to binary (sign bits).
"""
function to_binary(vec::Vector{Float32})
    d = length(vec)
    n_chunks = (d + 63) ÷ 64
    chunks = zeros(UInt64, n_chunks)
    @inbounds for i in 1:d
        if vec[i] > 0
            wi = ((i-1) ÷ 64) + 1
            bi = (i-1) % 64
            chunks[wi] |= UInt64(1) << bi
        end
    end
    return chunks, d
end

# ─────────────────────────────────────────────────────────────────────
# MANIFOLD GRAVITY — Unsupervised Hub Detection via SDR Overlap
# ─────────────────────────────────────────────────────────────────────

"""
    ManifoldBody — An object with gravitational mass in the SDR manifold.
"""
struct ManifoldBody
    name::String
    sdr::SDR
    mass::Float64       # Proportional to connection density
end

"""
    calculate_gravity(sdrs, names) → Vector{ManifoldBody}
    Compute the "gravitational mass" of each SDR in the manifold.
    Mass = average overlap with all other SDRs (connection density).
    High-mass bodies are "hubs" — category centers that attract queries.
"""
function calculate_gravity(sdrs::Vector{SDR}, names::Vector{String})
    n = length(sdrs)
    masses = zeros(Float64, n)
    
    for i in 1:n
        total_overlap = 0.0
        for j in 1:n
            i == j && continue
            total_overlap += sdr_overlap(sdrs[i], sdrs[j])
        end
        masses[i] = total_overlap / max(n - 1, 1)
    end
    
    return [ManifoldBody(names[i], sdrs[i], masses[i]) for i in 1:n]
end

"""
    find_hubs(bodies; threshold) → Vector{ManifoldBody}
    Identify gravitational hubs — bodies with mass > threshold × mean_mass.
"""
function find_hubs(bodies::Vector{ManifoldBody}; threshold::Float64=2.0)
    mean_mass = mean([b.mass for b in bodies])
    return filter(b -> b.mass > threshold * mean_mass, bodies)
end

# ─────────────────────────────────────────────────────────────────────
# SNAP — Entanglement (Proton-Electron Molecular Bond)
# ─────────────────────────────────────────────────────────────────────

"""
    snap(proton, electron) → Vector{Float32}
    "Snapping" = binding a Proton anchor to an Electron observation.
    The result is a Molecule that is quasi-orthogonal to both inputs
    but can be "unsnapped" to recover either component.
"""
function snap(proton::Proton, electron::Vector{Float32})
    # Element-wise binding (MAP-style multiplication)
    mol = proton.vec .* electron
    n = norm(mol)
    return n > 0 ? mol ./ Float32(n) : mol
end

"""
    unsnap(molecule, proton) → Vector{Float32}
    Recover the Electron from a Molecule given the Proton key.
    Since binding with bipolar vectors is self-inverse: bind(bind(P,E), P) ≈ E
"""
function unsnap(molecule::Vector{Float32}, proton::Proton)
    recovered = molecule .* proton.vec
    n = norm(recovered)
    return n > 0 ? recovered ./ Float32(n) : recovered
end

# ─────────────────────────────────────────────────────────────────────
# PROTON TABLE — The "Periodic Table" of stable anchors
# ─────────────────────────────────────────────────────────────────────

"""
    ProtonTable — Manages the stable anchor set for a VSA universe.
    Protons are deterministic, frozen, and never garbage-collected.
"""
mutable struct ProtonTable
    protons::Dict{String, Proton}
    seed::UInt64
    dim::Int
end

function ProtonTable(; dim::Int=PHYSICS_D, seed::UInt64=UInt64(42))
    return ProtonTable(Dict{String, Proton}(), seed, dim)
end

"""Register or retrieve a Proton by name (deterministic)."""
function get_proton!(table::ProtonTable, name::String)
    if !haskey(table.protons, name)
        table.protons[name] = create_proton(name, table.dim; seed=table.seed)
    end
    return table.protons[name]
end

"""Number of registered Protons."""
proton_count(table::ProtonTable) = length(table.protons)

"""List all Proton names."""
proton_names(table::ProtonTable) = collect(keys(table.protons))

# ─────────────────────────────────────────────────────────────────────
# COSINE SIMILARITY (Dense domain, for verification)
# ─────────────────────────────────────────────────────────────────────

function cosine_sim(a::Vector{Float32}, b::Vector{Float32})
    d = dot(a, b)
    na, nb = norm(a), norm(b)
    return (na > 0 && nb > 0) ? clamp(d / (na * nb), -1.0f0, 1.0f0) : 0.0f0
end

# ─────────────────────────────────────────────────────────────────────
# CONVENIENCE — Full phase transition pipeline
# ─────────────────────────────────────────────────────────────────────

"""
    phase_cycle(vec; tier=:crystal) → (sdr, restored, fidelity)
    Run a full Dense → SDR → Dense cycle and measure fidelity.
"""
function phase_cycle(vec::Vector{Float32}; tier::Symbol=:crystal)
    k = tier == :crystal ? CRYSTAL_K : LIQUID_K
    sdr = solidify(vec, k)
    restored = melt(sdr)
    fidelity = cosine_sim(vec, restored)
    return (sdr=sdr, restored=restored, fidelity=fidelity)
end
