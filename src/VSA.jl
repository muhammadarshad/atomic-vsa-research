module VSA

using LinearAlgebra
using Statistics
using Random
using Printf
using Dates
using Base.Threads

# Core VSA Infrastructure
include("vsa_core.jl")
include("vsa_gpu.jl")
include("vsa_simd.jl")
include("vsa_encoding.jl")

# Data Management
include("vsa_vectordb.jl")
include("vsa_sql.jl")
include("vsa_csv_loader.jl")

# Reasoning & Scaling
include("vsa_reasoning.jl")
include("vsa_sharding.jl")
include("vsa_temporal.jl")
include("vsa_paper_stats.jl")

# --- MODULE EXPORTS ---

# Core
export Atom, SingleData, BinaryData, VSARegistry
export similarity, bind, bundle, bind!, bundle!, uproot_atom, compact_atom, get_element

# Encoding
export ThermometerEncoder, CategoricalEncoder, OrdinalEncoder, encode, permute_atom

# GPU/Parallel
export AtomTensor, batch_similarity, batch_similarity_precomputed, batch_top_k

# VectorDB
export VDBTable, VDBColumn, FieldSchema, VDBResult
export create_table, vdb_insert!, vdb_select, vdb_select_similar, vdb_sync_tensor!, vdb_build_superposition!
export vdb_resonance_query, vdb_resonance_multi, vdb_wal_summary

# SQL & CSV
export VSAEngine, sql!, csv_to_table, csv_to_vdb!

# Reasoning
export vsa_analogy, diagnostic_synthesis, infer_intersection

# Sharding
export ShardedTable, sharded_insert!, sharded_select, global_resonance_query

# Temporal
export temporal_bind, causal_sequence, trend_velocity, query_history

# Phase J & K
export refine_atom!, detect_novelty, compute_separability, bench_vsa_latency, export_to_csv, ascii_hist, blind_manifold_mining

# --- PHASE J: ACTIVE LEARNING IMPLEMENTATION ---

"""
    refine_atom!(reg::VSARegistry, sector::String, name::String, observation::Atom, learning_rate::Float64=0.01)
    Nudges an existing registry atom toward a new observation (Centroid Learning).
    V_new = normalize(V_old + lr * V_obs)
"""
function refine_atom!(reg::VSARegistry, sector::String, name::String, observation::Atom; 
                      learning_rate::Float64=0.01)
    if !haskey(reg.sectors, sector) || !haskey(reg.sectors[sector], name)
        return false
    end
    
    # We only refine SingleData (Bipolar) atoms for floating-point drift
    old_atom = reg.sectors[sector][name]
    if old_atom.data isa SingleData && observation.data isa SingleData
        vec = old_atom.data.vec
        obs_vec = observation.data.vec
        
        # Determine if we need to uproot observation to match old_atom
        if length(obs_vec) < length(vec)
            # Expand observation
            obs_expanded = uproot_atom(observation, length(vec))
            obs_vec = obs_expanded.data.vec
        elseif length(obs_vec) > length(vec)
            # Expand old atom (rare, usually they match registry)
            old_expanded = uproot_atom(old_atom, length(obs_vec))
            vec = old_expanded.data.vec
        end
        
        # Online Centroid Update
        @simd for i in eachindex(vec)
            @inbounds vec[i] += Float32(learning_rate * obs_vec[i])
        end
        
        # Note: Normalization is handled during similarity calls for efficiency,
        # but we could re-normalize here if needed. 
        # For now, we trust the accumulation.
        
        # Invalidate cache across all dimensions for this atom
        for dim in keys(reg.cached_expanded)
            s_cache = reg.cached_expanded[dim]
            if haskey(s_cache, sector)
                delete!(s_cache[sector], name)
            end
        end
        
        return true
    end
    
    return false
end

"""
    detect_novelty(engine::VSAEngine, table_name::String, field::String, value::Any; threshold::Float64=0.3)
    Uses resonance to determine if a value is "novel" (unknown to the manifold).
"""
function detect_novelty(engine::VSAEngine, table_name::String, field::String, value::Any; 
                        threshold::Float64=0.3)
    table = engine.tables[table_name]
    res = vdb_resonance_query(table, field, value)
    return res < threshold, res
end

end # module
