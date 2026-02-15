# VSA Core Algebra (Canonical Julia Implementation)

using Random
using LinearAlgebra
using Statistics

# --- Types ---

abstract type VectorData end

struct SingleData <: VectorData
    vec::Vector{Float32}
end

struct BinaryData <: VectorData
    chunks::Vector{UInt64}
    dim::Int
end

struct SparseData <: VectorData
    indices::Vector{UInt32}
    dim::Int
end

struct Atom
    data::VectorData
end

# --- Registry (Stable Atomic Memory) ---

mutable struct VSARegistry
    sectors::Dict{String, Dict{String, Atom}}
    # Cache for uprooted atoms: target_dim => context => name => Atom
    cached_expanded::Dict{Int, Dict{String, Dict{String, Atom}}}
end

function VSARegistry()
    return VSARegistry(
        Dict{String, Dict{String, Atom}}(),
        Dict{Int, Dict{String, Dict{String, Atom}}}()
    )
end

function get_element(reg::VSARegistry, sector::String, name::String, d::Int; disk_d=1024)
    # 1. Check RAM Cache for expanded atom at target dimension d
    if haskey(reg.cached_expanded, d)
        s_cache = reg.cached_expanded[d]
        if haskey(s_cache, sector)
            if haskey(s_cache[sector], name)
                return s_cache[sector][name]
            end
        end
    end

    # 2. Check Disk Sector (Base 1024-D atoms)
    if !haskey(reg.sectors, sector)
        reg.sectors[sector] = Dict{String, Atom}()
    end
    
    # Store at disk_d if it doesn't exist
    if !haskey(reg.sectors[sector], name)
        reg.sectors[sector][name] = create_random_single(disk_d)
    end
    
    atom = reg.sectors[sector][name]
    stored_d = atom.data isa SingleData ? length(atom.data.vec) : atom.data.dim
    
    # 3. Expand on-the-fly and CACHE if needed
    if stored_d != d
        expanded = uproot_atom(atom, d)
        
        # Cache for next request
        if !haskey(reg.cached_expanded, d)
            reg.cached_expanded[d] = Dict{String, Dict{String, Atom}}()
        end
        if !haskey(reg.cached_expanded[d], sector)
            reg.cached_expanded[d][sector] = Dict{String, Atom}()
        end
        reg.cached_expanded[d][sector][name] = expanded
        
        return expanded
    end
    
    return atom
end

# --- Construction ---

function create_random_single(d)
    # Authentic Bipolar Single-precision Atoms {-1, 1}
    return Atom(SingleData(Vector{Float32}(rand([-1.0, 1.0], d))))
end

function create_random_binary(d)
    return Atom(BinaryData(rand(UInt64, (d + 63) ÷ 64), d))
end

# --- Smart Scaling (Phase E) ---

"""
    uproot_atom(atom, target_dim)
    Deterministically expand a disk-optimized atom (e.g. 1024-D) 
    to a processing-optimized atom (e.g. 10048-D).
"""
function uproot_atom(atom::Atom, target_dim::Int)
    data = atom.data
    source_dim = if data isa SingleData length(data.vec) else data.dim end
    source_dim == target_dim && return atom
    
    if data isa SingleData
        # Expansion for Bipolar SingleData
        vec = data.vec
        new_vec = Vector{Float32}(undef, target_dim)
        
        # Precompute constants
        prime = 13
        
        # Tiling with per-segment deterministic transformation
        @inbounds for i in 1:target_dim
            segment_idx = ((i-1) ÷ source_dim) + 1
            src_idx = ((i-1) % source_dim) + 1
            
            shift = segment_idx * prime 
            mapped_idx = ((src_idx - 1 + shift) % source_dim) + 1
            
            # Deterministic flip
            flip = (count_ones(segment_idx) % 2 == 1) ? -1.0f0 : 1.0f0
            new_vec[i] = vec[mapped_idx] * flip
        end
        return Atom(SingleData(new_vec))
        
    elseif data isa BinaryData
        # Expansion for BinaryData
        bits = BitVector(undef, source_dim)
        for i in 1:source_dim
            wi = ((i-1) ÷ 64) + 1
            bi = (i-1) % 64
            bits[i] = (data.chunks[wi] >> bi) & 1 == 1
        end
        
        new_bits = BitVector(undef, target_dim)
        for i in 1:target_dim
            seg = ((i-1) ÷ source_dim) + 1
            s_idx = ((i-1) % source_dim) + 1
            
            shift = seg * 13
            m_idx = ((s_idx - 1 + shift) % source_dim) + 1
            
            # Deterministic flip (XOR for binary)
            flip = (count_ones(seg) % 2 == 1)
            new_bits[i] = bits[m_idx] ⊻ flip
        end
        
        n_chunks = (target_dim + 63) ÷ 64
        chunks = zeros(UInt64, n_chunks)
        for i in 1:target_dim
            if new_bits[i]
                wi = ((i-1) ÷ 64) + 1
                bi = (i-1) % 64
                chunks[wi] |= UInt64(1) << bi
            end
        end
        return Atom(BinaryData(chunks, target_dim))
    end
    return atom
end

"""
    compact_atom(atom, target_dim)
    Lossy compression back to disk dimension (typically first N elements).
"""
function compact_atom(atom::Atom, target_dim::Int)
    if atom.data isa SingleData
        return Atom(SingleData(atom.data.vec[1:target_dim]))
    elseif atom.data isa BinaryData
        n_chunks = (target_dim + 63) ÷ 64
        return Atom(BinaryData(atom.data.chunks[1:n_chunks], target_dim))
    end
    return atom
end

# --- Operations (Optimized & In-place) ---

function similarity(a::Atom, b::Atom)
    return similarity(a.data, b.data)
end

function similarity(a::SingleData, b::SingleData)
    va, vb = a.vec, b.vec
    d = length(va)
    dot_val = 0.0f0
    norm_a = 0.0f0
    norm_b = 0.0f0
    
    @inbounds @simd for i in 1:d
        dot_val += va[i] * vb[i]
        norm_a += va[i] * va[i]
        norm_b += vb[i] * vb[i]
    end
    
    denom = sqrt(norm_a) * sqrt(norm_b)
    return denom == 0 ? 0.0f0 : clamp(dot_val / denom, 0.0f0, 1.0f0)
end

function similarity(a::BinaryData, b::BinaryData)
    va, vb = a.chunks, b.chunks
    hamming = 0
    @inbounds for i in eachindex(va)
        hamming += count_ones(va[i] ⊻ vb[i])
    end
    return 1.0 - (hamming / a.dim)
end

"""
    bind!(dest, a, b)
    In-place binding (XOR for binary, multi for bipolar).
"""
function bind!(dest::Vector{Float32}, a::Vector{Float32}, b::Vector{Float32})
    @inbounds @simd for i in eachindex(dest)
        dest[i] = a[i] * b[i]
    end
end

function bind(a::Atom, b::Atom)
    return Atom(bind(a.data, b.data))
end

function bind(a::SingleData, b::SingleData)
    res = similar(a.vec)
    bind!(res, a.vec, b.vec)
    return SingleData(res)
end

function bind(a::BinaryData, b::BinaryData)
    return BinaryData(a.chunks .⊻ b.chunks, a.dim)
end

"""
    bundle!(dest, src)
    Accumulate src into dest.
"""
function bundle!(dest::Vector{Float32}, src::Vector{Float32})
    @inbounds @simd for i in eachindex(dest)
        dest[i] += src[i]
    end
end

function bundle(atoms::Vector{Atom})
    isempty(atoms) && return nothing
    return Atom(bundle([a.data for a in atoms]))
end

function bundle(data_list::Vector{<:SingleData})
    dim = length(data_list[1].vec)
    res = zeros(Float32, dim)
    for d in data_list
        bundle!(res, d.vec)
    end
    return SingleData(res)
end

function weighted_bundle(atoms::Vector{Atom}, weights::Vector{Float32})
    isempty(atoms) && return nothing
    dim = if atoms[1].data isa SingleData length(atoms[1].data.vec) else atoms[1].data.dim end
    
    if atoms[1].data isa SingleData
        res = zeros(Float32, dim)
        for (i, atom) in enumerate(atoms)
            d = atom.data::SingleData
            w = weights[i]
            @inbounds @simd for j in 1:dim
                res[j] += d.vec[j] * w
            end
        end
        return Atom(SingleData(res))
    else
        # For BinaryData, we could use a weighted majority vote, 
        # but for this medical paper we focus on SingleData (Bipolar).
        return bundle(atoms) 
    end
end

function bundle(data_list::Vector{<:BinaryData})
    dim = data_list[1].dim
    num_chunks = length(data_list[1].chunks)
    threshold = length(data_list) / 2
    
    result_chunks = zeros(UInt64, num_chunks)
    for chunk_idx in 1:num_chunks
        res_chunk = UInt64(0)
        for bit_idx in 0:63
            mask = UInt64(1) << bit_idx
            count = sum((d.chunks[chunk_idx] & mask) != 0 for d in data_list)
            if count > threshold
                res_chunk |= mask
            end
        end
        result_chunks[chunk_idx] = res_chunk
    end
    return BinaryData(result_chunks, dim)
end

# --- Atomic Model (Molecules) ---

"""
    Molecule::bond(reg, source, target, relation_name)
    Structural representation referencing a stable Registry.
"""
function bond(reg::VSARegistry, source::Atom, target::Atom, relation_name::String)
    d = source.data isa SingleData ? length(source.data.vec) : source.data.dim
    
    # Precise Role Retrieval (Standard VSA Role Mapping)
    role_src = get_element(reg, "Roles", "Source", d)
    role_tgt = get_element(reg, "Roles", "Target", d)
    role_rel = get_element(reg, "Roles", "Relation", d)
    rel_atom = get_element(reg, "Relations", relation_name, d)
    
    p1 = bind(role_src, source)
    p2 = bind(role_tgt, target)
    p3 = bind(role_rel, rel_atom)
    
    return bundle([p1, p2, p3])
end
