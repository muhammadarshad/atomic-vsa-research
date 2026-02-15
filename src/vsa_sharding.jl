# ==============================================================================
# VSA SHARDING LAYER (Phase G)
# Million-record scaling via parallel manifold partitioning
# ==============================================================================

using Base.Threads

"""
    ShardedTable
    Manages multiple VDBTable shards for parallel holographic association.
"""
mutable struct ShardedTable
    name::String
    shards::Vector{VDBTable}
    global_superposition::Union{Atom, Nothing}
    num_shards::Int
    current_shard_idx::Int
end

function ShardedTable(name::String, num_shards::Int, reg::VSARegistry, dim::Int, 
                      schema::Vector{<:Tuple{String, VSAEncoder}})
    shards = [create_table(reg, "$(name)_shard_$(i)", dim, schema) for i in 1:num_shards]
    return ShardedTable(name, shards, nothing, num_shards, 1)
end

"""
    sharded_insert!(stable::ShardedTable, id::String, values::Dict{String, <:Any})
    Round-robin distribution of records across shards.
"""
function sharded_insert!(stable::ShardedTable, id::String, values::AbstractDict{String, <:Any})
    shard = stable.shards[stable.current_shard_idx]
    vdb_insert!(shard, id, values)
    
    # Simple round-robin
    stable.current_shard_idx = (stable.current_shard_idx % stable.num_shards) + 1
    stable.global_superposition = nothing # Invalidate
end

"""
    sharded_sync_tensors!(stable::ShardedTable)
    Synchronizes all shard tensors in parallel.
"""
function sharded_sync_tensors!(stable::ShardedTable)
    @threads for shard in stable.shards
        if !shard.tensor_synced
            vdb_sync_tensor!(shard)
        end
    end
end

"""
    sharded_select(stable::ShardedTable, field::String, op::Symbol, value::Any; top_k=10)
    Parallel holographic scan across all shards.
"""
function sharded_select(stable::ShardedTable, field::String, op::Symbol, value::Any; top_k::Int=10)
    # Synchronize all tensors first
    sharded_sync_tensors!(stable)
    
    # Results from each shard
    shard_results = Vector{VDBResult}(undef, stable.num_shards)
    
    @threads for i in 1:stable.num_shards
        shard_results[i] = vdb_select(stable.shards[i], field, op, value; top_k=top_k)
    end
    
    # Merge results (Top-K aggregate)
    all_ids = String[]
    all_scores = Float64[]
    
    for res in shard_results
        append!(all_ids, res.ids)
        append!(all_scores, res.scores)
    end
    
    # Sort merged results
    p = sortperm(all_scores, rev=true)
    n_out = min(top_k, length(p))
    
    final_ids = all_ids[p[1:n_out]]
    final_scores = all_scores[p[1:n_out]]
    
    return VDBResult(final_ids, final_scores, "SHARDED PARALLEL SCAN ($((stable.num_shards)) shards)")
end

"""
    sharded_build_global_superposition!(stable::ShardedTable)
    Aggregates all shard superpositions into a master resonance vector.
"""
function sharded_build_global_superposition!(stable::ShardedTable)
    # Build individual shard superpositions in parallel
    @threads for shard in stable.shards
        vdb_build_superposition!(shard)
    end
    
    # Accumulate into global
    dim = stable.shards[1].dim
    global_vec = zeros(Float32, dim)
    
    for shard in stable.shards
        if shard.superposition !== nothing && shard.superposition.data isa SingleData
            bundle!(global_vec, shard.superposition.data.vec)
        end
    end
    
    stable.global_superposition = Atom(SingleData(global_vec))
end

"""
    global_resonance_query(stable::ShardedTable, field::String, value::Any)
    Check resonance against the entire sharded population.
"""
function global_resonance_query(stable::ShardedTable, field::String, value::Any)
    if stable.global_superposition === nothing
        sharded_build_global_superposition!(stable)
    end
    
    # Encode probe
    # Find encoder from first shard
    shard1 = stable.shards[1]
    col_idx = findfirst(c -> c.name == field, shard1.columns)
    col_idx === nothing && return 0.0
    
    column = shard1.columns[col_idx]
    dim = shard1.dim
    target = encode(column.encoder, value, dim)
    query = bind(target, column.role)
    
    # Resonance = Similarity(Query, GlobalSuperposition)
    # (Normalization happens inside similarity)
    return Float64(similarity(stable.global_superposition, query))
end
