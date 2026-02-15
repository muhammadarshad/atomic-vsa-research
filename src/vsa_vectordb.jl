using Printf

# ==============================================================================
# VSA VECTOR DATABASE
# Full SQL-like database operations on hypervector storage
# Mirrors: vortex.rs (CREATE, INSERT, SELECT, DELETE, INDEX, VACUUM)
# ==============================================================================

# --- Table Definition ---

struct VDBColumn
    name::String
    encoder::VSAEncoder
    role::Atom              # Stable role atom for this column
end

mutable struct VDBTable
    name::String
    columns::Vector{VDBColumn}
    records::Vector{Atom}
    record_ids::Vector{String}
    
    # Indices
    superposition::Union{Nothing, Atom}         # Holographic aggregate
    inverted_index::Dict{String, Vector{Int}}   # field_value → record indices
    
    # Holographic Parallel Association (Phase C)
    tensor::Any                                 # AtomTensor storage
    norms::Union{Nothing, Vector{Float32}}      # Pre-computed norms
    tensor_synced::Bool
    
    # WAL (Write-Ahead Log)
    wal::Vector{Tuple{Symbol, String, Any}}     # (operation, id, data)
    
    # Stats
    dim::Int
    reg::VSARegistry
end

# --- CREATE TABLE ---

function create_table(reg::VSARegistry, name::String, dim::Int,
                      schema::Vector{<:Tuple{String, VSAEncoder}})
    columns = VDBColumn[]
    for (col_name, encoder) in schema
        role = get_element(reg, "VDB_$(name)_Roles", col_name, dim)
        push!(columns, VDBColumn(col_name, encoder, role))
    end
    
    return VDBTable(name, columns, Atom[], String[], nothing,
                    Dict{String,Vector{Int}}(), 
                    nothing, nothing, false,
                    Tuple{Symbol,String,Any}[],
                    dim, reg)
end

# --- INSERT ---

function vdb_insert!(table::VDBTable, id::String, values::AbstractDict{String, <:Any})
    dim = table.dim
    record_vec = zeros(Float32, dim)
    field_vec = Vector{Float32}(undef, dim)
    
    for col in table.columns
        val = get(values, col.name, nothing)
        val === nothing && continue
        
        # Encode value (this returns an Atom)
        encoded_atom = encode(col.encoder, val, dim)
        
        # In-place bind target with its role-atom using SIMD
        # encoded_atom.data.vec * col.role.data.vec
        if encoded_atom.data isa SingleData && col.role.data isa SingleData
            bind!(field_vec, encoded_atom.data.vec, col.role.data.vec)
            # Accumulate into record (bundle)
            bundle!(record_vec, field_vec)
        end
        
        # Update inverted index for exact match acceleration
        key = "$(col.name)=$(val)"
        if !haskey(table.inverted_index, key)
            table.inverted_index[key] = Int[]
        end
        push!(table.inverted_index[key], length(table.records) + 1)
    end
    
    # Store record
    record_atom = Atom(SingleData(record_vec))
    push!(table.records, record_atom)
    push!(table.record_ids, id)
    
    # Update WAL
    push!(table.wal, (:INSERT, id, values))
    table.tensor_synced = false # Invalidate hardware tensor
    
    return record_atom
end

# Batch insert
function vdb_insert_batch!(table::VDBTable, rows::AbstractVector{<:Tuple{String, <:AbstractDict{String, <:Any}}})
    t = @elapsed for (id, values) in rows
        vdb_insert!(table, id, values)
    end
    return length(rows), t
end

# --- SELECT WHERE ---

struct VDBResult
    ids::Vector{String}
    scores::Vector{Float64}
    plan::String
end

# SELECT * FROM table WHERE field = value
function vdb_select(table::VDBTable, field::String, op::Symbol, value::Any; 
                    top_k::Int=10, use_index::Bool=true)
    plan_steps = String[]
    
    # 1. Try Inverted Index (Traditional exact match)
    if op == :(==) && use_index
        key = "$(field)=$(value)"
        if haskey(table.inverted_index, key)
            push!(plan_steps, "INDEX SCAN on '$(key)' → $(length(table.inverted_index[key])) hits")
            indices = table.inverted_index[key]
            ids = [table.record_ids[i] for i in indices if i <= length(table.record_ids)]
            scores = fill(1.0, length(ids))
            return VDBResult(ids[1:min(top_k, length(ids))], 
                           scores[1:min(top_k, length(scores))],
                           join(plan_steps, " → "))
        end
    end
    
    # 2. VSA Holographic Association (O(1)-like parallel matching)
    col_idx = findfirst(c -> c.name == field, table.columns)
    col_idx === nothing && return VDBResult(String[], Float64[], "ERROR: field '$field' not found")
    column = table.columns[col_idx]
    
    # Encode target using the field's encoder
    target = nothing
    if column.encoder isa ThermometerEncoder && value isa Real
        target = encode(column.encoder, value, table.dim)
    elseif column.encoder isa CategoricalEncoder && value isa AbstractString
        target = encode(column.encoder, String(value), table.dim)
    elseif column.encoder isa OrdinalEncoder && value isa AbstractString
        target = encode(column.encoder, String(value), table.dim)
    end
    
    target === nothing && return VDBResult(String[], Float64[], "ERROR: cannot encode value")
    
    # Sync tensor for parallel hardware association if needed
    if !table.tensor_synced
        vdb_sync_tensor!(table)
    end
    
    extracted_query = bind(target, column.role) # VSA Search Probe
    
    if table.tensor_synced && table.tensor !== nothing
        push!(plan_steps, "HOLOGRAPHIC PARALLEL SCAN ($(length(table.records)) atoms, d=$(table.dim))")
        # Use Main.batch_similarity to avoid local scoping issues if vsa_gpu is loaded
        sims = Main.batch_similarity_precomputed(table.tensor, extracted_query, table.norms)
        
        # Extract Top-K from sims
        sorted_idx = sortperm(sims, rev=true)
        n_out = min(top_k, length(sorted_idx))
        ids = [table.record_ids[sorted_idx[i]] for i in 1:n_out]
        scores = [Float64(sims[sorted_idx[i]]) for i in 1:n_out]
        
        push!(plan_steps, "TOP-K projection (k=$top_k)")
        return VDBResult(ids, scores, join(plan_steps, " → "))
    else
        # Fallback to sequential for loop
        push!(plan_steps, "FALLBACK SCAN (Sequential Iteration)")
        results = Tuple{String, Float64}[]
        for (i, record) in enumerate(table.records)
            # Similarity between holographic record and extracted query
            # (Record contains bound fields; we bind query with same role for direct match)
            # Actually, standard VSA retrieval is similarity(record, bind(query, role))
            sim = Float64(similarity(record, extracted_query))
            push!(results, (table.record_ids[i], sim))
        end
        sort!(results, by=x -> -x[2])
        truncated = results[1:min(top_k, length(results))]
        return VDBResult([r[1] for r in truncated], [r[2] for r in truncated], join(plan_steps, " → "))
    end
end

# SELECT SIMILAR TO id
function vdb_select_similar(table::VDBTable, query_id::String; top_k::Int=10)
    idx = findfirst(==(query_id), table.record_ids)
    idx === nothing && return VDBResult(String[], Float64[], "ERROR: id not found")
    
    query = table.records[idx]
    
    if !table.tensor_synced
        vdb_sync_tensor!(table)
    end
    
    if table.tensor_synced && table.tensor !== nothing
        sims = Main.batch_similarity_precomputed(table.tensor, query, table.norms)
        sorted_idx = sortperm(sims, rev=true)
        
        # Skip self (the query itself should be at top)
        results = Tuple{String, Float64}[]
        for i in sorted_idx
            if table.record_ids[i] == query_id continue end
            push!(results, (table.record_ids[i], Float64(sims[i])))
            length(results) >= top_k && break
        end
        
        return VDBResult([r[1] for r in results],
                         [r[2] for r in results],
                         "HOLOGRAPHIC PARALLEL SCAN → TOP-K (k=$top_k)")
    else
        results = Tuple{String, Float64}[]
        for (i, record) in enumerate(table.records)
            i == idx && continue
            sim = Float64(similarity(query, record))
            push!(results, (table.record_ids[i], sim))
        end
        sort!(results, by=x -> -x[2])
        truncated = results[1:min(top_k, length(results))]
        return VDBResult([r[1] for r in truncated],
                         [r[2] for r in truncated],
                         "SEQUENTIAL SCAN → TOP-K (k=$top_k)")
    end
end

# --- DELETE ---

function vdb_delete!(table::VDBTable, id::String)
    idx = findfirst(==(id), table.record_ids)
    idx === nothing && return false
    
    deleteat!(table.records, idx)
    deleteat!(table.record_ids, idx)
    table.superposition = nothing
    table.tensor_synced = false
    
    # Rebuild inverted index (simplified)
    for (key, indices) in table.inverted_index
        filter!(i -> i != idx, indices)
        # Adjust indices > idx
        table.inverted_index[key] = [i > idx ? i-1 : i for i in indices]
    end
    
    push!(table.wal, (:DELETE, id, nothing))
    return true
end

# --- INDEX ---

function vdb_rebuild_index!(table::VDBTable)
    table.superposition = isempty(table.records) ? nothing : bundle(table.records)
end

# --- VACUUM ---
# Rebuild all indices and compact WAL

function vdb_vacuum!(table::VDBTable)
    # Rebuild superposition
    vdb_rebuild_index!(table)
    
    # Compact WAL
    wal_size = length(table.wal)
    empty!(table.wal)
    
    return wal_size
end

# --- EXPLAIN ---

function vdb_explain(table::VDBTable, field::String, op::Symbol, value::Any)
    println("  EXPLAIN SELECT FROM $(table.name) WHERE $field $op $value")
    println("  ─────────────────────────────────────────────")
    
    key = "$(field)=$(value)"
    has_index = haskey(table.inverted_index, key)
    
    if has_index && op == :(==)
        println("  Plan: INDEX SCAN")
        println("  Index: '$(key)' → $(length(table.inverted_index[key])) records")
        println("  Cost: O(1) lookup + O(k) sort")
    else
        println("  Plan: VECTOR SCAN")
        println("  Scan: $(length(table.records)) records")
        println("  Cost: O(N) × O(d) similarity, N=$(length(table.records)), d=$(table.dim)")
    end
    
    col = findfirst(c -> c.name == field, table.columns)
    if col !== nothing
        enc = table.columns[col].encoder
        println("  Encoder: $(typeof(enc))")
    end
end

# --- Stats ---

function vdb_stats(table::VDBTable)
    println("  Table:      $(table.name)")
    println("  Records:    $(length(table.records))")
    println("  Columns:    $(length(table.columns))")
    println("  Dimension:  $(table.dim)")
    println("  Index keys: $(length(table.inverted_index))")
    println("  WAL size:   $(length(table.wal))")
    println("  Superposed: $(table.superposition !== nothing)")
end

# --- Count ---
function vdb_count(table::VDBTable)
    return length(table.records)
end

# --- Schema Introspection ---
function vdb_schema(table::VDBTable)
    schema = Tuple{String, String}[]
    for col in table.columns
        enc_type = if col.encoder isa ThermometerEncoder
            "THERMO($(col.encoder.min_val),$(col.encoder.max_val),$(col.encoder.levels))"
        elseif col.encoder isa CategoricalEncoder
            "CAT($(join(col.encoder.categories, ",")))"
        elseif col.encoder isa OrdinalEncoder
            "ORD($(join(col.encoder.labels, ",")))"
        else
            "UNKNOWN"
        end
        push!(schema, (col.name, enc_type))
    end
    return schema
end

function vdb_show_schema(table::VDBTable)
    println("  TABLE: $(table.name)  ($(vdb_count(table)) records, d=$(table.dim))")
    println("  ─────────────────────────────────────────────")
    for (name, enc) in vdb_schema(table)
        @printf("  %-20s %s\n", name, enc)
    end
end

# --- Superposition Index ---
# Resonance-based query: ask the holographic aggregate directly
# O(1) per field extraction — no scanning required

function vdb_build_superposition!(table::VDBTable)
    if !isempty(table.records)
        # SNR Guard: Theoretical noise floor analysis
        # N = number of records, D = dimension
        # SNR ≈ D / sqrt(N * D) = sqrt(D / N)
        n = length(table.records)
        snr = sqrt(table.dim / n)
        if snr < 0.5
            @warn "Holographic capacity limit exceeded (SNR=%.2f < 0.5). " snr
            println("  WARNING: SNR=%.2f is very low for D=%d and N=%d." % (snr, table.dim, n))
            println("  Resonance results may be buried in crosstalk noise.")
        end
        
        table.superposition = bundle(table.records)
    end
end

function vdb_resonance_query(table::VDBTable, field::String, value::Any)
    # Ensure superposition exists
    if table.superposition === nothing
        vdb_build_superposition!(table)
    end
    table.superposition === nothing && return 0.0
    
    col = findfirst(c -> c.name == field, table.columns)
    col === nothing && return 0.0
    column = table.columns[col]
    
    # Encode target value
    target = nothing
    if column.encoder isa ThermometerEncoder && value isa Real
        target = encode(column.encoder, value, table.dim)
    elseif column.encoder isa CategoricalEncoder && value isa AbstractString
        target = encode(column.encoder, String(value), table.dim)
    end
    target === nothing && return 0.0
    
    # Extract field from superposition via BIND, then measure resonance
    extracted = bind(table.superposition, column.role)
    resonance = Float64(similarity(extracted, target))
    
    return resonance
end

# Multi-field resonance: "Does this combination exist in the population?"
function vdb_resonance_multi(table::VDBTable, conditions::Vector{<:Tuple{String, <:Any}})
    if table.superposition === nothing
        vdb_build_superposition!(table)
    end
    table.superposition === nothing && return Float64[]
    
    results = Float64[]
    for (field, value) in conditions
        push!(results, vdb_resonance_query(table, field, value))
    end
    return results
end

# --- WAL Replay ---
# Replay WAL entries for durability verification

function vdb_wal_summary(table::VDBTable)
    inserts = count(e -> e[1] == :INSERT, table.wal)
    deletes = count(e -> e[1] == :DELETE, table.wal)
    println("  WAL: $(length(table.wal)) entries ($inserts INSERTs, $deletes DELETEs)")
    return (total=length(table.wal), inserts=inserts, deletes=deletes)
end

# --- Tensor Synchronization (Phase C) ---

function vdb_sync_tensor!(table::VDBTable)
    if isempty(table.records)
        table.tensor_synced = true
        return
    end
    
    try
        # Convert records to AtomTensor for hardware-accelerated association
        # These types/functions are now unified in the HolographicVSA module
        table.tensor = AtomTensor(table.records)
        table.norms = precompute_norms(table.tensor)
        table.tensor_synced = true
    catch e
        @warn "Failed to sync tensor: $e"
        table.tensor_synced = false
    end
end


