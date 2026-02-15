# ==============================================================================
# VSA QUERY ENGINE
# Semantic Search + Range Queries (All O(1) per comparison)
# ==============================================================================

# --- Exact Match ---
# WHERE Gender = "Male"
# Logic: For each record, extract the field via Bind(Record, FieldRole),
#        then compare extracted atom to target value atom.

function query_exact(db::VSADatabase, field_name::String, value::Any; top_k::Int=10)
    if !haskey(db.field_roles, field_name) || !haskey(db.encoders, field_name)
        return []
    end
    
    role = db.field_roles[field_name]
    enc = db.encoders[field_name]
    
    # Encode the target value
    target = nothing
    if enc isa ThermometerEncoder && value isa Real
        target = encode(enc, value, db.dim)
    elseif enc isa CategoricalEncoder && value isa AbstractString
        target = encode(enc, String(value), db.dim)
    end
    
    target === nothing && return []
    
    # Score all records: unbind field role, compare to target
    results = Tuple{String, Float64}[]
    for (i, record) in enumerate(db.records)
        extracted = bind(record, role) # For bipolar, bind is its own inverse
        sim = similarity(extracted, target)
        push!(results, (db.record_ids[i], Float64(sim)))
    end
    
    sort!(results, by=x -> -x[2])
    return results[1:min(top_k, length(results))]
end

# --- Range Query ---
# WHERE SBP > 140
# Logic: Encode threshold with Thermometer, then records with higher values
#        will have *more* overlapping levels → higher similarity.

function query_range_gt(db::VSADatabase, field_name::String, threshold::Real; top_k::Int=10)
    if !haskey(db.field_roles, field_name) || !haskey(db.encoders, field_name)
        return []
    end
    
    role = db.field_roles[field_name]
    enc = db.encoders[field_name]
    
    if !(enc isa ThermometerEncoder)
        println("  Warning: Range query requires ThermometerEncoder for '$field_name'")
        return []
    end
    
    # Encode the threshold
    threshold_atom = encode(enc, threshold, db.dim)
    
    # Score all records
    results = Tuple{String, Float64}[]
    for (i, record) in enumerate(db.records)
        extracted = bind(record, role)
        sim = similarity(extracted, threshold_atom)
        push!(results, (db.record_ids[i], Float64(sim)))
    end
    
    sort!(results, by=x -> -x[2])
    return results[1:min(top_k, length(results))]
end

# --- Similarity Search ---
# Find K most similar records to a query record

function query_similar(db::VSADatabase, query_id::String; top_k::Int=10)
    idx = findfirst(==(query_id), db.record_ids)
    idx === nothing && return []
    
    query_atom = db.records[idx]
    
    results = Tuple{String, Float64}[]
    for (i, record) in enumerate(db.records)
        i == idx && continue  # Skip self
        sim = similarity(query_atom, record)
        push!(results, (db.record_ids[i], Float64(sim)))
    end
    
    sort!(results, by=x -> -x[2])
    return results[1:min(top_k, length(results))]
end

# --- Full Scan Query (Brute force baseline for comparison) ---

function query_scan_all(db::VSADatabase, query_atom::Atom; top_k::Int=10)
    results = Tuple{String, Float64}[]
    for (i, record) in enumerate(db.records)
        sim = similarity(query_atom, record)
        push!(results, (db.record_ids[i], Float64(sim)))
    end
    
    sort!(results, by=x -> -x[2])
    return results[1:min(top_k, length(results))]
end
