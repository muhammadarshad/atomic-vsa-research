# ==============================================================================
# VSA INGESTION ENGINE
# CSV → Molecule Pipeline (Mirrors vortex.rs COPY command)
# ==============================================================================

# --- Database ---

struct VSADatabase
    reg::VSARegistry
    records::Vector{Atom}          # All ingested record atoms
    record_ids::Vector{String}     # ID per record
    field_roles::Dict{String, Atom} # Stable role atom per field name
    encoders::Dict{String, VSAEncoder}
    superposition::Ref{Union{Nothing, Atom}}  # Holographic aggregate
    dim::Int
end

function VSADatabase(reg::VSARegistry, dim::Int)
    return VSADatabase(reg, Atom[], String[], Dict{String,Atom}(), Dict{String,VSAEncoder}(), Ref{Union{Nothing,Atom}}(nothing), dim)
end

# --- Schema Setup ---

function register_field!(db::VSADatabase, name::String, encoder::VSAEncoder)
    db.encoders[name] = encoder
    # Create a stable role atom for this field
    db.field_roles[name] = get_element(db.reg, "FieldRoles", name, db.dim)
end

# --- Record Composition ---
# Record = Bundle( Bind(FieldRole₁, Value₁), Bind(FieldRole₂, Value₂), ... )

function compose_record(db::VSADatabase, fields::Dict{String, Any})
    components = Atom[]
    
    for (name, value) in fields
        if !haskey(db.encoders, name) || !haskey(db.field_roles, name)
            continue
        end
        
        enc = db.encoders[name]
        role = db.field_roles[name]
        
        # Encode value based on encoder type
        encoded = nothing
        if enc isa ThermometerEncoder && value isa Real
            encoded = encode(enc, value, db.dim)
        elseif enc isa CategoricalEncoder && value isa AbstractString
            encoded = encode(enc, String(value), db.dim)
        elseif enc isa OrdinalEncoder && value isa AbstractString
            encoded = encode(enc, String(value), db.dim)
        end
        
        if encoded !== nothing
            # Bind(Role, Value) — structural composition
            push!(components, bind(role, encoded))
        end
    end
    
    if isempty(components)
        return nothing
    end
    
    return bundle(components)
end

# --- Ingest Single Record ---

function ingest!(db::VSADatabase, id::String, fields::Dict{String, Any})
    record = compose_record(db, fields)
    if record !== nothing
        push!(db.records, record)
        push!(db.record_ids, id)
        db.superposition[] = nothing  # Invalidate cache
    end
end

# --- Batch Ingest from CSV ---

function ingest_csv!(db::VSADatabase, filepath::String; id_field::String="", skip_fields::Vector{String}=String[])
    lines = readlines(filepath)
    if isempty(lines) return 0 end
    
    headers = strip.(split(lines[1], ','))
    count = 0
    
    for i in 2:length(lines)
        line = strip(lines[i])
        isempty(line) && continue
        
        values = strip.(split(line, ','))
        if length(values) != length(headers)
            continue
        end
        
        fields = Dict{String, Any}()
        record_id = "R$(i-1)"
        
        for (j, header) in enumerate(headers)
            h = String(header)
            if h == id_field
                record_id = String(values[j])
                continue
            end
            if h in skip_fields
                continue
            end
            
            # Try to parse numeric
            val = tryparse(Float64, values[j])
            if val !== nothing
                fields[h] = val
            else
                fields[h] = String(values[j])
            end
        end
        
        ingest!(db, record_id, fields)
        count += 1
    end
    
    return count
end

# --- Build Superposition ---

function build_superposition!(db::VSADatabase)
    if isempty(db.records)
        db.superposition[] = nothing
        return
    end
    db.superposition[] = bundle(db.records)
end

# --- Stats ---

function db_stats(db::VSADatabase)
    println("  Records:    $(length(db.records))")
    println("  Fields:     $(length(db.encoders))")
    println("  Dimension:  $(db.dim)")
    println("  Superposed: $(db.superposition[] !== nothing)")
end
