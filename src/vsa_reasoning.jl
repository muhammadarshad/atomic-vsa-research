# ==============================================================================
# VSA REASONING & INFERENCING ENGINE (Phase H)
# Implements Analogy, Diagnostic Synthesis, and Holographic Logic
# ==============================================================================

"""
    vsa_analogy(reg::VSARegistry, sector::String, a_val, b_val, c_val, d::Int)
    Solves X where A : B :: C : X
    Classic VSA: X = (B ⊗ inv(A)) ⊗ C
    For Bipolar/Binary, inv(A) == A.
"""
function vsa_analogy(reg::VSARegistry, sector::String, a_val, b_val, c_val, d::Int)
    # Retrieve base identity atoms from registry (automatically uprooted to d)
    atom_a = get_element(reg, sector, a_val, d)
    atom_b = get_element(reg, sector, b_val, d)
    atom_c = get_element(reg, sector, c_val, d)
    
    # Reasoning Calculation: Relationship = B ⊗ A
    rel = bind(atom_b, atom_a)
    
    # Project relationship onto C
    return bind(rel, atom_c)
end

"""
    diagnostic_synthesis(table::VDBTable, symptoms::Vector{String}, d::Int)
    Combines multiple evidence atoms into a single query probe.
    Evidence = Bundle( Symptom_1 ⊗ Role_Symptom, ... )
"""
function diagnostic_synthesis(table::VDBTable, column_name::String, values::Vector{String}, d::Int)
    col_idx = findfirst(c -> c.name == column_name, table.columns)
    if col_idx === nothing
        return nothing
    end
    column = table.columns[col_idx]
    
    evidence_atoms = Atom[]
    for val in values
        # Encode symptom
        sym_atom = encode(column.encoder, val, d)
        # Bind with role code
        push!(evidence_atoms, bind(sym_atom, column.role))
    end
    
    return bundle(evidence_atoms)
end

"""
    infer_intersection(table::VDBTable, query::Atom; top_k=5)
    Resolves a holographic query against a memory table.
"""
function infer_intersection(table::VDBTable, query::Atom; top_k=5)
    # Use the holographic parallel association path
    return vdb_select_query_atom(table, query; top_k=top_k)
end

# Helper for direct atom queries
function vdb_select_query_atom(table::VDBTable, query::Atom; top_k::Int=5)
    if !table.tensor_synced
        vdb_sync_tensor!(table)
    end
    
    if table.tensor_synced && table.tensor !== nothing
        sims = Main.batch_similarity_precomputed(table.tensor, query, table.norms)
        sorted_idx = sortperm(sims, rev=true)
        n_out = min(top_k, length(sorted_idx))
        ids = [table.record_ids[sorted_idx[i]] for i in 1:n_out]
        scores = [Float64(sims[sorted_idx[i]]) for i in 1:n_out]
        return VDBResult(ids, scores, "REASONING INFERENCE (Holographic Projection)")
    else
        # Fallback to serial
        results = Tuple{String, Float64}[]
        for (i, record) in enumerate(table.records)
            sim = Float64(similarity(record, query))
            push!(results, (table.record_ids[i], sim))
        end
        sort!(results, by=x -> -x[2])
        truncated = results[1:min(top_k, length(results))]
        return VDBResult([r[1] for r in truncated], [r[2] for r in truncated], "FALLBACK INFERENCE (Sequential)")
    end
end
