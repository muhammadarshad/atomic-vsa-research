# ==============================================================================
# VSA TEMPORAL & PROGRESSION ENGINE (Phase I)
# Implements History Superposition, Causal Chaining, and Clinical Velocity
# ==============================================================================

"""
    temporal_bind(reg::VSARegistry, states::Vector{Atom}, time_sector::String, d::Int)
    Encodes a sequence of states into a single history vector by binding each state 
    with a specific time-point atom (e.g., Month_1, Month_2).
"""
function temporal_bind(reg::VSARegistry, states::Vector{Atom}, time_sector::String, d::Int)
    isempty(states) && return nothing
    
    history_components = Atom[]
    for (i, state) in enumerate(states)
        # Create/retrieve time index atom (Month_1, Month_2, etc.)
        time_point = get_element(reg, time_sector, "Time_$(i)", d)
        
        # Bind state with time point
        push!(history_components, bind(state, time_point))
    end
    
    # Superposition of all time-bound events
    return bundle(history_components)
end

"""
    causal_sequence(states::Vector{Atom})
    Encodes a sequence where order is preserved via successive permutations.
    Formula: S1 ⊕ ρ(S2) ⊕ ρ²(S3) ...
    This is non-commutative, so S1 -> S2 is different from S2 -> S1.
"""
function causal_sequence(states::Vector{Atom})
    isempty(states) && return nothing
    
    permuted_components = Atom[]
    for (i, state) in enumerate(states)
        # Apply i-1 permutations to the i-th state
        # permute_atom(state, shift) is defined in vsa_encoding.jl
        push!(permuted_components, permute_atom(state, i - 1))
    end
    
    return bundle(permuted_components)
end

"""
    trend_velocity(v_current::Atom, v_previous::Atom)
    Extracts the "Change Vector" or "Velocity" between two states.
    In VSA, Δ = V_current ⊗ inv(V_previous). 
    For bipolar/binary, inv(V) = V.
"""
function trend_velocity(v_current::Atom, v_previous::Atom)
    return bind(v_current, v_previous)
end

"""
    query_history(history::Atom, reg::VSARegistry, time_sector::String, time_idx::Int, d::Int)
    Extracts the clinical state at a specific time point from a history vector.
    State ≈ History ⊗ inv(Time_Point)
"""
function query_history(history::Atom, reg::VSARegistry, time_sector::String, time_idx::Int, d::Int)
    time_point = get_element(reg, time_sector, "Time_$(time_idx)", d)
    # Unbind from history
    return bind(history, time_point)
end
