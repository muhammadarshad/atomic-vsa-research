using Printf
include("src/vsa_core.jl")
include("src/vsa_gpu.jl")
include("src/vsa_encoding.jl")
include("src/vsa_vectordb.jl")
include("src/vsa_temporal.jl")

function test_temporal()
    println("="^60)
    println("  PHASE I: TEMPORAL & PROGRESSION TEST")
    println("="^60)
    
    RAM_DIM = 10048
    REG = VSARegistry()
    
    # --- 1. HISTORY MANIFOLD ---
    println("─── TEST 1: CLINICAL HISTORY (Time Slots) ────────")
    
    sector = "clinical_states"
    time_sector = "timeline"
    
    # Patient States over 3 months
    m1_state = get_element(REG, sector, "Fever_High", RAM_DIM)
    m2_state = get_element(REG, sector, "Cough_Moderate", RAM_DIM)
    m3_state = get_element(REG, sector, "Healthy", RAM_DIM)
    
    history = temporal_bind(REG, [m1_state, m2_state, m3_state], time_sector, RAM_DIM)
    
    # Query: What was the state in Month 1?
    q_state_m1 = query_history(history, REG, time_sector, 1, RAM_DIM)
    sim_m1 = similarity(q_state_m1, m1_state)
    sim_m3 = similarity(q_state_m1, m3_state) # Should be low
    
    @printf("Query Month 1: Similarity to Month 1 state: %.4f\n", sim_m1)
    @printf("Query Month 1: Similarity to Month 3 state: %.4f\n", sim_m3)
    
    if sim_m1 > 0.5
        println("✓ History retrieved accurately (High SNR extraction).")
    end
    println()
    
    # --- 2. SEQUENCE MEMORY (Order Matters) ---
    println("─── TEST 2: CAUSAL ORDER (Seq vs Reverse) ────────")
    
    # Patient A: Symptoms -> Treatment
    seq_a = causal_sequence([m1_state, m3_state])
    # Patient B: Treatment -> Symptoms (Causality reversed)
    seq_b = causal_sequence([m3_state, m1_state])
    
    sim_ab = similarity(seq_a, seq_b)
    @printf("Similarity between [A->B] and [B->A]: %.4f\n", sim_ab)
    
    if sim_ab < 0.1
        println("✓ Sequence memory is order-sensitive (Causality preserved).")
    end
    println()
    
    # --- 3. TREND DETECTION (Clinical Velocity) ---
    println("─── TEST 3: CLINICAL VELOCITY (Improvement) ──────")
    
    # Improvement Vector: From High Fever to Healthy
    v_improve = trend_velocity(m3_state, m1_state)
    
    # Another Improvement: From Moderate Fever (sampled) to Healthy
    m_temp = get_element(REG, sector, "Fever_Moderate", RAM_DIM)
    v_improve_2 = trend_velocity(m3_state, m_temp)
    
    # Deterioration: Healthy to High Fever
    v_deteriorate = trend_velocity(m1_state, m3_state)
    
    sim_trends = similarity(v_improve, v_improve_2)
    sim_opposite = similarity(v_improve, v_deteriorate)
    
    @printf("Similarity between two 'Improvement' trends:  %.4f\n", sim_trends)
    @printf("Similarity between Improvement and Decline:  %.4f\n", sim_opposite)
    
    if sim_trends > sim_opposite + 0.1
        println("✓ Trend velocity correctly identifies clinical trajectory.")
    end
end

test_temporal()
