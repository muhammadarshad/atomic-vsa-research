# ==============================================================================
# PHASE J: ACTIVE LEARNING & MODULE UNIFICATION TEST
# Demonstrates Online Refinement and Novelty Detection
# ==============================================================================

using Printf
using Dates

# Include the unified module
include("src/HolographicVSA.jl")
using .HolographicVSA

function test_active_learning()
    println("="^75)
    println("  PHASE J: ACTIVE LEARNING & MODULE UNIFICATION")
    println("  $(Dates.now())")
    println("="^75)
    
    RAM_DIM = 10048
    engine = VSAEngine(RAM_DIM)
    
    # 1. Setup Medical Table
    schema = [
        ("id", CategoricalEncoder(engine.reg, "id", String[])),
        ("symptom", CategoricalEncoder(engine.reg, "sym", ["Fever", "Cough", "Cold"]))
    ]
    table = create_table(engine.reg, "active_kb", RAM_DIM, schema)
    engine.tables[table.name] = table
    
    # --- 2. NOVELTY DETECTION ---
    println("─── SECTION 1: NOVELTY DETECTION (Manifold Feedback) ───")
    
    # Ingest some standard symptoms
    vdb_insert!(table, "P01", Dict("id" => "P01", "symptom" => "Fever"))
    vdb_insert!(table, "P02", Dict("id" => "P02", "symptom" => "Cough"))
    vdb_build_superposition!(table)
    
    # Check resonance for known vs unknown
    println("  Checking resonance in 'active_kb' population...")
    
    is_novel, res_fever = detect_novelty(engine, "active_kb", "symptom", "Fever")
    @printf("    Symptom 'Fever':    Resonance=%.4f (Novelty=%s)\n", res_fever, is_novel)
    
    is_novel, res_alien = detect_novelty(engine, "active_kb", "symptom", "AlienVirus_XYZ")
    @printf("    Symptom 'AlienVirus': Resonance=%.4f (Novelty=%s)\n", res_alien, is_novel)
    
    if is_novel
        println("  ✓ Novelty detection works: Unseen signals produce near-zero resonance.")
    end
    println()
    
    # --- 3. ONLINE REFINEMENT (Active Drift) ---
    println("─── SECTION 2: IDENTITY REFINEMENT (Online Learning) ───")
    
    # Get the "Fever" identity atom from the registry
    fever_reg_atom = get_element(engine.reg, "cat_sym", "Fever", RAM_DIM)
    
    # Create a specific clinical observation (e.g., a "Hot Fever" that is slightly different)
    # We simulate this by creating a noisy version of the Fever atom
    hot_fever_obs = Atom(SingleData(fever_reg_atom.data.vec .+ rand(Float32, RAM_DIM) .* 0.5f0))
    
    initial_sim = similarity(fever_reg_atom, hot_fever_obs)
    @printf("  Initial Similarity (Fever vs Specific Observation): %.4f\n", initial_sim)
    
    # Refine the registry identity based on this observation
    # V_reg drifts toward the clinical reality
    println("  Refining 'Fever' identity toward clinical observation (LR=0.2)...")
    refine_atom!(engine.reg, "cat_sym", "Fever", hot_fever_obs, learning_rate=0.2)
    
    # Get the refined atom (cache is invalidated automatically)
    refined_fever_atom = get_element(engine.reg, "cat_sym", "Fever", RAM_DIM)
    post_sim = similarity(refined_fever_atom, hot_fever_obs)
    
    @printf("  Post-Refinement Similarity:                         %.4f\n", post_sim)
    
    if post_sim > initial_sim
        @printf("  ✓ Active Learning success: Identity drifted %.2f%% closer to observation.\n", 
                (post_sim - initial_sim)/initial_sim * 100)
    end
    
    # Verify that the module structure works by calling reasoning functions
    println()
    println("─── SECTION 3: MODULE UNIFICATION VERIFICATION ────────")
    analogy = vsa_analogy(engine.reg, "cat_sym", "Fever", "Pyrexia", "Cough", RAM_DIM)
    @printf("  Module-based Analogy (Fever:Pyrexia :: Cough:?) resonance: %.4f\n", 
            similarity(analogy, get_element(engine.reg, "cat_sym", "Cough", RAM_DIM)))
    println("  ✓ Unified module namespace verified.")
end

test_active_learning()
