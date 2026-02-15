using Printf
include("src/vsa_core.jl")
include("src/vsa_gpu.jl")
include("src/vsa_encoding.jl")
include("src/vsa_vectordb.jl")
include("src/vsa_reasoning.jl")

function test_reasoning()
    println("="^60)
    println("  PHASE H: REASONING & INFERENCE TEST")
    println("="^60)
    
    RAM_DIM = 10048
    DISK_DIM = 1024
    reg = VSARegistry()
    
    # --- 1. ANALOGY TEST ---
    println("─── TEST 1: ANALOGY (A : B :: C : ?) ──────────────")
    # A = Cough, B = Bronchitis
    # C = Heartburn, ? = GERD
    # (Bronchitis ⊗ Cough) ⊗ Heartburn -> GERD (Similarity match)
    
    sector = "reasoning_analogies"
    # Create identity atoms at DISK_DIM (1024)
    get_element(reg, sector, "Cough", RAM_DIM)
    get_element(reg, sector, "Bronchitis", RAM_DIM)
    get_element(reg, sector, "Heartburn", RAM_DIM)
    get_element(reg, sector, "GERD", RAM_DIM)
    
    x_atom = vsa_analogy(reg, sector, "Cough", "Bronchitis", "Heartburn", RAM_DIM)
    
    # Check similarity with others
    sim_gerd = similarity(x_atom, get_element(reg, sector, "GERD", RAM_DIM))
    sim_flu = similarity(x_atom, get_element(reg, sector, "Flu", RAM_DIM))
    
    @printf("Similarity(X, GERD):   %.4f\n", sim_gerd)
    @printf("Similarity(X, flu):    %.4f\n", sim_flu)
    
    if sim_gerd > 0.3
        println("✓ Analogy resolved correctly (High similarity to GERD).")
    end
    println()
    
    # --- 2. DIAGNOSTIC SYNTHESIS & INFERENCE ---
    println("─── TEST 2: DIAGNOSTIC SYNTHESIS ──────────────────")
    
    # Setup a small table for inference
    schema = [
        ("symptom", CategoricalEncoder(reg, "sym", ["Fever", "Cough", "Headache", "Fatigue", "Rash"]))
    ]
    table = create_table(reg, "knowledge_base", RAM_DIM, schema)
    
    # Insert records
    vdb_insert!(table, "Flu", Dict("symptom" => "Fever"))   # Simplified: Flu has Fever
    vdb_insert!(table, "Cancer", Dict("symptom" => "Fatigue"))
    vdb_insert!(table, "Pneumonia", Dict("symptom" => "Cough"))
    
    # Synthesis: Query for Fever + Cough
    query_atom = diagnostic_synthesis(table, "symptom", ["Fever", "Cough"], RAM_DIM)
    
    # Resolve against memory
    results = infer_intersection(table, query_atom; top_k=3)
    
    println("Multi-evidence Query: [Fever, Cough]")
    for (i, (id, score)) in enumerate(zip(results.ids, results.scores))
        @printf("  %d. %-15s Score: %.4f\n", i, id, score)
    end
    
    if results.ids[1] in ["Flu", "Pneumonia"]
        println("✓ Synthesis correctly identified relevant diagnoses.")
    end
end

test_reasoning()
