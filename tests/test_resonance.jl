using Printf
include("src/vsa_core.jl")
include("src/vsa_gpu.jl")
include("src/vsa_encoding.jl")
include("src/vsa_vectordb.jl")

using Printf

function debug_resonance()
    dim = 2048
    reg = VSARegistry()
    
    # Create a table
    schema = [("class", CategoricalEncoder(reg, "class", ["A", "B"]))]
    table = create_table(reg, "test", dim, schema)
    
    # Insert 10 "A"s and 5 "B"s
    for i in 1:10
        vdb_insert!(table, "A$i", Dict("class" => "A"))
    end
    for i in 1:5
        vdb_insert!(table, "B$i", Dict("class" => "B"))
    end
    
    # Build superposition
    vdb_build_superposition!(table)
    
    # Measure resonance
    println("Resonance for A: ", vdb_resonance_query(table, "class", "A"))
    println("Resonance for B: ", vdb_resonance_query(table, "class", "B"))
    println("Resonance for C: ", vdb_resonance_query(table, "class", "C"))
    
    # Manual check
    col = table.columns[1]
    role = col.role
    target_A = encode(col.encoder, "A", dim)
    target_B = encode(col.encoder, "B", dim)
    
    # Row atom for A is bind(role, target_A)
    # Superposition is sum of 10*(bind(role, target_A)) + 5*(bind(role, target_B))
    # extracted = bind(superposition, role)
    # extracted = superposition .* role.vec (if bipolar)
    # extracted = 10 * (target_A * role * role) + 5 * (target_B * role * role)
    # extracted = 10 * target_A + 5 * target_B (since role * role = 1)
    
    # Similarity(extracted, target_A) = dot(10*target_A + 5*target_B, target_A) / (mag(10*target_A + 5*target_B) * mag(target_A))
    # dot = 10 * dim + 5 * (random overlap ≈ 0)
    # dot ≈ 10 * dim
    # mag(target_A) = sqrt(dim)
    # mag(10*A + 5*B) = sqrt(10^2 * dim + 5^2 * dim) = dim * sqrt(100+25) = sqrt(125*dim)
    # sim ≈ (10 * dim) / (sqrt(125*dim) * sqrt(dim)) = 10 / sqrt(125) ≈ 10 / 11.18 ≈ 0.89
    
    println("\nManual Debug:")
    ext = bind(table.superposition, role)
    println("Similarity(ext, target_A): ", similarity(ext, target_A))
    println("Similarity(ext, target_B): ", similarity(ext, target_B))
    
    # Check if role * role is Identity
    ident = bind(role, role)
    # In HRR, bind is element-wise mult for bipolar vectors.
    # a_i * a_i = 1 for a_i in {-1, 1}. So bind(a, a) is a vector of all 1s.
    # similarity(Value * Role * Role, Value) = similarity(Value * All1s, Value) = similarity(Value, Value) = 1.0
end

debug_resonance()
