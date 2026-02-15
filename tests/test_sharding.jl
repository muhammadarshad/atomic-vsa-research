using Printf
using Dates
include("src/vsa_core.jl")
include("src/vsa_gpu.jl")
include("src/vsa_encoding.jl")
include("src/vsa_vectordb.jl")
include("src/vsa_sharding.jl")

function test_sharding_scale()
    println("="^70)
    println("  PHASE G: SHARDED VSA SCALE TEST (Scaling to 100k+)")
    println("  Threads: $(Threads.nthreads())")
    println("="^70)
    
    RAM_DIM = 10048
    NUM_SHARDS = 4
    REG = VSARegistry()
    
    # 1. Setup Sharded Table
    schema = [
        ("id", CategoricalEncoder(REG, "id", String[])),
        ("category", CategoricalEncoder(REG, "cat", ["A", "B", "C", "D", "E"]))
    ]
    
    stable = ShardedTable("large_medical_kb", NUM_SHARDS, REG, RAM_DIM, schema)
    
    # 2. Bulk Sharded Ingestion
    N = 100_000
    println("─── SECTION 1: SHARDED INGESTION (N=$N) ──────────")
    t_ingest = @elapsed begin
        for i in 1:N
            id = "REC_$i"
            cat = rand(["A", "B", "C", "D", "E"])
            sharded_insert!(stable, id, Dict("id" => id, "category" => cat))
            
            if i % 25000 == 0
                println("  Ingested $i records...")
            end
        end
    end
    @printf("  Total Ingestion Time: %.3f s (%.2f records/sec)\n", t_ingest, N / t_ingest)
    
    # 3. Parallel Holographic Scan
    println()
    println("─── SECTION 2: PARALLEL MANIFOLD SCAN ──────────────")
    # We query for records in Category 'B'
    t_query = @elapsed begin
        result = sharded_select(stable, "category", :(==), "B"; top_k=10)
    end
    
    println("  Query Result (Parallel Map-Reduce):")
    for (i, (id, score)) in enumerate(zip(result.ids, result.scores))
        @printf("    %d. %-15s score=%.4f\n", i, id, score)
    end
    @printf("  Parallel Query Latency: %.3f ms (across %d records in %d shards)\n", 
            t_query * 1000, N, NUM_SHARDS)
    
    # 4. Global Resonance
    println()
    println("─── SECTION 3: GLOBAL RESONANCE ──────────────────")
    t_res = @elapsed begin
        r_b = global_resonance_query(stable, "category", "B")
    end
    @printf("  Resonance for Category 'B': %.4f (Time: %.3f ms)\n", r_b, t_res * 1000)
    
    r_nan = global_resonance_query(stable, "category", "Unknown")
    @printf("  Resonance for 'Unknown':    %.4f\n", r_nan)
end

# Set threads if possible (Julia env should have them)
test_sharding_scale()
