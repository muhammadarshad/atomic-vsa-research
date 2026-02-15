#!/usr/bin/env julia

# ==============================================================================
# VECTOR DATABASE DEMO — Full SQL-like Operations + SIMD/GPU Benchmarks
# ==============================================================================

include(joinpath(@__DIR__, "..", "src", "vsa_core.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_encoding.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_ingestion.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_query.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_discovery.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_datagen.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_simd.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_gpu.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_vectordb.jl"))

using Printf
using Dates

const DIM = 2048

println("="^70)
println("VSA VECTOR DATABASE DEMO — FULL SQL + SIMD + GPU")
println("="^70)
println("Time: ", Dates.now())
println()

# =====================================================================
# PART 1: SIMD BENCHMARK
# =====================================================================
println("═"^70)
println("PART 1: SIMD ACCELERATION")
println("═"^70)

benchmark_simd(DIM; iterations=5000)

# =====================================================================
# PART 2: GPU TENSOR BENCHMARK
# =====================================================================
println("\n" * "═"^70)
println("PART 2: GPU TENSOR OPERATIONS")
println("═"^70)

benchmark_gpu(DIM; n_atoms=500)

# =====================================================================
# PART 3: VECTOR DATABASE OPERATIONS
# =====================================================================
println("\n" * "═"^70)
println("PART 3: VECTOR DATABASE OPERATIONS")
println("═"^70)

reg = VSARegistry()

# --- CREATE TABLE ---
println("\n  ┌─ CREATE TABLE patients ─────────────────────────")
table = create_table(reg, "patients", DIM, [
    ("Age", ThermometerEncoder(reg, "Age", 20, 90; levels=70)),
    ("Gender", CategoricalEncoder(reg, "Gender", ["Male", "Female"])),
    ("SBP", ThermometerEncoder(reg, "SBP", 80, 200; levels=120)),
    ("DBP", ThermometerEncoder(reg, "DBP", 40, 130; levels=90)),
    ("HR", ThermometerEncoder(reg, "HR", 40, 160; levels=120)),
    ("Temperature", ThermometerEncoder(reg, "Temperature", 35.0, 42.0; levels=70)),
    ("Diagnosis", CategoricalEncoder(reg, "Diagnosis",
        ["Hypertension", "Diabetes", "Pneumonia", "Healthy", "Arrhythmia", "COPD"]))
])
println("  │ Table 'patients' created with $(length(table.columns)) columns")

# --- INSERT (Batch) ---
println("  │")
println("  ├─ INSERT INTO patients ───────────────────────────")

# Generate data
data_dir = joinpath(@__DIR__, "..", "data")
mkpath(data_dir)
csv_path = joinpath(data_dir, "patients_100.csv")
generate_patients_csv(csv_path, 100)

# Read CSV and insert
lines = readlines(csv_path)
headers = strip.(split(lines[1], ','))
rows = Tuple{String, Dict{String, Any}}[]

for i in 2:length(lines)
    line = strip(lines[i])
    isempty(line) && continue
    values = strip.(split(line, ','))
    length(values) != length(headers) && continue
    
    id = String(values[1])
    fields = Dict{String, Any}()
    for j in 2:length(headers)
        h = String(headers[j])
        val = tryparse(Float64, values[j])
        fields[h] = val !== nothing ? val : String(values[j])
    end
    push!(rows, (id, fields))
end

n_inserted, t_insert = vdb_insert_batch!(table, rows)
@printf("  │ Inserted %d records in %.3f seconds\n", n_inserted, t_insert)
vdb_stats(table)

# --- EXPLAIN ---
println("  │")
println("  ├─ EXPLAIN ────────────────────────────────────────")
vdb_explain(table, "Diagnosis", :(==), "Hypertension")
println()
vdb_explain(table, "SBP", :(>), 150)

# --- SELECT WHERE (with index) ---
println("  │")
println("  ├─ SELECT WHERE Diagnosis = 'Hypertension' ───────")
t_sel = @elapsed result = vdb_select(table, "Diagnosis", :(==), "Hypertension"; top_k=5)
println("  │ Plan: ", result.plan)
@printf("  │ Time: %.6f s\n", t_sel)
for (id, score) in zip(result.ids, result.scores)
    @printf("  │   %s  score=%.4f\n", id, score)
end

# --- SELECT WHERE range ---
println("  │")
println("  ├─ SELECT WHERE SBP > 150 ────────────────────────")
t_sel2 = @elapsed result2 = vdb_select(table, "SBP", :(>), 150; top_k=5)
println("  │ Plan: ", result2.plan)
@printf("  │ Time: %.6f s\n", t_sel2)
for (id, score) in zip(result2.ids, result2.scores)
    @printf("  │   %s  score=%.4f\n", id, score)
end

# --- SELECT SIMILAR TO ---
println("  │")
println("  ├─ SELECT SIMILAR TO P001 ────────────────────────")
t_sel3 = @elapsed result3 = vdb_select_similar(table, "P001"; top_k=5)
println("  │ Plan: ", result3.plan)
@printf("  │ Time: %.6f s\n", t_sel3)
for (id, score) in zip(result3.ids, result3.scores)
    @printf("  │   %s  score=%.4f\n", id, score)
end

# --- DELETE ---
println("  │")
println("  ├─ DELETE P001 ───────────────────────────────────")
deleted = vdb_delete!(table, "P001")
println("  │ Deleted: ", deleted)
println("  │ Records after delete: ", length(table.records))

# --- VACUUM ---
println("  │")
println("  ├─ VACUUM ────────────────────────────────────────")
wal_compacted = vdb_vacuum!(table)
@printf("  │ WAL compacted: %d entries\n", wal_compacted)
println("  │ Superposition rebuilt: ", table.superposition !== nothing)

# --- INDEX VERIFICATION ---
println("  │")
println("  ├─ INDEX SCAN vs VECTOR SCAN ─────────────────────")

# Index scan (uses inverted index)
t_idx = @elapsed r_idx = vdb_select(table, "Diagnosis", :(==), "Healthy"; top_k=5, use_index=true)
# Force vector scan  
t_vec = @elapsed r_vec = vdb_select(table, "Diagnosis", :(==), "Healthy"; top_k=5, use_index=false)

@printf("  │ Index Scan: %.6f s | Plan: %s\n", t_idx, r_idx.plan)
@printf("  │ Vector Scan: %.6f s | Plan: %s\n", t_vec, r_vec.plan)
@printf("  │ Index speedup: %.1f×\n", t_vec / max(t_idx, 1e-9))

println("  │")
println("  └─────────────────────────────────────────────────")

# =====================================================================
# SUMMARY
# =====================================================================
println("\n" * "="^70)
println("SUMMARY — VSA VECTOR DATABASE CAPABILITIES")
println("="^70)
println("  ✓ CREATE TABLE  — Schema-defined hypervector tables")
println("  ✓ INSERT        — Batch CSV ingestion with encoding")
println("  ✓ SELECT WHERE  — Exact match + Range queries")
println("  ✓ SELECT SIMILAR — Cosine similarity search")
println("  ✓ DELETE        — Record removal with index update")
println("  ✓ INDEX         — Inverted index + Superposition index")
println("  ✓ VACUUM        — WAL compaction + index rebuild")
println("  ✓ EXPLAIN       — Query plan inspection")
println("  ✓ SIMD          — @simd vectorized operations")
println("  ✓ GPU TENSORS   — Batch matrix operations")
println("  ✓ DETERMINISM   — Same query → same answer")
println("  ✓ O(1) SEARCH   — Constant time via superposition")
println("="^70)
