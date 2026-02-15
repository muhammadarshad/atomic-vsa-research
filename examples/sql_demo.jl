#!/usr/bin/env julia

# ==============================================================================
# SQL DEMO — Real parsed queries, not fake comments
# ==============================================================================

include(joinpath(@__DIR__, "..", "src", "vsa_core.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_encoding.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_ingestion.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_query.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_discovery.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_datagen.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_vectordb.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_sql.jl"))

using Printf
using Dates

println("="^70)
println("VSA SQL DEMO — REAL PARSED QUERIES")
println("="^70)
println("Time: ", Dates.now())
println()

# Initialize engine
engine = VSAEngine(2048)

# --- Every query below is parsed by the REAL lexer + parser ---

println("─── CREATE TABLE ───────────────────────────────────")
sql!(engine, "CREATE TABLE patients (Age THERMO(20, 90), Gender CAT(Male, Female), SBP THERMO(80, 200), DBP THERMO(40, 130), HR THERMO(40, 160), Temperature THERMO(35, 42), Diagnosis CAT(Hypertension, Diabetes, Pneumonia, Healthy, Arrhythmia, COPD))")

println()
println("─── SHOW TABLES ────────────────────────────────────")
sql!(engine, "SHOW TABLES")

println()
println("─── INSERT INTO (batch) ────────────────────────────")

# Generate data and insert via SQL
data_dir = joinpath(@__DIR__, "..", "data")
mkpath(data_dir)
csv_path = joinpath(data_dir, "patients_100.csv")
generate_patients_csv(csv_path, 100)

lines = readlines(csv_path)
headers = strip.(split(lines[1], ','))

global inserted = 0
t_insert = @elapsed for i in 2:length(lines)
    line = strip(lines[i])
    isempty(line) && continue
    vals = strip.(split(line, ','))
    length(vals) != length(headers) && continue
    
    val_str = join(vals, ", ")
    sql!(engine, "INSERT INTO patients VALUES ($val_str)")
    global inserted += 1
end
println()
@printf("  ✓ Batch inserted %d records via SQL parser in %.3f seconds\n", inserted, t_insert)

println()
println("─── DESCRIBE ───────────────────────────────────────")
sql!(engine, "DESCRIBE patients")

println()
println("─── SELECT WHERE = (Exact Match via Index) ────────")
sql!(engine, "SELECT * FROM patients WHERE Diagnosis = 'Hypertension' LIMIT 5")

println()
println("─── SELECT WHERE > (Range Query via Thermometer) ──")
sql!(engine, "SELECT * FROM patients WHERE SBP > 150 LIMIT 5")

println()
println("─── SELECT SIMILAR TO (Cosine Search) ─────────────")
sql!(engine, "SELECT SIMILAR TO P001 FROM patients LIMIT 5")

println()
println("─── EXPLAIN (Query Plan) ──────────────────────────")
sql!(engine, "EXPLAIN SELECT * FROM patients WHERE Diagnosis = 'Hypertension'")

println()
println("─── DELETE ─────────────────────────────────────────")
sql!(engine, "DELETE FROM patients WHERE id = 'P001'")

println()
println("─── VACUUM ─────────────────────────────────────────")
sql!(engine, "VACUUM patients")

println()
println("─── SHOW TABLES (after operations) ────────────────")
sql!(engine, "SHOW TABLES")

println()
println("="^70)
println("ALL QUERIES PARSED BY REAL LEXER → AST → EXECUTOR")
println("="^70)
