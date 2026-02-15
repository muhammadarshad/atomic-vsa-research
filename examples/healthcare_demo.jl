#!/usr/bin/env julia

# ==============================================================================
# HEALTHCARE DEMO — UCI Heart Disease Dataset (303 real patients)
# Source: UCI ML Repository (Cleveland)
# Fields: age, sex, chest_pain, resting_bp, cholesterol, fasting_bs,
#         rest_ecg, max_hr, exercise_angina, oldpeak, slope, ca, thal, target
# ==============================================================================

include(joinpath(@__DIR__, "..", "src", "vsa_core.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_encoding.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_ingestion.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_query.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_discovery.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_simd.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_gpu.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_download.jl"))

using Printf
using Dates

const DIM = 2048

println("="^70)
println("VSA HEALTHCARE DEMO — UCI HEART DISEASE (303 REAL PATIENTS)")
println("="^70)
println("Time: ", Dates.now())
println("Source: UCI Machine Learning Repository (Cleveland)")
println()

# =====================================================================
# STEP 1: Download real dataset
# =====================================================================
data_dir = joinpath(@__DIR__, "..", "data")
csv_path = download_dataset("heart_disease", data_dir)
csv_path === nothing && error("Failed to download dataset")

# =====================================================================
# STEP 2: Configure schema and ingest
# =====================================================================
println("\nSTEP 2: Schema configuration and ingestion")
println("-"^70)

# UCI Heart Disease features:
# age, sex(0/1), cp(0-3), trestbps, chol, fbs(0/1), restecg(0-2),
# thalach, exang(0/1), oldpeak, slope(0-2), ca(0-4), thal(0-3), target(0/1)

reg = VSARegistry()
db = VSADatabase(reg, DIM)

register_field!(db, "age", ThermometerEncoder(reg, "age", 20, 80; levels=60))
register_field!(db, "sex", CategoricalEncoder(reg, "sex", ["0", "1"]))
register_field!(db, "cp", CategoricalEncoder(reg, "cp", ["0", "1", "2", "3"]))
register_field!(db, "trestbps", ThermometerEncoder(reg, "trestbps", 80, 200; levels=120))
register_field!(db, "chol", ThermometerEncoder(reg, "chol", 100, 600; levels=100))
register_field!(db, "fbs", CategoricalEncoder(reg, "fbs", ["0", "1"]))
register_field!(db, "restecg", CategoricalEncoder(reg, "restecg", ["0", "1", "2"]))
register_field!(db, "thalach", ThermometerEncoder(reg, "thalach", 70, 210; levels=140))
register_field!(db, "exang", CategoricalEncoder(reg, "exang", ["0", "1"]))
register_field!(db, "oldpeak", ThermometerEncoder(reg, "oldpeak", 0.0, 7.0; levels=70))
register_field!(db, "slope", CategoricalEncoder(reg, "slope", ["0", "1", "2"]))
register_field!(db, "ca", CategoricalEncoder(reg, "ca", ["0", "1", "2", "3", "4"]))
register_field!(db, "thal", CategoricalEncoder(reg, "thal", ["0", "1", "2", "3"]))
register_field!(db, "target", CategoricalEncoder(reg, "target", ["0", "1"]))

t_ingest = @elapsed n = ingest_csv!(db, csv_path; id_field="")
@printf("  ✓ Ingested %d real patient records in %.3f seconds\n", n, t_ingest)
@printf("  Fields:    %d clinical features\n", length(db.encoders))
@printf("  Dimension: %d\n", db.dim)

# =====================================================================
# STEP 3: Encoding proof — blood pressure & cholesterol
# =====================================================================
println("\n" * "="^70)
println("STEP 3: ENCODING PROOF — Clinical Feature Similarity")
println("="^70)

bp_enc = db.encoders["trestbps"]
if bp_enc isa ThermometerEncoder
    bp120 = encode(bp_enc, 120, DIM)
    bp122 = encode(bp_enc, 122, DIM)
    bp180 = encode(bp_enc, 180, DIM)
    @printf("  Sim(BP=120, BP=122) = %.4f  ← Close = similar\n", similarity(bp120, bp122))
    @printf("  Sim(BP=120, BP=180) = %.4f  ← Far = dissimilar\n", similarity(bp120, bp180))
end

chol_enc = db.encoders["chol"]
if chol_enc isa ThermometerEncoder
    ch200 = encode(chol_enc, 200, DIM)
    ch205 = encode(chol_enc, 205, DIM)
    ch400 = encode(chol_enc, 400, DIM)
    @printf("  Sim(Chol=200, Chol=205) = %.4f\n", similarity(ch200, ch205))
    @printf("  Sim(Chol=200, Chol=400) = %.4f\n", similarity(ch200, ch400))
end

# =====================================================================
# STEP 4: Semantic queries on REAL patient data
# =====================================================================
println("\n" * "="^70)
println("STEP 4: SEMANTIC QUERIES ON REAL PATIENTS")
println("="^70)

println("\n  Query: Patients with heart disease (target=1)")
t1 = @elapsed r1 = query_exact(db, "target", "1"; top_k=5)
for (id, score) in r1
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t1)

println("\n  Query: Patients with chest pain type 0 (typical angina)")
t2 = @elapsed r2 = query_exact(db, "cp", "0"; top_k=5)
for (id, score) in r2
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t2)

println("\n  Query: Patients with high resting BP > 160")
t3 = @elapsed r3 = query_range_gt(db, "trestbps", 160; top_k=5)
for (id, score) in r3
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t3)

println("\n  Query: Patients similar to R1 (first patient)")
t4 = @elapsed r4 = query_similar(db, "R1"; top_k=5)
for (id, score) in r4
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t4)

# =====================================================================
# STEP 5: Pattern mining on REAL data
# =====================================================================
println("\n" * "="^70)
println("STEP 5: PATTERN MINING ON REAL HEART DISEASE DATA")
println("="^70)

# Association rules
println("\n  Association Rules (IF X THEN Y):")
t_rules = @elapsed rules = mine_association_rules(db; min_confidence=0.05)
@printf("  Found %d rules in %.3f seconds\n", length(rules), t_rules)
for (i, (ante, cons, conf)) in enumerate(rules[1:min(10, length(rules))])
    @printf("    %2d. IF %-20s THEN %-20s conf=%.4f\n", i, ante, cons, conf)
end

# Co-occurrence: sex × target
println("\n  Co-occurrence: Sex × Heart Disease:")
cooc = mine_cooccurrence(db, "sex", "target")
@printf("    %-8s %-10s Count\n", "Sex", "Disease")
for (val_a, val_b, count) in cooc
    sex_label = val_a == "1" ? "Male" : "Female"
    target_label = val_b == "1" ? "Yes" : "No"
    @printf("    %-8s %-10s %d\n", sex_label, target_label, count)
end

# Clustering
println("\n  Unsupervised Clustering:")
t_clust = @elapsed clusters = discover_clusters(db; min_sim=0.7, min_size=3)
@printf("  Found %d natural clusters in %.3f seconds\n", length(clusters), t_clust)
for (ci, cluster) in enumerate(clusters[1:min(5, length(clusters))])
    @printf("    Cluster %d: %d patients, avg_sim=%.4f\n", ci, length(cluster),
            sum(c[2] for c in cluster)/length(cluster))
end

# Coherence by target
println("\n  Cluster Coherence by Diagnosis:")
field_clusters = cluster_by_field(db, "target")
for (cat, members) in field_clusters
    label = cat == "1" ? "Heart Disease" : "No Disease"
    coh = measure_coherence(db, members[1:min(20, length(members))])
    @printf("    %-15s (%3d patients)  coherence=%.4f\n", label, length(members), coh)
end

# =====================================================================
# STEP 6: Performance
# =====================================================================
println("\n" * "="^70)
println("STEP 6: PERFORMANCE ON 303 REAL RECORDS")
println("="^70)

# SIMD benchmark
println("\n  SIMD Bind speedup:")
a_s = SingleData(Vector{Float32}(rand([-1.0, 1.0], DIM)))
b_s = SingleData(Vector{Float32}(rand([-1.0, 1.0], DIM)))
for _ in 1:100; simd_bind(a_s, b_s); bind(Atom(a_s), Atom(b_s)); end
t_scalar = @elapsed for _ in 1:5000; bind(Atom(a_s), Atom(b_s)); end
t_simd_v = @elapsed for _ in 1:5000; simd_bind(a_s, b_s); end
@printf("    Scalar: %.3f μs/op | SIMD: %.3f μs/op | Speedup: %.2f×\n",
        t_scalar/5000*1e6, t_simd_v/5000*1e6, t_scalar/t_simd_v)

# GPU tensor batch
println("\n  GPU Tensor batch similarity (1 vs 303):")
atoms = db.records
tensor = AtomTensor(atoms)
query = atoms[1]
for _ in 1:10; batch_similarity(tensor, query); end
t_tensor = @elapsed for _ in 1:100; batch_similarity(tensor, query); end
@printf("    303 patients: %.3f ms/query (tensor batch)\n", t_tensor/100*1000)

# O(1) proof
println("\n  O(1) Complexity:")
build_superposition!(db)
for sz in [10, 50, 100, 303]
    sub_atoms = db.records[1:min(sz, length(db.records))]
    super = bundle(sub_atoms)
    query_atom = sub_atoms[1]
    # Warmup
    for _ in 1:100; similarity(query_atom, super); end
    t = @elapsed for _ in 1:10000; similarity(query_atom, super); end
    @printf("    N=%-5d  %.4f μs/query  O(1)\n", sz, t/10000*1e6)
end

# Determinism
println("\n  Determinism Proof:")
identical, run1, run2 = prove_determinism(db, "target", "1")
println("  Identical results: ", identical ? "✓ YES" : "✗ NO")

println("\n" * "="^70)
println("HEALTHCARE DEMO COMPLETE — 303 REAL UCI PATIENTS")
println("="^70)
