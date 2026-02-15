#!/usr/bin/env julia

# ==============================================================================
# PATTERN MINING DEMO — Discovers things you didn't ask for
# ==============================================================================

include(joinpath(@__DIR__, "..", "src", "vsa_core.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_encoding.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_ingestion.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_query.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_discovery.jl"))
include(joinpath(@__DIR__, "..", "src", "vsa_datagen.jl"))

using Printf
using Dates

const DIM = 2048

println("="^70)
println("VSA PATTERN MINING — ALGEBRAIC DISCOVERY (ZERO TRAINING)")
println("="^70)
println("Time: ", Dates.now())
println()

# --- Ingest data ---
println("STEP 1: Ingest 200 patient records")
println("-"^70)

data_dir = joinpath(@__DIR__, "..", "data")
mkpath(data_dir)
csv_path = joinpath(data_dir, "patients_200.csv")
generate_patients_csv(csv_path, 200)

reg = VSARegistry()
db = VSADatabase(reg, DIM)

register_field!(db, "Age", ThermometerEncoder(reg, "Age", 20, 90; levels=70))
register_field!(db, "Gender", CategoricalEncoder(reg, "Gender", ["Male", "Female"]))
register_field!(db, "SBP", ThermometerEncoder(reg, "SBP", 80, 200; levels=120))
register_field!(db, "DBP", ThermometerEncoder(reg, "DBP", 40, 130; levels=90))
register_field!(db, "HR", ThermometerEncoder(reg, "HR", 40, 160; levels=120))
register_field!(db, "Temperature", ThermometerEncoder(reg, "Temperature", 35.0, 42.0; levels=70))
register_field!(db, "Diagnosis", CategoricalEncoder(reg, "Diagnosis",
    ["Hypertension", "Diabetes", "Pneumonia", "Healthy", "Arrhythmia", "COPD"]))

t_ingest = @elapsed n = ingest_csv!(db, csv_path; id_field="PatientID")
@printf("  ✓ Ingested %d records in %.3f seconds\n", n, t_ingest)

# =====================================================================
# MINING 1: ASSOCIATION RULES
# =====================================================================
println("\n" * "═"^70)
println("MINING 1: ASSOCIATION RULES")
println("  'IF X THEN Y' — discovered via superposition resonance")
println("═"^70)

t_rules = @elapsed rules = mine_association_rules(db; min_confidence=0.05)
@printf("  Found %d rules in %.3f seconds\n\n", length(rules), t_rules)

println("  Top 15 discovered rules:")
for (i, (ante, cons, conf)) in enumerate(rules[1:min(15, length(rules))])
    marker = conf > 0.3 ? "★" : " "
    @printf("  %s %2d. IF %-25s THEN %-25s  conf=%.4f\n", marker, i, ante, cons, conf)
end
println("\n  ★ = strong rule (confidence > 0.30)")

# =====================================================================
# MINING 2: FIELD CORRELATIONS
# =====================================================================
println("\n" * "═"^70)
println("MINING 2: FIELD CORRELATIONS")
println("  Which fields move together? (via joint extraction coherence)")
println("═"^70)

t_corr = @elapsed correlations = mine_field_correlations(db)
@printf("  Computed %d field pairs in %.3f seconds\n\n", length(correlations), t_corr)

for (f1, f2, coh) in correlations
    bar = repeat("█", round(Int, coh * 40))
    @printf("  %-15s × %-15s  %.4f  %s\n", f1, f2, coh, bar)
end

# =====================================================================
# MINING 3: CO-OCCURRENCE TABLE
# =====================================================================
println("\n" * "═"^70)
println("MINING 3: CO-OCCURRENCE TABLE")
println("  Gender × Diagnosis — how many of each combination?")
println("═"^70)

t_cooc = @elapsed cooc = mine_cooccurrence(db, "Gender", "Diagnosis")
@printf("  Found %d co-occurrences in %.3f seconds\n\n", length(cooc), t_cooc)

@printf("  %-12s %-20s  Count\n", "Gender", "Diagnosis")
@printf("  %-12s %-20s  -----\n", "------", "---------")
for (val_a, val_b, count) in cooc
    @printf("  %-12s %-20s  %d\n", val_a, val_b, count)
end

# =====================================================================
# MINING 4: POPULATION DRIFT
# =====================================================================
println("\n" * "═"^70)
println("MINING 4: POPULATION DRIFT DETECTION")
println("  Is the first half of records different from the second half?")
println("═"^70)

t_drift = @elapsed drift = detect_drift(db)
@printf("  Cross-similarity (first-half vs second-half): %.4f\n", drift)

if drift > 0.8
    println("  Status: NO DRIFT — population is homogeneous")
elseif drift > 0.5
    println("  Status: MILD DRIFT — some population shift detected")
else
    println("  Status: SIGNIFICANT DRIFT — population has changed")
end

# =====================================================================
# MINING 5: UNSUPERVISED CLUSTER DISCOVERY
# =====================================================================
println("\n" * "═"^70)
println("MINING 5: UNSUPERVISED CLUSTER DISCOVERY")
println("  Finding natural groups — no K, no K-means, no training")
println("═"^70)

t_clust = @elapsed clusters = discover_clusters(db; min_sim=0.75, min_size=3)
@printf("  Discovered %d natural clusters in %.3f seconds\n\n", length(clusters), t_clust)

for (ci, cluster) in enumerate(clusters)
    ids = [c[1] for c in cluster[1:min(5, length(cluster))]]
    avg_sim = sum(c[2] for c in cluster) / length(cluster)
    @printf("  Cluster %d: %d members, avg_sim=%.4f | %s%s\n", 
            ci, length(cluster), avg_sim, join(ids, ", "),
            length(cluster) > 5 ? ", ..." : "")
end

# =====================================================================
# MINING 6: ANOMALY DETECTION
# =====================================================================
println("\n" * "═"^70)
println("MINING 6: ANOMALY DETECTION")
println("  Records that don't fit the population signature")
println("═"^70)

t_anom = @elapsed anomalies, normals = detect_anomalies(db; threshold=0.15)
@printf("  Found %d anomalies, %d normal records in %.3f seconds\n\n", 
        length(anomalies), length(normals), t_anom)

if !isempty(anomalies)
    println("  Top anomalous records (most unusual first):")
    for (id, sim) in anomalies[1:min(10, length(anomalies))]
        @printf("    %s  pop_similarity=%.4f\n", id, sim)
    end
end

# =====================================================================
# MINING 7: CLUSTER COHERENCE
# =====================================================================
println("\n" * "═"^70)
println("MINING 7: CLUSTER COHERENCE")
println("  How similar are records within each diagnosis group?")
println("═"^70)

field_clusters = cluster_by_field(db, "Diagnosis")
for (cat, members) in field_clusters
    coh = measure_coherence(db, members[1:min(20, length(members))])
    bar = repeat("█", round(Int, coh * 40))
    @printf("  %-15s (%3d patients)  coherence=%.4f  %s\n", cat, length(members), coh, bar)
end

# =====================================================================
# SUMMARY
# =====================================================================
println("\n" * "="^70)
println("PATTERN MINING SUMMARY — ALL ALGEBRAIC, ZERO TRAINING")
println("="^70)
@printf("  Association Rules:     %d discovered\n", length(rules))
@printf("  Field Correlations:    %d pairs measured\n", length(correlations))
@printf("  Co-occurrences:        %d combinations found\n", length(cooc))
@printf("  Population Drift:      %.4f (%.0f%% stable)\n", drift, drift*100)
@printf("  Natural Clusters:      %d discovered\n", length(clusters))
@printf("  Anomalies:             %d detected\n", length(anomalies))
println("  Training Required:     ZERO")
println("  Neural Networks Used:  ZERO")
println("="^70)
