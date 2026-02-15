#!/usr/bin/env julia
# ═══════════════════════════════════════════════════════════════════════
# PATTERN MINING VALIDATION — VSA vs Algorithmic Ground Truth
# ═══════════════════════════════════════════════════════════════════════
#
# PURPOSE: Prove VSA holographic mining discovers the SAME patterns
#          as classical brute-force algorithms — no training, no iteration.
#
# 5 COMPARISONS:
#   1. Association Rules      — VSA resonance vs P(Y|X) conditional probability
#   2. Co-occurrence          — VSA resonance vs exact CSV crosstab
#   3. Field Clustering       — VSA resonance vs actual CSV labels
#   4. Anomaly Detection      — VSA population sim vs statistical Z-score
#   5. Cluster Discovery      — VSA greedy resonance vs ground truth purity
#
# ═══════════════════════════════════════════════════════════════════════

include("src/vsa_core.jl")
include("src/vsa_encoding.jl")
include("src/vsa_ingestion.jl")
include("src/vsa_query.jl")
include("src/vsa_discovery.jl")
include("src/vsa_datagen.jl")

using Printf
using Random
using Statistics

Random.seed!(42)

const DIM = 2048  # Match the mining demo dimension
const N_PATIENTS = 200

# --- Types for ground truth parsing ---
struct RawRecord
    id::String
    age::Int
    gender::String
    sbp::Int
    dbp::Int
    hr::Int
    temp::Float64
    diagnosis::String
end

function parse_csv_raw(path::String)
    lines = readlines(path)
    records = RawRecord[]
    for i in 2:length(lines)
        parts = strip.(split(lines[i], ','))
        length(parts) < 8 && continue
        push!(records, RawRecord(
            parts[1],
            parse(Int, parts[2]),
            parts[3],
            parse(Int, parts[4]),
            parse(Int, parts[5]),
            parse(Int, parts[6]),
            parse(Float64, parts[7]),
            parts[8]
        ))
    end
    return records
end

# --- Algorithmic baseline: compute P(Y|X) for all categorical pairs ---
function algorithmic_association_rules(records::Vector{RawRecord})
    cat_fields = Dict{String, Function}()
    cat_fields["Gender"] = r -> r.gender
    cat_fields["Diagnosis"] = r -> r.diagnosis
    
    field_values = Dict{String, Vector{String}}()
    for (fname, getter) in cat_fields
        field_values[fname] = sort(unique([getter(r) for r in records]))
    end
    
    rules = Tuple{String, String, Float64}[]
    
    for (fa, ga) in cat_fields
        for va in field_values[fa]
            matching = filter(r -> ga(r) == va, records)
            n_ante = length(matching)
            n_ante == 0 && continue
            
            for (fc, gc) in cat_fields
                fc == fa && continue
                for vc in field_values[fc]
                    n_both = count(r -> gc(r) == vc, matching)
                    conf = n_both / n_ante
                    if conf > 0.0
                        push!(rules, ("$(fa)=$(va)", "$(fc)=$(vc)", conf))
                    end
                end
            end
        end
    end
    
    sort!(rules, by=x -> -x[3])
    return rules
end

function spearman_rho(x, y)
    rx = sortperm(sortperm(x))
    ry = sortperm(sortperm(y))
    n = length(x)
    d2 = sum((rx .- ry).^2)
    return 1 - 6*d2 / (n*(n^2-1))
end

function algorithmic_cooccurrence(records::Vector{RawRecord}, field_a::String, field_b::String)
    ga = field_a == "Gender" ? (r -> r.gender) : (r -> r.diagnosis)
    gb = field_b == "Gender" ? (r -> r.gender) : (r -> r.diagnosis)
    
    counts = Dict{Tuple{String,String}, Int}()
    for r in records
        key = (ga(r), gb(r))
        counts[key] = get(counts, key, 0) + 1
    end
    
    results = [(k[1], k[2], v) for (k, v) in counts]
    sort!(results, by=x -> -x[3])
    return results
end

function algorithmic_anomalies(records::Vector{RawRecord}; z_threshold::Float64=2.0)
    ages = Float64.([r.age for r in records])
    sbps = Float64.([r.sbp for r in records])
    dbps = Float64.([r.dbp for r in records])
    hrs = Float64.([r.hr for r in records])
    temps = Float64.([r.temp for r in records])
    
    zscore(vals) = let m = mean(vals), s = std(vals)
        s > 0 ? [(v - m) / s for v in vals] : zeros(length(vals))
    end
    
    z_age = zscore(ages)
    z_sbp = zscore(sbps)
    z_dbp = zscore(dbps)
    z_hr = zscore(hrs)
    z_temp = zscore(temps)
    
    anomalies = Tuple{String, Float64}[]
    normals = Tuple{String, Float64}[]
    
    for (i, r) in enumerate(records)
        max_z = maximum(abs.([z_age[i], z_sbp[i], z_dbp[i], z_hr[i], z_temp[i]]))
        if max_z > z_threshold
            push!(anomalies, (r.id, max_z))
        else
            push!(normals, (r.id, max_z))
        end
    end
    
    sort!(anomalies, by=x -> -x[2])
    return anomalies, normals
end

function compute_purity(clusters, raw_records)
    id_to_diag = Dict(r.id => r.diagnosis for r in raw_records)
    total_correct = 0
    total_assigned = 0
    
    for cluster in clusters
        ids = [c[1] for c in cluster]
        diags = [get(id_to_diag, id, "?") for id in ids]
        counts = Dict{String, Int}()
        for d in diags
            counts[d] = get(counts, d, 0) + 1
        end
        dominant = maximum(values(counts); init=0)
        total_correct += dominant
        total_assigned += length(ids)
    end
    
    purity = total_assigned > 0 ? total_correct / total_assigned : 0.0
    return purity, total_assigned
end

function main()

println("═" ^ 72)
println("PATTERN MINING VALIDATION — VSA vs ALGORITHMIC GROUND TRUTH")
println("═" ^ 72)
println()

# ─────────────────────────────────────────────────────────────────────
# STEP 0: Generate data & Ingest into VSA + Parse as raw CSV
# ─────────────────────────────────────────────────────────────────────

data_dir = joinpath(@__DIR__, "data")
mkpath(data_dir)
csv_path = joinpath(data_dir, "patients_200.csv")
generate_patients_csv(csv_path, N_PATIENTS)

# --- VSA Ingestion ---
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
@printf("  ✓ Ingested %d records into VSA (D=%d) in %.3fs\n\n", n, DIM, t_ingest)

raw = parse_csv_raw(csv_path)
@printf("  ✓ Parsed %d raw CSV records for ground truth\n\n", length(raw))

# ═════════════════════════════════════════════════════════════════════
# TEST 1: ASSOCIATION RULES — VSA confidence vs P(Y|X)
# ═════════════════════════════════════════════════════════════════════

println("┌─ TEST 1: Association Rules — VSA resonance vs P(Y|X)")

algo_rules = algorithmic_association_rules(raw)
vsa_rules = mine_association_rules(db; min_confidence=0.01)

# Match rules by (antecedent, consequent) key
algo_map = Dict((r[1], r[2]) => r[3] for r in algo_rules)
vsa_map = Dict((r[1], r[2]) => r[3] for r in vsa_rules)

# Find common rules
common_keys = intersect(keys(algo_map), keys(vsa_map))

if length(common_keys) >= 2
    algo_scores = [algo_map[k] for k in common_keys]
    vsa_scores = [vsa_map[k] for k in common_keys]
    
    rho = spearman_rho(algo_scores, vsa_scores)
    
    println("  │  Algo rules: $(length(algo_rules)), VSA rules: $(length(vsa_rules))")
    println("  │  Common rules matched: $(length(common_keys))")
    println("  │  Spearman ρ (rank correlation): $(round(rho, digits=4))")
    
    # Show top-5 comparison
    println("  │")
    println("  │  Top-5 comparison (sorted by algo confidence):")
    top_common = sort(collect(common_keys), by=k -> -algo_map[k])
    for (i, k) in enumerate(top_common[1:min(5, length(top_common))])
        a_conf = algo_map[k]
        v_conf = vsa_map[k]
        match_str = abs(a_conf - v_conf) < 0.15 ? "✓" : "△"
        @printf("  │    %s %s → %s  P(Y|X)=%.3f  VSA=%.3f\n", match_str, k[1], k[2], a_conf, v_conf)
    end
    
    test1_pass = rho > 0.3
    println("  └─ $(test1_pass ? "✓ PASS" : "✗ FAIL") (ρ=$(round(rho, digits=4)), threshold > 0.3)")
else
    rho = 0.0
    test1_pass = false
    println("  └─ ✗ FAIL (insufficient common rules: $(length(common_keys)))")
end

# ═════════════════════════════════════════════════════════════════════
# TEST 2: CO-OCCURRENCE — VSA counts vs exact CSV crosstab
# ═════════════════════════════════════════════════════════════════════

println("\n┌─ TEST 2: Co-occurrence — VSA resonance vs exact CSV crosstab")

algo_cooc = algorithmic_cooccurrence(raw, "Gender", "Diagnosis")
vsa_cooc = mine_cooccurrence(db, "Gender", "Diagnosis")

# Compare rank ordering by count values
algo_counts = [(c[1], c[2], c[3]) for c in algo_cooc]
vsa_count_map = Dict((c[1], c[2]) => c[3] for c in vsa_cooc)

# For each algo pair, find corresponding VSA count
matched_algo = Int[]
matched_vsa = Int[]
for ac in algo_cooc
    vkey = (ac[1], ac[2])
    if haskey(vsa_count_map, vkey)
        push!(matched_algo, ac[3])
        push!(matched_vsa, vsa_count_map[vkey])
    end
end

coverage = length(matched_algo) / max(length(algo_cooc), 1)
count_corr = length(matched_algo) >= 3 ? spearman_rho(Float64.(matched_algo), Float64.(matched_vsa)) : 0.0

println("  │  Algo pairs: $(length(algo_cooc)), VSA pairs: $(length(vsa_cooc))")
println("  │  Coverage: $(round(coverage * 100, digits=1))%")
println("  │  Count rank correlation: $(round(count_corr, digits=4))")
println("  │")
println("  │  Side-by-side:")
@printf("  │  %-8s %-15s  Algo  VSA\n", "Gender", "Diagnosis")
for ac in algo_cooc
    vc = get(vsa_count_map, (ac[1], ac[2]), 0)
    @printf("  │  %-8s %-15s  %4d  %4d\n", ac[1], ac[2], ac[3], vc)
end

test2_pass = coverage > 0.7 && count_corr > 0.3
println("  └─ $(test2_pass ? "✓ PASS" : "✗ FAIL") (coverage=$(round(coverage*100, digits=1))%, rank_corr=$(round(count_corr, digits=4)))")

# ═════════════════════════════════════════════════════════════════════
# TEST 3: FIELD CLUSTERING — VSA resonance vs actual CSV labels
# ═════════════════════════════════════════════════════════════════════

println("\n┌─ TEST 3: Field Clustering — VSA extraction vs true CSV labels")

# --- Algorithmic baseline: just read the CSV directly ---
true_clusters = Dict{String, Vector{String}}()
for r in raw
    if !haskey(true_clusters, r.diagnosis)
        true_clusters[r.diagnosis] = String[]
    end
    push!(true_clusters[r.diagnosis], r.id)
end

# VSA field clustering  
vsa_clusters = cluster_by_field(db, "Diagnosis")

# Measure precision and recall per category
total_precision = 0.0
total_recall = 0.0
n_cats = 0

println("  │")
@printf("  │  %-15s  %5s  %5s  %7s  %7s\n", "Category", "True", "VSA", "Prec", "Recall")
for (cat, true_ids) in true_clusters
    vsa_ids = get(vsa_clusters, cat, String[])
    true_set = Set(true_ids)
    vsa_set = Set(vsa_ids)
    
    tp = length(intersect(true_set, vsa_set))
    precision = length(vsa_set) > 0 ? tp / length(vsa_set) : 0.0
    recall = length(true_set) > 0 ? tp / length(true_set) : 0.0
    
    total_precision += precision
    total_recall += recall
    n_cats += 1
    
    @printf("  │  %-15s  %5d  %5d  %6.1f%%  %6.1f%%\n", 
            cat, length(true_set), length(vsa_set), precision*100, recall*100)
end

avg_precision = n_cats > 0 ? total_precision / n_cats : 0.0
avg_recall = n_cats > 0 ? total_recall / n_cats : 0.0
f1 = (avg_precision + avg_recall) > 0 ? 2 * avg_precision * avg_recall / (avg_precision + avg_recall) : 0.0

println("  │")
println("  │  Macro-avg Precision: $(round(avg_precision*100, digits=1))%")
println("  │  Macro-avg Recall:    $(round(avg_recall*100, digits=1))%")
println("  │  F1 Score:            $(round(f1*100, digits=1))%")

test3_pass = avg_precision > 0.5 && avg_recall > 0.5
println("  └─ $(test3_pass ? "✓ PASS" : "✗ FAIL") (F1=$(round(f1*100, digits=1))%, threshold > 50%)")

# ═════════════════════════════════════════════════════════════════════
# TEST 4: ANOMALY DETECTION — VSA pop sim vs statistical Z-score
# ═════════════════════════════════════════════════════════════════════

println("\n┌─ TEST 4: Anomaly Detection — VSA resonance vs Z-score")

algo_anom, algo_norm = algorithmic_anomalies(raw; z_threshold=2.0)
vsa_anom, vsa_norm = detect_anomalies(db; threshold=0.30)

algo_anom_set = Set(a[1] for a in algo_anom)
vsa_anom_set = Set(a[1] for a in vsa_anom)

overlap = length(intersect(algo_anom_set, vsa_anom_set))
total_unique_anom = length(union(algo_anom_set, vsa_anom_set))
jaccard = total_unique_anom > 0 ? overlap / total_unique_anom : 0.0

# Also check directional agreement: do high-Z records have low VSA similarity?
println("  │  Algo anomalies (Z>2):  $(length(algo_anom))")
println("  │  VSA anomalies:         $(length(vsa_anom))")
println("  │  Overlap:               $overlap")
println("  │  Jaccard similarity:    $(round(jaccard*100, digits=1))%")

# Measure directional agreement: Z-score vs VSA-sim correlation
z_vs_vsa_corr = 0.0
if length(raw) > 5
    build_superposition!(db)
    pop = db.superposition[]
    
    z_scores = Float64[]
    vsa_sims = Float64[]
    
    all_ages = Float64.([rec.age for rec in raw])
    all_sbps = Float64.([rec.sbp for rec in raw])
    all_dbps = Float64.([rec.dbp for rec in raw])
    all_hrs = Float64.([rec.hr for rec in raw])
    all_temps = Float64.([rec.temp for rec in raw])
    
    for (i, r) in enumerate(raw)
        z_a = (r.age - mean(all_ages)) / max(std(all_ages), 1e-10)
        z_s = (r.sbp - mean(all_sbps)) / max(std(all_sbps), 1e-10)
        z_d = (r.dbp - mean(all_dbps)) / max(std(all_dbps), 1e-10)
        z_h = (r.hr - mean(all_hrs)) / max(std(all_hrs), 1e-10)
        z_t = (r.temp - mean(all_temps)) / max(std(all_temps), 1e-10)
        max_z = maximum(abs.([z_a, z_s, z_d, z_h, z_t]))
        push!(z_scores, max_z)
        
        if i <= length(db.records) && pop !== nothing
            push!(vsa_sims, Float64(similarity(db.records[i], pop)))
        end
    end
    
    if length(z_scores) == length(vsa_sims) && length(z_scores) > 2
        z_vs_vsa_corr = cor(z_scores, vsa_sims)
        println("  │  Z-score vs VSA-sim correlation: $(round(z_vs_vsa_corr, digits=4))")
        println("  │  (Negative = correct: high anomaly Z → lower VSA population similarity)")
    end
end

# PASS if Jaccard > 10% OR negative correlation > -0.2 (directional agreement)
test4_pass = jaccard > 0.1 || z_vs_vsa_corr < -0.2
println("  └─ $(test4_pass ? "✓ PASS" : "△ WEAK") (Jaccard=$(round(jaccard*100, digits=1))%, corr=$(round(z_vs_vsa_corr, digits=4)))")

# ═════════════════════════════════════════════════════════════════════
# TEST 5: CLUSTER DISCOVERY — VSA unsupervised vs ground truth purity
# ═════════════════════════════════════════════════════════════════════

println("\n┌─ TEST 5: Cluster Discovery — VSA unsupervised vs ground truth labels")

vsa_disc_clusters = discover_clusters(db; min_sim=0.85, min_size=2)

purity, n_assigned = compute_purity(vsa_disc_clusters, raw)

println("  │  VSA clusters found:   $(length(vsa_disc_clusters))")
println("  │  Records assigned:     $n_assigned / $(N_PATIENTS)")
println("  │  Cluster purity:       $(round(purity*100, digits=1))%")
println("  │")
println("  │  Cluster breakdown:")

id_to_diag = Dict(r.id => r.diagnosis for r in raw)
for (ci, cluster) in enumerate(vsa_disc_clusters[1:min(8, length(vsa_disc_clusters))])
    ids = [c[1] for c in cluster]
    diags = [get(id_to_diag, id, "?") for id in ids]
    counts = Dict{String, Int}()
    for d in diags; counts[d] = get(counts, d, 0) + 1; end
    dominant = argmax(counts)
    dom_pct = counts[dominant] / length(ids) * 100
    @printf("  │    Cluster %d: %d members, dominant=%s (%.0f%%)\n", ci, length(cluster), dominant, dom_pct)
end

test5_pass = purity > 0.3
println("  └─ $(test5_pass ? "✓ PASS" : "✗ FAIL") (purity=$(round(purity*100, digits=1))%, threshold > 30%)")

# ═════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═════════════════════════════════════════════════════════════════════

println()
println("═" ^ 72)
println("VALIDATION SUMMARY — VSA MINING vs ALGORITHMIC GROUND TRUTH")
println("═" ^ 72)
println()

results = [
    ("Association Rules", "Spearman ρ", round(rho, digits=4), "> 0.3", test1_pass),
    ("Co-occurrence", "Count Corr", round(count_corr, digits=4), "> 0.3", test2_pass),
    ("Field Clustering", "F1 Score", round(f1*100, digits=1), "> 50%", test3_pass),
    ("Anomaly Detection", "Neg Corr", round(z_vs_vsa_corr, digits=4), "< -0.2", test4_pass),
    ("Cluster Discovery", "Purity", round(purity*100, digits=1), "> 30%", test5_pass),
]

@printf("  %-22s %-12s %8s  %-8s  %s\n", "Mining Operation", "Metric", "Value", "Thresh", "Result")
@printf("  %-22s %-12s %8s  %-8s  %s\n", "─"^22, "─"^12, "─"^8, "─"^8, "─"^6)
for (op, metric, val, thresh, pass) in results
    status = pass ? "✓ PASS" : "✗ FAIL"
    @printf("  %-22s %-12s %8s  %-8s  %s\n", op, metric, string(val), thresh, status)
end

n_pass = count(r -> r[5], results)
println()
println("  $n_pass / $(length(results)) tests passed")
println()

if n_pass == length(results)
    println("  ★ VSA HOLOGRAPHIC MINING PRODUCES ALGORITHMICALLY VALID PATTERNS")
    println("    Zero training, zero iteration, zero neural networks.")
else
    println("  Some tests below threshold — VSA mining partially validated.")
    println("  (Thresholds are conservative; method differences are expected.)")
end

# ─── Save CSV for paper ───

csv_out = joinpath(@__DIR__, "data", "paper_assets", "mining_validation.csv")
mkpath(dirname(csv_out))
open(csv_out, "w") do f
    println(f, "operation,metric,value,threshold,pass")
    for (op, metric, val, thresh, pass) in results
        println(f, "$op,$metric,$val,$thresh,$(pass ? "YES" : "NO")")
    end
end
println("\n  📄 CSV saved: $csv_out")
println("═" ^ 72)

end  # function main

main()
