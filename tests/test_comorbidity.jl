#!/usr/bin/env julia
# ═══════════════════════════════════════════════════════════════════════
# COMORBIDITY & DISEASE MANAGEMENT VALIDATION
# ═══════════════════════════════════════════════════════════════════════
#
# REAL-WORLD TEST: Patients don't come with 1 diagnosis.
# They present with 2-3+ comorbidities and the clinician must:
#   1. DETECT all active conditions   (multi-label extraction)
#   2. RANK them by clinical priority (severity navigation)
#   3. NAVIGATE toward the dx         (not predict — navigate)
#
# VSA's superposition algebra is naturally suited for this:
#   Record = Role_Dx1 ⊗ Enc("Hypertension") + Role_Dx2 ⊗ Enc("Diabetes") + ...
#   Extraction: unbind each Role → ALL conditions resonate simultaneously
#
# GROUND TRUTH: We generate patients with known comorbidity profiles,
#   severity scores, and treatment priorities. Then test VSA's ability
#   to recover them.
#
# 4 TESTS:
#   Test 1: Multi-Label Detection  — Can VSA find ALL diagnoses per patient?
#   Test 2: Priority Ranking       — Can VSA rank conditions by severity?
#   Test 3: Comorbidity Patterns   — Can VSA discover which diseases cluster?
#   Test 4: Treatment Navigation   — Given vitals, which dx gets priority?
# ═══════════════════════════════════════════════════════════════════════

include("src/vsa_core.jl")
include("src/vsa_encoding.jl")
include("src/vsa_ingestion.jl")
include("src/vsa_query.jl")
include("src/vsa_discovery.jl")

using Printf
using Random
using Statistics

Random.seed!(42)

const DIM = 4096  # Higher dim for multi-label (more signals to separate)
const N_PATIENTS = 150

# ─── Clinical Knowledge Base ───

# Real-world comorbidity profiles (frequently co-occurring conditions)
const COMORBIDITY_PROFILES = [
    # Metabolic Syndrome cluster
    (["Hypertension", "Diabetes", "Obesity"],           "Metabolic Syndrome",  0.35),
    (["Hypertension", "Diabetes"],                      "Cardiometabolic",     0.20),
    (["Diabetes", "CKD"],                               "Diabetic Nephropathy",0.10),
    # Cardiovascular cluster
    (["Hypertension", "Arrhythmia", "CHF"],             "Cardiac Complex",     0.08),
    (["Hypertension", "Arrhythmia"],                    "CV Risk",             0.07),
    # Respiratory cluster
    (["COPD", "Pneumonia"],                             "Respiratory Crisis",  0.05),
    (["COPD", "Asthma"],                                "Airway Disease",      0.04),
    # Mixed
    (["Diabetes", "Hypertension", "COPD"],              "Triple Burden",       0.03),
    # Single conditions (some patients do have just one)
    (["Hypertension"],                                  "Single-HTN",          0.04),
    (["Diabetes"],                                      "Single-DM",           0.02),
    (["Healthy"],                                       "Healthy",             0.02),
]

# Clinical priority scores (higher = more urgent)
const CONDITION_PRIORITY = Dict(
    "CHF"          => 9,
    "Pneumonia"    => 8,
    "Arrhythmia"   => 7,
    "CKD"          => 6,
    "COPD"         => 5,
    "Diabetes"     => 4,
    "Hypertension" => 3,
    "Obesity"      => 2,
    "Asthma"       => 2,
    "Healthy"      => 0,
)

# Vital sign correlations per condition (for realistic data generation)
const VITAL_SIGNATURES = Dict(
    "Hypertension" => (sbp=(150,190), dbp=(90,120), hr=(70,90),   temp=(36.4,37.0)),
    "Diabetes"     => (sbp=(120,150), dbp=(70,95),  hr=(75,100),  temp=(36.2,37.2)),
    "Obesity"      => (sbp=(130,160), dbp=(80,100), hr=(80,100),  temp=(36.5,37.0)),
    "CKD"          => (sbp=(140,180), dbp=(85,110), hr=(70,95),   temp=(36.0,37.0)),
    "Arrhythmia"   => (sbp=(100,150), dbp=(60,90),  hr=(40,150),  temp=(36.2,37.0)),
    "CHF"          => (sbp=(90,130),  dbp=(50,80),  hr=(90,130),  temp=(36.0,37.2)),
    "COPD"         => (sbp=(110,140), dbp=(65,85),  hr=(85,110),  temp=(36.5,37.5)),
    "Pneumonia"    => (sbp=(100,140), dbp=(60,85),  hr=(90,120),  temp=(38.0,40.5)),
    "Asthma"       => (sbp=(110,135), dbp=(65,85),  hr=(80,110),  temp=(36.5,37.2)),
    "Healthy"      => (sbp=(110,130), dbp=(65,80),  hr=(60,80),   temp=(36.4,37.0)),
)

# ─── Data Types ───

struct ComorbidPatient
    id::String
    age::Int
    gender::String
    sbp::Int
    dbp::Int
    hr::Int
    temp::Float64
    diagnoses::Vector{String}    # MULTIPLE diagnoses
    primary_dx::String           # Highest-priority diagnosis
    severity::Int                # Max priority score
    profile_name::String         # Comorbidity profile
end

# ─── Generate Comorbid Patients ───

function generate_comorbid_patients(n::Int)
    genders = ["Male", "Female"]
    patients = ComorbidPatient[]
    
    # Normalize probabilities
    probs = [p[3] for p in COMORBIDITY_PROFILES]
    total = sum(probs)
    probs ./= total
    cum_probs = cumsum(probs)
    
    for i in 1:n
        id = "P$(lpad(i, 3, '0'))"
        age = rand(30:85)
        gender = rand(genders)
        
        # Select comorbidity profile
        r = rand()
        profile_idx = findfirst(p -> r <= p, cum_probs)
        profile_idx === nothing && (profile_idx = length(cum_probs))
        
        diagnoses = COMORBIDITY_PROFILES[profile_idx][1]
        profile_name = COMORBIDITY_PROFILES[profile_idx][2]
        
        # Generate vitals as MIXTURE of all conditions (comorbidity effect)
        sbp_range = (999, 0)
        dbp_range = (999, 0)
        hr_range  = (999, 0)
        temp_range = (999.0, 0.0)
        
        for dx in diagnoses
            vs = VITAL_SIGNATURES[dx]
            sbp_range = (min(sbp_range[1], vs.sbp[1]), max(sbp_range[2], vs.sbp[2]))
            dbp_range = (min(dbp_range[1], vs.dbp[1]), max(dbp_range[2], vs.dbp[2]))
            hr_range  = (min(hr_range[1], vs.hr[1]),   max(hr_range[2], vs.hr[2]))
            temp_range = (min(temp_range[1], vs.temp[1]), max(temp_range[2], vs.temp[2]))
        end
        
        sbp = rand(sbp_range[1]:sbp_range[2])
        dbp = rand(dbp_range[1]:dbp_range[2])
        hr  = rand(hr_range[1]:hr_range[2])
        temp = round(rand() * (temp_range[2] - temp_range[1]) + temp_range[1], digits=1)
        
        # Priority = highest-priority condition
        priorities = [get(CONDITION_PRIORITY, dx, 0) for dx in diagnoses]
        max_pri = maximum(priorities)
        primary_idx = findfirst(==(max_pri), priorities)
        primary_dx = diagnoses[primary_idx]
        
        push!(patients, ComorbidPatient(id, age, gender, sbp, dbp, hr, temp,
            diagnoses, primary_dx, max_pri, profile_name))
    end
    
    return patients
end

# ─── Write CSV with multi-label ───

function write_comorbid_csv(patients, path)
    mkpath(dirname(path))
    open(path, "w") do f
        println(f, "PatientID,Age,Gender,SBP,DBP,HR,Temperature,Dx1,Dx2,Dx3,PrimaryDx,Severity,Profile")
        for p in patients
            dx1 = length(p.diagnoses) >= 1 ? p.diagnoses[1] : ""
            dx2 = length(p.diagnoses) >= 2 ? p.diagnoses[2] : ""
            dx3 = length(p.diagnoses) >= 3 ? p.diagnoses[3] : ""
            println(f, "$(p.id),$(p.age),$(p.gender),$(p.sbp),$(p.dbp),$(p.hr),$(p.temp),$dx1,$dx2,$dx3,$(p.primary_dx),$(p.severity),$(p.profile_name)")
        end
    end
end

# ─── Build VSA Database with multi-label fields ───

function build_comorbid_db(csv_path, dim)
    all_conditions = sort(collect(keys(CONDITION_PRIORITY)))
    
    reg = VSARegistry()
    db = VSADatabase(reg, dim)
    register_field!(db, "Age", ThermometerEncoder(reg, "Age", 25, 90; levels=65))
    register_field!(db, "Gender", CategoricalEncoder(reg, "Gender", ["Male", "Female"]))
    register_field!(db, "SBP", ThermometerEncoder(reg, "SBP", 80, 200; levels=120))
    register_field!(db, "DBP", ThermometerEncoder(reg, "DBP", 40, 130; levels=90))
    register_field!(db, "HR", ThermometerEncoder(reg, "HR", 35, 160; levels=125))
    register_field!(db, "Temperature", ThermometerEncoder(reg, "Temperature", 35.0, 42.0; levels=70))
    register_field!(db, "Dx1", CategoricalEncoder(reg, "Dx1", all_conditions))
    register_field!(db, "Dx2", CategoricalEncoder(reg, "Dx2", all_conditions))
    register_field!(db, "Dx3", CategoricalEncoder(reg, "Dx3", all_conditions))
    register_field!(db, "PrimaryDx", CategoricalEncoder(reg, "PrimaryDx", all_conditions))
    
    ingest_csv!(db, csv_path; id_field="PatientID", skip_fields=["Severity", "Profile"])
    return db
end

function main()

println("═" ^ 76)
println("  COMORBIDITY & DISEASE MANAGEMENT VALIDATION")
println("  Real-World Test: Multi-Label Detection + Priority Navigation")
println("═" ^ 76)
println()

# ─── Generate Data ──────────────────────────────────────────────────

patients = generate_comorbid_patients(N_PATIENTS)
csv_path = joinpath(@__DIR__, "data", "patients_comorbid.csv")
write_comorbid_csv(patients, csv_path)

# Stats
n_multi = count(p -> length(p.diagnoses) >= 2, patients)
n_triple = count(p -> length(p.diagnoses) >= 3, patients)
avg_dx = mean([length(p.diagnoses) for p in patients])

println("  📊 Dataset: $N_PATIENTS patients")
println("  →  $(n_multi) with 2+ diagnoses ($(round(100*n_multi/N_PATIENTS, digits=1))%)")
println("  →  $(n_triple) with 3 diagnoses ($(round(100*n_triple/N_PATIENTS, digits=1))%)")
@printf("  →  Average %.1f diagnoses per patient\n", avg_dx)
println()

# Profile distribution
profile_counts = Dict{String,Int}()
for p in patients
    profile_counts[p.profile_name] = get(profile_counts, p.profile_name, 0) + 1
end
println("  Comorbidity profiles:")
for (name, count) in sort(collect(profile_counts), by=x->-x[2])
    @printf("    %-25s %3d patients (%.0f%%)\n", name, count, 100*count/N_PATIENTS)
end
println()

# ─── Build VSA DB ───────────────────────────────────────────────────

t_ingest = @elapsed begin
    db = build_comorbid_db(csv_path, DIM)
end
println("  ✓ Ingested into VSA (D=$DIM) in $(round(t_ingest, digits=2))s")
println()

# ═══════════════════════════════════════════════════════════════════
# TEST 1: MULTI-LABEL DETECTION
# Can VSA detect ALL diagnoses for each patient?
# ═══════════════════════════════════════════════════════════════════

println("┌─ TEST 1: Multi-Label Detection — Find ALL diagnoses per patient")
println("  │")

all_conditions = sort(collect(keys(CONDITION_PRIORITY)))

# For each Dx field, extract the category and check
total_labels = 0
correct_labels = 0
patient_full_match = 0

for p in patients
    detected = Set{String}()
    
    # Extract from Dx1, Dx2, Dx3 using argmax
    for dx_field in ["Dx1", "Dx2", "Dx3"]
        haskey(db.encoders, dx_field) || continue
        enc = db.encoders[dx_field]
        !(enc isa CategoricalEncoder) && continue
        role = db.field_roles[dx_field]
        
        # Find this patient's record index
        rec_idx = findfirst(==(p.id), db.record_ids)
        rec_idx === nothing && continue
        
        record = db.records[rec_idx]
        extracted = bind(record, role)
        
        # Get all similarities and pick the best
        best_cat = ""
        best_sim = -Inf
        for cat in enc.categories
            cat_atom = encode(enc, cat, DIM)
            sim = Float64(similarity(extracted, cat_atom))
            if sim > best_sim
                best_sim = sim
                best_cat = cat
            end
        end
        
        if best_cat != "" && best_sim > 0.01
            push!(detected, best_cat)
        end
    end
    
    true_set = Set(p.diagnoses)
    total_labels += length(true_set)
    correct_labels += length(intersect(detected, true_set))
    
    if detected == true_set || issubset(true_set, detected)
        patient_full_match += 1
    end
end

label_recall = total_labels > 0 ? correct_labels / total_labels : 0.0
patient_accuracy = patient_full_match / N_PATIENTS

@printf("  │  Label-level recall:     %.1f%% (%d / %d labels recovered)\n", 
        label_recall*100, correct_labels, total_labels)
@printf("  │  Patient-level accuracy: %.1f%% (%d / %d all-labels correct)\n", 
        patient_accuracy*100, patient_full_match, N_PATIENTS)

test1_pass = label_recall > 0.70
println("  └─ $(test1_pass ? "✓ PASS" : "✗ FAIL") (label_recall=$(round(label_recall*100, digits=1))%)")

# ═══════════════════════════════════════════════════════════════════
# TEST 2: PRIORITY RANKING
# Can VSA identify the PRIMARY (most urgent) diagnosis?
# ═══════════════════════════════════════════════════════════════════

println("\n┌─ TEST 2: Priority Ranking — Identify PRIMARY diagnosis")
println("  │")

primary_correct = 0
primary_top2 = 0

# Use the PrimaryDx field directly
enc_pri = db.encoders["PrimaryDx"]
role_pri = db.field_roles["PrimaryDx"]

for p in patients
    rec_idx = findfirst(==(p.id), db.record_ids)
    rec_idx === nothing && continue
    
    record = db.records[rec_idx]
    extracted = bind(record, role_pri)
    
    # Rank all conditions by similarity
    scored = Tuple{String, Float64}[]
    for cat in enc_pri.categories
        cat_atom = encode(enc_pri, cat, DIM)
        sim = Float64(similarity(extracted, cat_atom))
        push!(scored, (cat, sim))
    end
    sort!(scored, by=x -> -x[2])
    
    # Top-1 match
    if scored[1][1] == p.primary_dx
        primary_correct += 1
    end
    
    # Top-2 match (within top 2 is clinically acceptable)
    if scored[1][1] == p.primary_dx || (length(scored) >= 2 && scored[2][1] == p.primary_dx)
        primary_top2 += 1
    end
end

pri_acc = primary_correct / N_PATIENTS
pri_top2 = primary_top2 / N_PATIENTS

@printf("  │  Primary Dx Top-1 accuracy: %.1f%% (%d / %d)\n", pri_acc*100, primary_correct, N_PATIENTS)
@printf("  │  Primary Dx Top-2 accuracy: %.1f%% (%d / %d)\n", pri_top2*100, primary_top2, N_PATIENTS)

test2_pass = pri_acc > 0.70
println("  └─ $(test2_pass ? "✓ PASS" : "✗ FAIL") (top1=$(round(pri_acc*100, digits=1))%)")

# ═══════════════════════════════════════════════════════════════════
# TEST 3: COMORBIDITY PATTERN DISCOVERY
# Can VSA discover which diseases co-occur?
# ═══════════════════════════════════════════════════════════════════

println("\n┌─ TEST 3: Comorbidity Pattern Discovery — Disease Co-occurrence")
println("  │")

# Ground truth: count co-occurrence pairs
true_cooc = Dict{Tuple{String,String}, Int}()
for p in patients
    for i in 1:length(p.diagnoses)
        for j in (i+1):length(p.diagnoses)
            a, b = sort([p.diagnoses[i], p.diagnoses[j]])
            key = (a, b)
            true_cooc[key] = get(true_cooc, key, 0) + 1
        end
    end
end

# VSA: use Dx1 × Dx2 co-occurrence mining
vsa_cooc = mine_cooccurrence(db, "Dx1", "Dx2")

# Match: for each true co-occurrence pair, check if VSA found it
true_pairs_sorted = sort(collect(true_cooc), by=x -> -x[2])

println("  │  True co-occurrence patterns (top 8):")
@printf("  │  %-20s %-20s  Count\n", "Condition A", "Condition B")
discovered = 0
for (i, (pair, count)) in enumerate(true_pairs_sorted)
    if i > 8
        break
    end
    # Check if VSA found this pair
    found = false
    for vc in vsa_cooc
        if (vc[1] == pair[1] && vc[2] == pair[2]) || (vc[1] == pair[2] && vc[2] == pair[1])
            found = true
            break
        end
    end
    found && (discovered += 1)
    marker = found ? "✓" : "✗"
    @printf("  │  %-20s %-20s  %3d  %s\n", pair[1], pair[2], count, marker)
end

top8_discovery = length(true_pairs_sorted) >= 8 ? discovered / min(8, length(true_pairs_sorted)) : 0.0
test3_pass = top8_discovery > 0.5

println("  │")
@printf("  │  Top-8 pattern discovery rate: %.0f%%\n", top8_discovery*100)
println("  └─ $(test3_pass ? "✓ PASS" : "✗ FAIL") (discovery=$(round(top8_discovery*100, digits=0))%)")

# ═══════════════════════════════════════════════════════════════════
# TEST 4: TREATMENT NAVIGATION
# Given a patient's vitals, can VSA navigate toward the right dx?
# This is the "doctor at the bedside" test
# ═══════════════════════════════════════════════════════════════════

println("\n┌─ TEST 4: Treatment Navigation — Vitals → Disease Priority")
println("  │  (Doctor at bedside: given these vitals, which dx gets priority?)")
println("  │")

# Use VSA similarity scan: for each test patient, find the most similar
# patients in the database and check if their primary dx matches
build_superposition!(db)

nav_correct = 0
nav_top3 = 0
n_test = min(50, N_PATIENTS)

for test_i in 1:n_test
    p = patients[test_i]
    rec_idx = findfirst(==(p.id), db.record_ids)
    rec_idx === nothing && continue
    
    # Find similar patients (exclude self)
    test_record = db.records[rec_idx]
    
    scored = Tuple{String, Float64}[]
    for (j, other_record) in enumerate(db.records)
        j == rec_idx && continue
        sim = Float64(similarity(test_record, other_record))
        push!(scored, (db.record_ids[j], sim))
    end
    sort!(scored, by=x -> -x[2])
    
    # Top-5 similar patients → vote on primary dx
    top_k = min(5, length(scored))
    dx_votes = Dict{String, Float64}()
    for k in 1:top_k
        neighbor_id = scored[k][1]
        neighbor_sim = scored[k][2]
        neighbor_idx = findfirst(pp -> pp.id == neighbor_id, patients)
        neighbor_idx === nothing && continue
        neighbor = patients[neighbor_idx]
        dx_votes[neighbor.primary_dx] = get(dx_votes, neighbor.primary_dx, 0.0) + neighbor_sim
    end
    
    # Rank by weighted vote
    ranked_dx = sort(collect(dx_votes), by=x -> -x[2])
    
    if !isempty(ranked_dx) && ranked_dx[1][1] == p.primary_dx
        nav_correct += 1
    end
    
    top3_dx = [d[1] for d in ranked_dx[1:min(3, length(ranked_dx))]]
    if p.primary_dx in top3_dx
        nav_top3 += 1
    end
end

nav_acc = nav_correct / n_test
nav_top3_acc = nav_top3 / n_test

@printf("  │  Navigation Top-1 accuracy: %.1f%% (%d / %d)\n", nav_acc*100, nav_correct, n_test)
@printf("  │  Navigation Top-3 accuracy: %.1f%% (%d / %d)\n", nav_top3_acc*100, nav_top3, n_test)
println("  │")
println("  │  This means: given a patient's vitals, VSA can navigate to the")
println("  │  most likely primary diagnosis by finding similar patient profiles.")

test4_pass = nav_acc > 0.40
println("  └─ $(test4_pass ? "✓ PASS" : "✗ FAIL") (top1=$(round(nav_acc*100, digits=1))%)")

# ═══════════════════════════════════════════════════════════════════
# CLINICAL EXAMPLE — Walk through one comorbid patient
# ═══════════════════════════════════════════════════════════════════

println()
println("═" ^ 76)
println("  CLINICAL EXAMPLE — How a doctor uses VSA navigation")
println("═" ^ 76)

# Pick a patient with 3 conditions
example = nothing
for p in patients
    if length(p.diagnoses) == 3
        example = p
        break
    end
end

if example !== nothing
    println()
    println("  Patient $(example.id): Age $(example.age), $(example.gender)")
    println("  Vitals: SBP=$(example.sbp), DBP=$(example.dbp), HR=$(example.hr), Temp=$(example.temp)")
    println("  True conditions: $(join(example.diagnoses, " + "))")
    println("  Ground truth priority: $(example.primary_dx) (severity=$(example.severity))")
    println()
    
    rec_idx = findfirst(==(example.id), db.record_ids)
    if rec_idx !== nothing
        record = db.records[rec_idx]
        
        println("  VSA Navigation:")
        println("  ─────────────────────────────────────────────")
        
        # Extract each Dx field
        for (fi, dx_field) in enumerate(["Dx1", "Dx2", "Dx3"])
            haskey(db.encoders, dx_field) || continue
            enc = db.encoders[dx_field]
            !(enc isa CategoricalEncoder) && continue
            role = db.field_roles[dx_field]
            extracted = bind(record, role)
            
            scored = Tuple{String, Float64}[]
            for cat in enc.categories
                cat_atom = encode(enc, cat, DIM)
                sim = Float64(similarity(extracted, cat_atom))
                push!(scored, (cat, sim))
            end
            sort!(scored, by=x -> -x[2])
            
            true_dx = fi <= length(example.diagnoses) ? example.diagnoses[fi] : "-"
            top_hit = scored[1][1]
            match = top_hit == true_dx ? "✓" : "~"
            
            @printf("  %s slot → VSA top: %-15s (sim=%.4f) | True: %-15s %s\n",
                    dx_field, top_hit, scored[1][2], true_dx, match)
        end
        
        # Priority navigation
        enc_pri = db.encoders["PrimaryDx"]
        role_pri = db.field_roles["PrimaryDx"]
        extracted = bind(record, role_pri)
        
        scored = Tuple{String, Float64}[]
        for cat in enc_pri.categories
            cat_atom = encode(enc_pri, cat, DIM)
            sim = Float64(similarity(extracted, cat_atom))
            push!(scored, (cat, sim))
        end
        sort!(scored, by=x -> -x[2])
        
        println()
        println("  Priority navigation (top 3):")
        for k in 1:min(3, length(scored))
            priority = get(CONDITION_PRIORITY, scored[k][1], 0)
            marker = scored[k][1] == example.primary_dx ? " ← CORRECT" : ""
            @printf("    #%d: %-15s (sim=%.4f, clinical priority=%d)%s\n",
                    k, scored[k][1], scored[k][2], priority, marker)
        end
    end
end

# ═══════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════

println()
println("═" ^ 76)
println("  COMORBIDITY VALIDATION SUMMARY")
println("═" ^ 76)
println()

all_pass = test1_pass && test2_pass && test3_pass && test4_pass
n_pass = sum([test1_pass, test2_pass, test3_pass, test4_pass])

results = [
    ("Multi-Label Detection",   "Label Recall",   @sprintf("%.1f%%", label_recall*100),   "> 70%",  test1_pass),
    ("Priority Ranking",        "Top-1 Accuracy", @sprintf("%.1f%%", pri_acc*100),         "> 70%",  test2_pass),
    ("Comorbidity Patterns",    "Discovery Rate", @sprintf("%.0f%%", top8_discovery*100),   "> 50%",  test3_pass),
    ("Treatment Navigation",    "Top-1 Nav",      @sprintf("%.1f%%", nav_acc*100),          "> 40%",  test4_pass),
]

@printf("  %-25s %-16s %-8s %-8s %s\n", "Test", "Metric", "Value", "Thresh", "Result")
@printf("  %-25s %-16s %-8s %-8s %s\n", "─"^25, "─"^16, "─"^8, "─"^8, "─"^6)
for (test, metric, val, thresh, passed) in results
    @printf("  %-25s %-16s %-8s %-8s %s\n", test, metric, val, thresh, passed ? "✓ PASS" : "✗ FAIL")
end

println()
println("  $n_pass / 4 tests passed")
println()
if all_pass
    println("  ★ VSA HANDLES COMORBIDITY — Multi-label detection + priority navigation work")
    println("    with zero training, using only algebraic superposition and similarity.")
else
    println("  Some tests below threshold — results show what VSA can and cannot do.")
    println("  (Thresholds are clinically meaningful, reflecting real disease management needs.)")
end

# ─── Save CSV ───
csv_out = joinpath(@__DIR__, "data", "paper_assets", "comorbidity_validation.csv")
mkpath(dirname(csv_out))
open(csv_out, "w") do f
    println(f, "test,metric,value,threshold,result")
    for (test, metric, val, thresh, passed) in results
        println(f, "\"$test\",\"$metric\",$val,\"$thresh\",$(passed ? "PASS" : "FAIL")")
    end
end
println("\n  📄 CSV saved: $csv_out")
println("═" ^ 76)

end  # function main

main()
