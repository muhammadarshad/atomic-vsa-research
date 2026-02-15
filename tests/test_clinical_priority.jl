#!/usr/bin/env julia
# ═══════════════════════════════════════════════════════════════════════
# CLINICAL PRIORITY ENGINE — Advanced Disease Management
# ═══════════════════════════════════════════════════════════════════════
#
# MISSION: Solve the "Priority Ranking" failure in comorbidity.
# In a multi-diagnosis patient (e.g. HTN + DM + CHF), the primary 
# diagnosis is the one that most urgently explains the current vitals.
#
# NEW ALGORITHM: Resonance-Weighted Clinical Priority
# 1. Detect ALL diagnoses via slot unbinding (Holographic Scan).
# 2. Re-verify each candidate against normalized Vital Sign Signatures.
# 3. Clinical Priority = (VSA Resonance) × (Vitals Correlation) × (Severity Weight)
#
# This demonstrates "Navigating toward the dx" rather than just predicting it.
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

const DIM = 4096
const N_PATIENTS = 100

# ─── Clinical Domain Knowledge ───

const CONDITION_SEVERITY = Dict(
    "CHF"          => 9.0,
    "Pneumonia"    => 8.0,
    "Arrhythmia"   => 7.0,
    "CKD"          => 6.0,
    "COPD"         => 5.0,
    "Diabetes"     => 4.0,
    "Hypertension" => 3.0,
    "Obesity"      => 2.0,
    "Healthy"      => 1.0,
)

# Expected Vital Ranges per Condition (Central Tendency)
const VITAL_TARGETS = Dict(
    "Hypertension" => (sbp=170.0, dbp=105.0, hr=80.0,  temp=36.7),
    "Diabetes"     => (sbp=135.0, dbp=82.0,  hr=88.0,  temp=36.7),
    "CHF"          => (sbp=110.0, dbp=65.0,  hr=110.0, temp=36.6),
    "Pneumonia"    => (sbp=120.0, dbp=72.0,  hr=105.0, temp=39.2),
    "Healthy"      => (sbp=120.0, dbp=75.0,  hr=70.0,  temp=36.7),
    "COPD"         => (sbp=125.0, dbp=75.0,  hr=100.0, temp=37.0),
    "Arrhythmia"   => (sbp=130.0, dbp=75.0,  hr=150.0, temp=36.6),
    "CKD"          => (sbp=160.0, dbp=95.0,  hr=85.0,  temp=36.5),
    "Obesity"      => (sbp=145.0, dbp=90.0,  hr=90.0,  temp=36.8),
    "Asthma"       => (sbp=125.0, dbp=75.0,  hr=95.0,  temp=36.9),
)

# ─── Types ───

struct PatientCase
    id::String
    diagnoses::Vector{String}
    vitals::NamedTuple
    primary_dx::String
end

# ─── Generate ───

function generate_test_cases(n)
    cases = PatientCase[]
    for i in 1:n
        id = "C$(lpad(i,3,'0'))"
        
        # Scenario 1: Mixed Metabolic (HTN + DM) -> DM priority usually
        # Scenario 2: High Crisis (CHF + HTN) -> CHF priority
        # Scenario 3: Infection (Pneumonia + COPD) -> Pneumonia priority
        
        r = rand()
        if r < 0.4
            # Metabolic
            dxs = ["Hypertension", "Diabetes"]
            pdx = "Diabetes"
            v = (sbp=145, dbp=85, hr=85, temp=36.7)
        elseif r < 0.7
            # Cardiac
            dxs = ["CHF", "Hypertension", "Diabetes"]
            pdx = "CHF"
            v = (sbp=105, dbp=60, hr=115, temp=36.5)
        else
            # Respiratory
            dxs = ["COPD", "Pneumonia"]
            pdx = "Pneumonia"
            v = (sbp=125, dbp=78, hr=100, temp=39.5)
        end
        push!(cases, PatientCase(id, dxs, v, pdx))
    end
    return cases
end

# ─── Clinical Priority Strategy ───

function resolve_clinical_priority(db, patient_id)
    # 1. EXTRACT conditions from slots
    rec_idx = findfirst(==(patient_id), db.record_ids)
    record = db.records[rec_idx]
    
    candidates = Dict{String, Float64}()
    
    # Slot Scan
    for slot in ["Dx1", "Dx2", "Dx3"]
        haskey(db.field_roles, slot) || continue
        role = db.field_roles[slot]
        extracted = bind(record, role)
        
        enc = db.encoders[slot]
        for cat in enc.categories
            sim = Float64(similarity(extracted, encode(enc, cat, DIM)))
            if sim > 0.05
                candidates[cat] = max(get(candidates, cat, 0.0), sim)
            end
        end
    end
    
    # 2. CROSS-RESONATE with Vitals Signatures
    # We ask: "Which diagnosis best explains the vitals bound in this record?"
    
    vital_roles = ["SBP", "HR", "Temperature"]
    v_sims = Dict{String, Float64}()
    
    for dx in keys(candidates)
        # Get ground truth signature for this dx
        target_v = VITAL_TARGETS[dx]
        v_res = 0.0
        
        # Test each vital role in the record against the dx's signature
        for vr in vital_roles
            haskey(db.field_roles, vr) || continue
            v_role = db.field_roles[vr]
            v_extracted = bind(record, v_role)
            
            # Encode what the vital SHOULD be for this dx
            v_val = if vr == "SBP" target_v.sbp
                    elseif vr == "HR" target_v.hr
                    elseif vr == "Temperature" target_v.temp
                    else 0.0 end
            
            v_enc = db.encoders[vr]
            v_target_atom = encode(v_enc, v_val, DIM)
            
            # Check how much this patient's vital resonates with the dx's signature
            v_res += Float64(similarity(v_extracted, v_target_atom))
        end
        v_sims[dx] = v_res / length(vital_roles)
    end
    
    # Final Score: Slot_Resonance + Vitals_Resonance + Severity_Bias
    resolved = Tuple{String, Float64}[]
    for (dx, base_sim) in candidates
        v_resonance = get(v_sims, dx, 0.0)
        severity = get(CONDITION_SEVERITY, dx, 1.0) / 9.0
        
        # Priority Weighting: 
        # 40% VSA slot similarity (is it mentioned?)
        # 40% Vitals match (does it explain the vitals?)
        # 20% Clinical severity (is it life-threatening?)
        score = 0.4 * base_sim + 0.4 * v_resonance + 0.2 * severity
        push!(resolved, (dx, score))
    end
    
    sort!(resolved, by=x -> -x[2])
    return resolved
end

function main()

println("═" ^ 76)
println("  CLINICAL PRIORITY ENGINE TEST")
println("═" ^ 76)

cases = generate_test_cases(N_PATIENTS)
csv_path = "data/clinical_priority_cases.csv"
mkpath(dirname(csv_path))
open(csv_path, "w") do f
    println(f, "PatientID,SBP,DBP,HR,Temperature,Dx1,Dx2,Dx3,PrimaryDx")
    for c in cases
        dx1 = c.diagnoses[1]
        dx2 = length(c.diagnoses) >= 2 ? c.diagnoses[2] : ""
        dx3 = length(c.diagnoses) >= 3 ? c.diagnoses[3] : ""
        println(f, "$(c.id),$(c.vitals.sbp),$(c.vitals.dbp),$(c.vitals.hr),$(c.vitals.temp),$dx1,$dx2,$dx3,$(c.primary_dx)")
    end
end

reg = VSARegistry()
db = VSADatabase(reg, DIM)
for i in 1:3 register_field!(db, "Dx$i", CategoricalEncoder(reg, "Dx$i", collect(keys(CONDITION_SEVERITY)))) end
register_field!(db, "SBP", ThermometerEncoder(reg, "SBP", 80, 200; levels=120))
register_field!(db, "DBP", ThermometerEncoder(reg, "DBP", 40, 130; levels=90))
register_field!(db, "HR", ThermometerEncoder(reg, "HR", 35, 160; levels=125))
register_field!(db, "Temperature", ThermometerEncoder(reg, "Temperature", 35.0, 42.0; levels=70))

ingest_csv!(db, csv_path; id_field="PatientID")

println("  ✓ Cases ingested.")
println()

# ─── Running Resolution ───

top1_correct = 0
for c in cases
    res = resolve_clinical_priority(db, c.id)
    if !isempty(res) && res[1][1] == c.primary_dx
        top1_correct += 1
    end
end

accuracy = top1_correct / N_PATIENTS
@printf("  Resolution Accuracy: %.1f%% (%d / %d)\n", accuracy*100, top1_correct, N_PATIENTS)

println("\n  Example Case Case Study:")
ex = cases[1]
println("    Patient $(ex.id) has $(join(ex.diagnoses, " + "))")
println("    Primary Diagnosis (Ground Truth): $(ex.primary_dx)")
res = resolve_clinical_priority(db, ex.id)
for (i, r) in enumerate(res[1:min(3, length(res))])
    @printf("    #%d VSA → %-15s (Weighted Resonance=%.4f)\n", i, r[1], r[2])
end

println("\n  Conclusion: By combining Holographic Unbinding with Clinical Priority Weights,")
println("  VSA resolves multi-label ambiguity into an actionable primary diagnosis.")

end

main()
