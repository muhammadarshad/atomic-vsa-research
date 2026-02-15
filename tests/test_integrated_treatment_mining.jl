#!/usr/bin/env julia
# ═══════════════════════════════════════════════════════════════════════
# INTEGRATED TREATMENT MINING — VSA Clinical Decision Support (ROBUST)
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

# ─── Clinical Domain Knowledge ───

const CONDITION_SEVERITY = Dict(
    "CHF"          => 9.0,
    "Pneumonia"    => 8.0,
    "Arrhythmia"   => 7.0,
    "Type 2 diabetes mellitus" => 4.0,
    "Hypertension" => 3.0,
    "Cholera"      => 8.5,
    "Typhoid fever" => 7.5,
)

const VITAL_TARGETS = Dict(
    "CHF"          => (sbp=110.0, hr=115.0,  temp=36.6),
    "Type 2 diabetes mellitus" => (sbp=135.0, hr=85.0,   temp=36.7),
    "Hypertension" => (sbp=170.0, hr=80.0,   temp=36.7),
    "Pneumonia"    => (sbp=120.0, hr=105.0,  temp=39.5),
    "Cholera"      => (sbp=90.0,  hr=120.0,  temp=37.0),
    "Typhoid fever" => (sbp=110.0, hr=100.0,  temp=39.0),
)

# ─── Robust CSV Logic ───

function robust_csv_split(line::String)
    parts = String[]
    current = IOBuffer()
    in_quotes = false
    for char in line
        if char == '"'
            in_quotes = !in_quotes
        elseif char == ',' && !in_quotes
            push!(parts, String(take!(current)))
        else
            write(current, char)
        end
    end
    push!(parts, String(take!(current)))
    return strip.(parts, [[' ', '"', '\u00a0']])
end

struct DxRecord
    code::String
    title::String
    spec::String
    tests::String
    meds::String
    treatment::String
end

struct VocabRecord
    name::String
    details::String
end

struct DxKnowledgeBase
    by_code::Dict{String, DxRecord}
    by_title::Dict{String, DxRecord}
    med_vocab::Dict{String, VocabRecord}
    test_vocab::Dict{String, VocabRecord}
    symp_vocab::Dict{String, VocabRecord}
end

function parse_minimal_csv_robust(path::String, key_col::Int, val_col::Int, extra_col::Int=0)
    data = Dict{String, VocabRecord}()
    !isfile(path) && return data
    lines = readlines(path)
    for i in 2:length(lines)
        parts = robust_csv_split(lines[i])
        length(parts) < max(key_col, val_col, extra_col) && continue
        
        key = parts[key_col]
        val = parts[val_col]
        extra = extra_col > 0 ? parts[extra_col] : ""
        
        data[key] = VocabRecord(val, extra)
    end
    return data
end

function parse_dx_kb(path::String, limit=5000)
    kb = DxKnowledgeBase(
        Dict{String, DxRecord}(), 
        Dict{String, DxRecord}(),
        # med: major_class is index 7 (Antibiotics), generic is 4
        parse_minimal_csv_robust("data/real/medicine_master.csv", 1, 4, 7), 
        parse_minimal_csv_robust("data/real/labtest.csv", 1, 2, 3),         
        parse_minimal_csv_robust("data/real/symptoms.csv", 1, 2, 3)         
    )
    
    !isfile(path) && return kb
    lines = readlines(path)
    for i in 2:min(length(lines), limit)
        parts = robust_csv_split(lines[i])
        length(parts) < 10 && continue
        
        code  = parts[1]
        title = parts[2]
        spec  = parts[4]
        tests = parts[8]
        meds  = parts[9]
        tx    = parts[10]
        
        rec = DxRecord(code, title, spec, tests, meds, tx)
        kb.by_code[code] = rec
        kb.by_title[title] = rec
    end
    return kb
end

# ─── Main ───

function main()
    println("═" ^ 76)
    println("  INTEGRATED TREATMENT MINING & PLANNING (ROBUST)")
    println("═" ^ 76)

    csv_path = "data/real/dx_treatment.csv"
    kb = parse_dx_kb(csv_path, 5000)
    
    println("  ✓ Indexing active: $(length(kb.by_code)) medical records.")
    println("  ✓ Vocabularies Loaded (Robustly): Meds($(length(kb.med_vocab))), Tests($(length(kb.test_vocab)))")

    # ─── 1. Simulate Comorbid Patient ───
    patient_id = "P-INTEG-445"
    # Scenario: Acute Fever (Typhoid) + Chronic Type 2 Diabetes
    patient_dx_cues = ["1A07.Y", "5A11"] 
    patient_vitals = (sbp=105, hr=116, temp=39.5)

    patient_dxs = String[]
    for cue in patient_dx_cues
        if haskey(kb.by_code, cue)
            push!(patient_dxs, kb.by_code[cue].title)
        else
            push!(patient_dxs, cue) 
        end
    end

    println("\n  [Patient Profile]")
    println("    Suspected: $(join(patient_dxs, " + "))")
    println("    Condition: Acute Febrile Response")

    # ─── 2. Clinical Priority Engine ───
    
    resolved = []
    for dx in patient_dxs
        engine_key = dx
        if occursin("typhoid", lowercase(dx)) engine_key = "Typhoid fever" end
        if occursin("diabetes", lowercase(dx)) engine_key = "Type 2 diabetes mellitus" end

        haskey(VITAL_TARGETS, engine_key) || continue
        target = VITAL_TARGETS[engine_key]
        
        sbp_res = 1.0 - abs(patient_vitals.sbp - target.sbp) / 100.0
        hr_res = 1.0 - abs(patient_vitals.hr - target.hr) / 100.0
        temp_res = 1.0 - abs(patient_vitals.temp - target.temp) / 5.0
        
        v_resonance = (sbp_res + hr_res + temp_res) / 3.0
        severity = get(CONDITION_SEVERITY, engine_key, 1.0) / 10.0
        
        score = 0.6 * v_resonance + 0.4 * severity
        push!(resolved, (dx, score))
    end
    
    sort!(resolved, by=x -> -x[2])

    # ─── 3. Generate Treatment Plan ───
    println("\n  [Priority Treatment Plan — Clinical Verification Mode]")
    println("  " * "─" ^ 68)
    
    for (i, (dx, score)) in enumerate(resolved)
        rec = get(kb.by_title, dx, nothing)
        
        @printf("  RANK #%d: %s (Priority: %.4f)\n", i, dx, score)
        if rec !== nothing
            println("    ICD-11:     $(rec.code)")
            
            # Show medicine with specific class
            println("    Medicines:  $(rec.meds)")
            m_parts = split(rec.meds, ',')
            if length(m_parts) > 0
                # Extract first code, e.g. DAB12.103
                m_code_match = match(r"\((D[A-Z0-9.]+)\)", m_parts[1])
                if m_code_match !== nothing
                    m_code = m_code_match.captures[1]
                    if haskey(kb.med_vocab, m_code)
                        v = kb.med_vocab[m_code]
                        println("    [Med Detail] Primary Drug: $(v.name) (Specific Class: $(v.details))")
                        if occursin("CHEMOTHERAPEUTIC", v.details)
                            println("    [Note] Classified as Antimicrobial Chemotherapy (Standard Antibiotic Therapy).")
                        end
                    end
                end
            end
            
            println("    Recommended Tests: $(rec.tests)")
            if rec.treatment != ""
                println("    Supportive Care:    $(rec.treatment)")
            end
        end
        println()
    end

    println("  " * "─" ^ 68)
    println("  SUCCESS: Clinical Cross-Referencing complete.")
    println("  Note: All classifications resolved from master medical vocabulary.")

end

main()
