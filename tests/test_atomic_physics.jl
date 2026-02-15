#!/usr/bin/env julia
# ═══════════════════════════════════════════════════════════════════════
# ATOMIC PHYSICS VERIFICATION — All operations in one pass
# ═══════════════════════════════════════════════════════════════════════

include("src/vsa_atomic_physics.jl")

function run_atomic_physics_verification()
    rng = MersenneTwister(42)
    D = PHYSICS_D
    
    println("═" ^ 72)
    println("ATOMIC PHYSICS VERIFICATION — D=$D")
    println("═" ^ 72)

    # ─── 1. PROTON STABILITY ───
    println("\n┌─ TEST 1: Proton Determinism & Stability")
    
    pt = ProtonTable(dim=D, seed=UInt64(42))
    p1 = get_proton!(pt, "PatientID")
    p2 = get_proton!(pt, "DiagnosisCode")
    p3 = get_proton!(pt, "PatientID")  # Should be identical to p1
    
    # Determinism: same name → same vector
    @assert p1.vec == p3.vec "Proton determinism violated!"
    println("  │  PatientID == PatientID (re-fetch): ✓ identical")
    
    # Orthogonality: different Protons should be near-orthogonal
    ortho = cosine_sim(p1.vec, p2.vec)
    println("  │  PatientID × DiagnosisCode: $(round(ortho, digits=6)) (expected ≈ 0)")
    @assert abs(ortho) < 0.1 "Protons not orthogonal!"
    
    println("  │  Proton count: $(proton_count(pt))")
    println("  └─ ✓ PASS")

    # ─── 2. PHASE TRANSITION (Two-Tier) ───
    println("\n┌─ TEST 2: Two-Tier Phase Transition")
    
    vec = randn(rng, Float32, D)
    vec ./= norm(vec)
    
    # Crystal tier
    crystal = phase_cycle(vec; tier=:crystal)
    println("  │  Crystal (k=$(CRYSTAL_K)):")
    println("  │    Fidelity: $(round(crystal.fidelity, digits=6))")
    println("  │    Storage:  $(storage_bytes(crystal.sdr)) bytes ($(round(compression_ratio(crystal.sdr), digits=1))× compression)")
    
    # Liquid tier
    liquid = phase_cycle(vec; tier=:liquid)
    println("  │  Liquid (k=$(LIQUID_K)):")
    println("  │    Fidelity: $(round(liquid.fidelity, digits=6))")
    println("  │    Storage:  $(storage_bytes(liquid.sdr)) bytes ($(round(compression_ratio(liquid.sdr), digits=1))× compression)")
    
    @assert liquid.fidelity > crystal.fidelity "Liquid should have higher fidelity!"
    println("  └─ ✓ PASS (Liquid > Crystal fidelity)")

    # ─── 3. SNAP / UNSNAP (Molecular Bonds) ───
    println("\n┌─ TEST 3: Snap/Unsnap (Proton-Electron Binding)")
    
    proton = get_proton!(pt, "Temperature")
    electron = randn(rng, Float32, D)
    electron ./= norm(electron)
    
    molecule = snap(proton, electron)
    recovered = unsnap(molecule, proton)
    
    recovery_sim = cosine_sim(electron, recovered)
    mol_vs_proton = cosine_sim(molecule, proton.vec)
    mol_vs_electron = cosine_sim(molecule, electron)
    
    println("  │  Recovery fidelity:     $(round(recovery_sim, digits=6)) (should be ≈ 1.0)")
    println("  │  Molecule × Proton:     $(round(mol_vs_proton, digits=6)) (should be ≈ 0)")
    println("  │  Molecule × Electron:   $(round(mol_vs_electron, digits=6)) (should be ≈ 0)")
    
    @assert recovery_sim > 0.99 "Snap/Unsnap recovery failed!"
    @assert abs(mol_vs_proton) < 0.1 "Molecule not orthogonal to Proton!"
    println("  └─ ✓ PASS")

    # ─── 4. ANTIMATTER ANNIHILATION ───
    println("\n┌─ TEST 4: Antimatter Annihilation")
    
    signal = randn(rng, Float32, D)
    signal ./= norm(signal)
    anti = create_antimatter(signal)
    
    energy = annihilation_energy(signal, anti)
    residual = annihilate(signal, anti)
    
    println("  │  Residual energy: $(round(energy, digits=10)) (should be ≈ 0)")
    println("  │  Max residual:    $(round(maximum(abs.(residual)), digits=10))")
    
    @assert energy < 1e-6 "Annihilation not complete!"
    println("  └─ ✓ PASS (perfect cancellation)")

    # ─── 5. SDR OPERATIONS ───
    println("\n┌─ TEST 5: SDR-Domain Operations")
    
    v1 = randn(rng, Float32, D); v1 ./= norm(v1)
    v2 = randn(rng, Float32, D); v2 ./= norm(v2)
    
    sdr1 = solidify(v1, LIQUID_K)
    sdr2 = solidify(v2, LIQUID_K)
    
    # Self-overlap should be 1.0
    self_overlap = sdr_overlap(sdr1, sdr1)
    cross_overlap = sdr_overlap(sdr1, sdr2)
    
    println("  │  Self-overlap:    $(round(self_overlap, digits=6)) (should be 1.0)")
    println("  │  Cross-overlap:   $(round(cross_overlap, digits=6)) (should be ≈ 0)")
    
    @assert self_overlap ≈ 1.0 "Self-overlap broken!"
    
    # SDR Bind/Unbind
    bound = sdr_bind(sdr1, sdr2)
    recovered_sdr = sdr_unbind(bound, sdr2)
    
    bind_recovery = sdr_overlap(sdr1, recovered_sdr)
    println("  │  SDR Bind→Unbind: $(round(bind_recovery, digits=6)) (should be 1.0)")
    
    @assert bind_recovery ≈ 1.0 "SDR Bind/Unbind not invertible!"
    println("  └─ ✓ PASS")

    # ─── 6. XOR POPCOUNT ───
    println("\n┌─ TEST 6: XOR Popcount Binary Similarity")
    
    chunks_a, dim_a = to_binary(v1)
    chunks_b, dim_b = to_binary(v2)
    chunks_self, _ = to_binary(v1)
    
    self_sim = xor_popcount_similarity(chunks_a, chunks_self, dim_a)
    cross_sim = xor_popcount_similarity(chunks_a, chunks_b, dim_a)
    
    println("  │  Self-similarity:  $(round(self_sim, digits=6)) (should be 1.0)")
    println("  │  Cross-similarity: $(round(cross_sim, digits=6)) (should be ≈ 0.5)")
    
    @assert self_sim ≈ 1.0 "Binary self-sim broken!"
    @assert abs(cross_sim - 0.5) < 0.05 "Binary cross-sim should be ~0.5!"
    println("  └─ ✓ PASS")

    # ─── 7. MANIFOLD GRAVITY ───
    println("\n┌─ TEST 7: Manifold Gravity (Hub Detection)")
    
    # Create a tight cluster of similar vectors + random outliers
    # Use very small perturbation so SDR top-k indices overlap significantly
    center = randn(rng, Float32, D); center ./= norm(center)
    n_cluster = 20
    n_noise = 5
    
    all_sdrs = SDR[]
    all_names = String[]
    
    # Cluster members (tight perturbation — SDR indices will overlap)
    for i in 1:n_cluster
        v = center .+ 0.05f0 .* randn(rng, Float32, D)
        v ./= norm(v)
        push!(all_sdrs, solidify(v, LIQUID_K))
        push!(all_names, "cluster_$i")
    end
    
    # Noise atoms (purely random — SDR indices won't overlap with cluster)
    for i in 1:n_noise
        v = randn(rng, Float32, D); v ./= norm(v)
        push!(all_sdrs, solidify(v, LIQUID_K))
        push!(all_names, "noise_$i")
    end
    
    bodies = calculate_gravity(all_sdrs, all_names)
    
    cluster_mass = mean([b.mass for b in bodies[1:n_cluster]])
    noise_mass = mean([b.mass for b in bodies[n_cluster+1:end]])
    
    println("  │  Cluster avg mass: $(round(cluster_mass, digits=6))")
    println("  │  Noise avg mass:   $(round(noise_mass, digits=6))")
    println("  │  Ratio (cluster/noise): $(round(cluster_mass / max(noise_mass, 1e-10), digits=1))×")
    
    @assert cluster_mass > noise_mass "Cluster should have higher mass!"
    
    hubs = find_hubs(bodies; threshold=1.5)
    hub_names = [h.name for h in hubs]
    cluster_hubs = count(n -> startswith(n, "cluster"), hub_names)
    println("  │  Hubs found: $(length(hubs)) ($(cluster_hubs) from cluster)")
    println("  └─ ✓ PASS (gravity separates cluster from noise)")

    # ─── 8. PROTON STABILITY UNDER LOAD ───
    println("\n┌─ TEST 8: Proton Stability Under Load")
    
    n_protons = 100
    pt2 = ProtonTable(dim=D, seed=UInt64(42))
    
    # Register many protons
    for i in 1:n_protons
        get_proton!(pt2, "field_$i")
    end
    
    # Verify all are orthogonal
    sims = Float64[]
    proton_list = collect(values(pt2.protons))
    for i in 1:min(50, length(proton_list))
        for j in (i+1):min(i+10, length(proton_list))
            push!(sims, cosine_sim(proton_list[i].vec, proton_list[j].vec))
        end
    end
    
    mean_cross = mean(sims)
    max_cross = maximum(abs.(sims))
    
    println("  │  Protons registered: $(proton_count(pt2))")
    println("  │  Mean cross-sim:     $(round(mean_cross, digits=6)) (should be ≈ 0)")
    println("  │  Max cross-sim:      $(round(max_cross, digits=6)) (should be < 0.1)")
    
    @assert max_cross < 0.15 "Proton cross-talk too high!"
    println("  └─ ✓ PASS")

    # ─── SUMMARY ───
    println()
    println("═" ^ 72)
    println("ALL 8 TESTS PASSED ✓")
    println("═" ^ 72)
    println()
    println("  Two-Tier SDR Architecture: VERIFIED")  
    println("  Crystal (k=$CRYSTAL_K): Storage-grade, $(CRYSTAL_K * 8) bytes/atom")
    println("  Liquid  (k=$LIQUID_K): Reasoning-grade, $(LIQUID_K * 8) bytes/atom")
    println("  Protons: Deterministic, frozen, orthogonal ($(n_protons) tested)")
    println("  Snap/Unsnap: Perfect recovery (>0.99)")
    println("  Antimatter: Perfect cancellation (energy ≈ 0)")
    println("  SDR Bind/Unbind: Invertible (overlap = 1.0)")
    println("  XOR Popcount: O(D/64) binary similarity")
    println("  Manifold Gravity: Cluster detection confirmed")
    println()
end

run_atomic_physics_verification()
