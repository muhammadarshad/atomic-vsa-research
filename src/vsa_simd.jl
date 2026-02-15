using Printf
using LoopVectorization

# ==============================================================================
# VSA SIMD OPERATIONS
# Hardware-accelerated vector operations using Julia's LoopVectorization
# ==============================================================================

# --- SIMD Similarity (Single) ---
# Uses @turbo for AVX-512 optimization

function simd_dot(a::Vector{Float32}, b::Vector{Float32})
    @assert length(a) == length(b)
    d = length(a)
    acc = Float32(0)
    @turbo for i in 1:d
        acc += a[i] * b[i]
    end
    return acc
end

function simd_norm(a::Vector{Float32})
    d = length(a)
    acc = Float32(0)
    @turbo for i in 1:d
        acc += a[i] * a[i]
    end
    return sqrt(acc)
end

function simd_similarity(a::SingleData, b::SingleData)
    va, vb = a.vec, b.vec
    d = simd_dot(va, vb)
    ma = simd_norm(va)
    mb = simd_norm(vb)
    return ma == 0 || mb == 0 ? 0.0f0 : clamp(d / (ma * mb), 0.0f0, 1.0f0)
end

# --- SIMD Bind (Single) ---
# Element-wise multiply with @simd

function simd_bind(a::SingleData, b::SingleData)
    d = length(a.vec)
    result = Vector{Float32}(undef, d)
    va, vb = a.vec, b.vec
    @turbo for i in 1:d
        result[i] = va[i] * vb[i]
    end
    return SingleData(result)
end

# --- SIMD Bundle (Single) ---
# Vectorized accumulation

function simd_bundle(data_list::Vector{SingleData})
    d = length(data_list[1].vec)
    result = zeros(Float32, d)
    for data in data_list
        v = data.vec
        @turbo for i in 1:d
            result[i] += v[i]
        end
    end
    return SingleData(result)
end

# --- SIMD Binary Operations ---
# XOR + popcount for Binary atoms (uses native CPU instructions)

function simd_xor_popcount(a::Vector{UInt64}, b::Vector{UInt64})
    hamming = 0
    n = length(a)
    @inbounds @simd for i in 1:n
        hamming += count_ones(a[i] ⊻ b[i])
    end
    return hamming
end

function simd_similarity_binary(a::BinaryData, b::BinaryData)
    hamming = simd_xor_popcount(a.chunks, b.chunks)
    return 1.0 - (hamming / a.dim)
end

function simd_bind_binary(a::BinaryData, b::BinaryData)
    n = length(a.chunks)
    result = Vector{UInt64}(undef, n)
    va, vb = a.chunks, b.chunks
    @turbo for i in 1:n
        result[i] = va[i] ⊻ vb[i]
    end
    return BinaryData(result, a.dim)
end

# --- SIMD Bundle Binary (Majority Vote) ---
function simd_bundle_binary(data_list::Vector{BinaryData})
    dim = data_list[1].dim
    n_chunks = length(data_list[1].chunks)
    threshold = length(data_list) / 2
    
    result_chunks = zeros(UInt64, n_chunks)
    counts = zeros(Int, 64)
    
    for chunk_idx in 1:n_chunks
        fill!(counts, 0)
        for data in data_list
            w = data.chunks[chunk_idx]
            @inbounds @simd for bit in 0:63
                counts[bit+1] += Int((w >> bit) & 1)
            end
        end
        res = UInt64(0)
        @inbounds @simd for bit in 0:63
            if counts[bit+1] > threshold
                res |= (UInt64(1) << bit)
            end
        end
        result_chunks[chunk_idx] = res
    end
    return BinaryData(result_chunks, dim)
end

# --- SIMD Normalize ---
function simd_normalize(a::SingleData)
    n = simd_norm(a)
    n == 0 && return a
    d = length(a.vec)
    result = Vector{Float32}(undef, d)
    inv_n = 1.0f0 / n
    @turbo for i in 1:d
        result[i] = a.vec[i] * inv_n
    end
    return SingleData(result)
end

# --- Correctness Verification ---
# SIMD results MUST match scalar within ε — this is the proof

function verify_simd_correctness(d::Int=2048; ε::Float64=1e-5)
    println("-"^70)
    println("SIMD CORRECTNESS VERIFICATION — d=$d, ε=$ε")
    println("-"^70)
    
    passed = 0
    failed = 0
    
    a_s = SingleData(Vector{Float32}(rand([-1.0, 1.0], d)))
    b_s = SingleData(Vector{Float32}(rand([-1.0, 1.0], d)))
    
    # 1. Similarity
    scalar_sim = similarity(Atom(a_s), Atom(b_s))
    simd_sim = simd_similarity(a_s, b_s)
    delta = abs(Float64(scalar_sim) - Float64(simd_sim))
    if delta < ε
        passed += 1
        @printf("  ✓ Similarity:     scalar=%.8f  simd=%.8f  Δ=%.2e\n", scalar_sim, simd_sim, delta)
    else
        failed += 1
        @printf("  ✗ Similarity:     scalar=%.8f  simd=%.8f  Δ=%.2e  FAIL\n", scalar_sim, simd_sim, delta)
    end
    
    # 2. Bind
    scalar_bind = bind(Atom(a_s), Atom(b_s)).data.vec
    simd_bind_r = simd_bind(a_s, b_s).vec
    bind_delta = maximum(abs.(scalar_bind .- simd_bind_r))
    if bind_delta < ε
        passed += 1
        @printf("  ✓ Bind:           max_Δ=%.2e\n", bind_delta)
    else
        failed += 1
        @printf("  ✗ Bind:           max_Δ=%.2e  FAIL\n", bind_delta)
    end
    
    # 3. Bundle
    atoms_s = [SingleData(Vector{Float32}(rand([-1.0, 1.0], d))) for _ in 1:10]
    scalar_bundle = bundle([Atom(a) for a in atoms_s]).data.vec
    simd_bundle_r = simd_bundle(atoms_s).vec
    bundle_delta = maximum(abs.(scalar_bundle .- simd_bundle_r))
    if bundle_delta < ε
        passed += 1
        @printf("  ✓ Bundle (10):    max_Δ=%.2e\n", bundle_delta)
    else
        failed += 1
        @printf("  ✗ Bundle (10):    max_Δ=%.2e  FAIL\n", bundle_delta)
    end
    
    # 4. Binary Similarity
    a_b = BinaryData(rand(UInt64, (d+63)÷64), d)
    b_b = BinaryData(rand(UInt64, (d+63)÷64), d)
    scalar_bsim = similarity(Atom(a_b), Atom(b_b))
    simd_bsim = simd_similarity_binary(a_b, b_b)
    bsim_delta = abs(Float64(scalar_bsim) - Float64(simd_bsim))
    if bsim_delta < ε
        passed += 1
        @printf("  ✓ Binary Sim:     scalar=%.8f  simd=%.8f  Δ=%.2e\n", scalar_bsim, simd_bsim, bsim_delta)
    else
        failed += 1
        @printf("  ✗ Binary Sim:     scalar=%.8f  simd=%.8f  Δ=%.2e  FAIL\n", scalar_bsim, simd_bsim, bsim_delta)
    end
    
    # 5. Binary Bind
    scalar_bbind = bind(Atom(a_b), Atom(b_b)).data.chunks
    simd_bbind = simd_bind_binary(a_b, b_b).chunks
    bbind_ok = scalar_bbind == simd_bbind
    if bbind_ok
        passed += 1
        @printf("  ✓ Binary Bind:    exact match (%d chunks)\n", length(scalar_bbind))
    else
        failed += 1
        @printf("  ✗ Binary Bind:    MISMATCH  FAIL\n")
    end
    
    # 6. Binary Bundle
    atoms_b = [BinaryData(rand(UInt64, (d+63)÷64), d) for _ in 1:10]
    scalar_bbundle = bundle([Atom(a) for a in atoms_b]).data.chunks
    simd_bbundle = simd_bundle_binary(atoms_b).chunks
    bbundle_ok = scalar_bbundle == simd_bbundle
    if bbundle_ok
        passed += 1
        @printf("  ✓ Binary Bundle:  exact match (%d chunks)\n", length(scalar_bbundle))
    else
        failed += 1
        @printf("  ✗ Binary Bundle:  MISMATCH  FAIL\n")
    end
    
    println("-"^70)
    total = passed + failed
    if failed == 0
        println("  VERDICT: ALL $total CHECKS PASSED ✓")
    else
        println("  VERDICT: $failed/$total CHECKS FAILED ✗")
    end
    println("-"^70)
    
    return failed == 0
end

# --- Benchmarking ---

function benchmark_simd(d=10048; iterations=1000)
    println("-"^70)
    println("SIMD BENCHMARK - d=$d, iterations=$iterations")
    println("-"^70)
    
    a_s = SingleData(Vector{Float32}(rand([-1.0, 1.0], d)))
    b_s = SingleData(Vector{Float32}(rand([-1.0, 1.0], d)))
    
    # Warmup
    for _ in 1:10
        simd_similarity(a_s, b_s)
        similarity(Atom(a_s), Atom(b_s))
    end
    
    # Scalar similarity
    t_scalar = @elapsed for _ in 1:iterations
        similarity(Atom(a_s), Atom(b_s))
    end
    
    # SIMD similarity
    t_simd = @elapsed for _ in 1:iterations
        simd_similarity(a_s, b_s)
    end
    
    @printf("  Similarity (Scalar): %.6f s / %d iter = %.3f μs/op\n", t_scalar, iterations, t_scalar/iterations*1e6)
    @printf("  Similarity (SIMD):   %.6f s / %d iter = %.3f μs/op\n", t_simd, iterations, t_simd/iterations*1e6)
    @printf("  Speedup: %.2f×\n", t_scalar / t_simd)
    
    # SIMD Bind
    t_bind_s = @elapsed for _ in 1:iterations
        bind(Atom(a_s), Atom(b_s))
    end
    t_bind_simd = @elapsed for _ in 1:iterations
        simd_bind(a_s, b_s)
    end
    
    @printf("\n  Bind (Scalar):       %.6f s / %d iter = %.3f μs/op\n", t_bind_s, iterations, t_bind_s/iterations*1e6)
    @printf("  Bind (SIMD):         %.6f s / %d iter = %.3f μs/op\n", t_bind_simd, iterations, t_bind_simd/iterations*1e6)
    @printf("  Speedup: %.2f×\n", t_bind_s / t_bind_simd)
    
    # Binary SIMD
    a_b = BinaryData(rand(UInt64, (d+63)÷64), d)
    b_b = BinaryData(rand(UInt64, (d+63)÷64), d)
    
    t_bin_s = @elapsed for _ in 1:iterations
        similarity(Atom(a_b), Atom(b_b))
    end
    t_bin_simd = @elapsed for _ in 1:iterations
        simd_similarity_binary(a_b, b_b)
    end
    
    @printf("\n  Binary Sim (Scalar): %.6f s / %d iter = %.3f μs/op\n", t_bin_s, iterations, t_bin_s/iterations*1e6)
    @printf("  Binary Sim (SIMD):   %.6f s / %d iter = %.3f μs/op\n", t_bin_simd, iterations, t_bin_simd/iterations*1e6)
    @printf("  Speedup: %.2f×\n", t_bin_s / t_bin_simd)
end
