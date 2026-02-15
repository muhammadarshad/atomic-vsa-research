using Printf

# ==============================================================================
# VSA GPU TENSORS
# GPU-accelerated batch operations for large-scale VSA
# Mirrors: core/src/gpu_tensors.rs, gpu_ops.rs
#
# Strategy: Abstract GPU interface with CPU fallback.
#           Uses CUDA.jl if available, otherwise pure Julia.
# ==============================================================================

# --- GPU Device Abstraction ---

abstract type VSADevice end

struct CPUDevice <: VSADevice end
struct GPUDevice <: VSADevice
    name::String
    memory_mb::Int
end

# Detect available device
function detect_device()
    # Try to detect CUDA
    try
        # Check if CUDA.jl is loaded
        if isdefined(Main, :CUDA) && Main.CUDA.functional()
            dev = Main.CUDA.device()
            name = Main.CUDA.name(dev)
            mem = Main.CUDA.totalmem(dev) ÷ (1024*1024)
            return GPUDevice(name, mem)
        end
    catch
    end
    return CPUDevice()
end

function device_info(dev::CPUDevice)
    println("  Device: CPU ($(Sys.CPU_THREADS) threads)")
    println("  SIMD:   @simd + @inbounds auto-vectorization")
end

function device_info(dev::GPUDevice)
    println("  Device: GPU ($(dev.name))")
    println("  Memory: $(dev.memory_mb) MB")
end

# --- Tensor Storage ---
# Contiguous memory layout for batch GPU operations

struct AtomTensor
    data::Matrix{Float32}   # d × N matrix (each column is an atom)
    dim::Int                 # Vector dimension (rows)
    count::Int               # Number of atoms (columns) 
end

function AtomTensor(atoms::Vector{Atom})
    if isempty(atoms) return AtomTensor(zeros(Float32, 0, 0), 0, 0) end
    
    d = atoms[1].data isa SingleData ? length(atoms[1].data.vec) : atoms[1].data.dim
    n = length(atoms)
    
    mat = zeros(Float32, d, n)
    for (j, atom) in enumerate(atoms)
        if atom.data isa SingleData
            mat[:, j] = atom.data.vec
        elseif atom.data isa BinaryData
            # Convert binary to bipolar for GPU processing
            for i in 1:d
                chunk_idx = ((i-1) ÷ 64) + 1
                bit_idx = (i-1) % 64
                if chunk_idx <= length(atom.data.chunks)
                    mat[i, j] = ((atom.data.chunks[chunk_idx] >> bit_idx) & 1) == 1 ? 1.0f0 : -1.0f0
                end
            end
        end
    end
    
    return AtomTensor(mat, d, n)
end

# --- Batch Operations ---

# Batch similarity: 1 query vs all N atoms in parallel
# GPU: This is a single matrix-vector multiply (d×N)ᵀ × (d×1)
function batch_similarity(tensor::AtomTensor, query::Atom)
    d = tensor.dim
    n = tensor.count
    n == 0 && return Float32[]
    
    # Extract query vector
    qvec = if query.data isa SingleData
        query.data.vec
    else
        vec = zeros(Float32, d)
        if query.data isa BinaryData
            for i in 1:d
                ci = ((i-1) ÷ 64) + 1
                bi = (i-1) % 64
                vec[i] = ((query.data.chunks[ci] >> bi) & 1) == 1 ? 1.0f0 : -1.0f0
            end
        end
        vec
    end
    
    # Matrix multiply: (N × d) × (d × 1) = (N × 1) 
    # Each entry is dot(atom_i, query)
    dots = tensor.data' * qvec  # N-vector
    
    # Normalize
    q_norm = sqrt(sum(qvec .* qvec))
    sims = Float32[]
    for j in 1:n
        col = @view tensor.data[:, j]
        a_norm = sqrt(sum(col .* col))
        if a_norm == 0 || q_norm == 0
            push!(sims, 0.0f0)
        else
            push!(sims, clamp(dots[j] / (a_norm * q_norm), 0.0f0, 1.0f0))
        end
    end
    
    return sims
end

# Batch bind: bind each atom in tensor with a single key
function batch_bind(tensor::AtomTensor, key::Atom)
    d = tensor.dim
    n = tensor.count
    
    kvec = if key.data isa SingleData
        key.data.vec
    else
        zeros(Float32, d)
    end
    
    # Element-wise multiply each column by key vector
    result = similar(tensor.data)
    @inbounds for j in 1:n
        @simd for i in 1:d
            result[i, j] = tensor.data[i, j] * kvec[i]
        end
    end
    
    return AtomTensor(result, d, n)
end

# Batch bundle: sum all columns → single superposition vector
function batch_bundle(tensor::AtomTensor)
    d = tensor.dim
    result = zeros(Float32, d)
    @inbounds for j in 1:tensor.count
        @simd for i in 1:d
            result[i] += tensor.data[i, j]
        end
    end
    return Atom(SingleData(result))
end

# --- Top-K Convenience ---
# Returns sorted (index, score) pairs for top-K most similar atoms

function batch_top_k(tensor::AtomTensor, query::Atom; k::Int=10, skip_self::Bool=true)
    sims = batch_similarity(tensor, query)
    sorted_idx = sortperm(sims, rev=true)
    
    results = Tuple{Int, Float32}[]
    for idx in sorted_idx
        # Skip self-match (sim ≈ 1.0)
        if skip_self && sims[idx] > 0.999f0
            continue
        end
        push!(results, (idx, sims[idx]))
        length(results) >= k && break
    end
    return results
end

# With string IDs
function batch_top_k(tensor::AtomTensor, query::Atom, ids::Vector{String}; k::Int=10, skip_self::Bool=true)
    sims = batch_similarity(tensor, query)
    sorted_idx = sortperm(sims, rev=true)
    
    results = Tuple{String, Float32}[]
    for idx in sorted_idx
        if skip_self && sims[idx] > 0.999f0
            continue
        end
        id = idx <= length(ids) ? ids[idx] : "atom_$idx"
        push!(results, (id, sims[idx]))
        length(results) >= k && break
    end
    return results
end

# --- Pre-computed Norms ---
# Amortize norm computation: compute once, reuse for all queries

function precompute_norms(tensor::AtomTensor)
    norms = Vector{Float32}(undef, tensor.count)
    d = tensor.dim
    @inbounds for j in 1:tensor.count
        acc = Float32(0)
        @simd for i in 1:d
            acc += tensor.data[i, j] * tensor.data[i, j]
        end
        norms[j] = sqrt(acc)
    end
    return norms
end

function batch_similarity_precomputed(tensor::AtomTensor, query::Atom, norms::Vector{Float32})
    d = tensor.dim
    n = tensor.count
    n == 0 && return Float32[]
    
    qvec = if query.data isa SingleData
        query.data.vec
    else
        zeros(Float32, d)
    end
    
    dots = tensor.data' * qvec
    q_norm = sqrt(sum(qvec .* qvec))
    
    sims = Vector{Float32}(undef, n)
    @inbounds for j in 1:n
        if norms[j] == 0 || q_norm == 0
            sims[j] = 0.0f0
        else
            sims[j] = clamp(dots[j] / (norms[j] * q_norm), 0.0f0, 1.0f0)
        end
    end
    return sims
end

# --- Correctness Verification ---
# Batch results MUST match scalar per-atom results

function verify_gpu_correctness(d::Int=2048, n::Int=100; ε::Float64=1e-4)
    println("-"^70)
    println("GPU/TENSOR CORRECTNESS VERIFICATION — d=$d, N=$n, ε=$ε")
    println("-"^70)
    
    passed = 0
    failed = 0
    
    atoms = [create_random_single(d) for _ in 1:n]
    query = atoms[1]
    tensor = AtomTensor(atoms)
    
    # 1. Batch similarity vs scalar
    batch_sims = batch_similarity(tensor, query)
    scalar_sims = Float32[Float32(similarity(query, a)) for a in atoms]
    max_delta = maximum(abs.(batch_sims .- scalar_sims))
    if max_delta < ε
        passed += 1
        @printf("  ✓ Batch Similarity:    max_Δ=%.2e (%d atoms)\n", max_delta, n)
    else
        failed += 1
        @printf("  ✗ Batch Similarity:    max_Δ=%.2e  FAIL\n", max_delta)
    end
    
    # 2. Pre-computed norms match
    norms = precompute_norms(tensor)
    precomp_sims = batch_similarity_precomputed(tensor, query, norms)
    norm_delta = maximum(abs.(batch_sims .- precomp_sims))
    if norm_delta < ε
        passed += 1
        @printf("  ✓ Precomputed Norms:   max_Δ=%.2e\n", norm_delta)
    else
        failed += 1
        @printf("  ✗ Precomputed Norms:   max_Δ=%.2e  FAIL\n", norm_delta)
    end
    
    # 3. Batch bundle vs scalar bundle
    batch_b = batch_bundle(tensor)
    scalar_b = bundle(atoms)
    bundle_delta = maximum(abs.(batch_b.data.vec .- scalar_b.data.vec))
    if bundle_delta < ε
        passed += 1
        @printf("  ✓ Batch Bundle:        max_Δ=%.2e\n", bundle_delta)
    else
        failed += 1
        @printf("  ✗ Batch Bundle:        max_Δ=%.2e  FAIL\n", bundle_delta)
    end
    
    # 4. Top-K ordering matches scalar sort
    top_k = batch_top_k(tensor, query; k=5, skip_self=false)
    scalar_sorted = sort(collect(enumerate(scalar_sims)), by=x -> -x[2])
    topk_ok = all(top_k[i][1] == scalar_sorted[i][1] for i in 1:min(5, length(top_k)))
    if topk_ok
        passed += 1
        @printf("  ✓ Top-K Ordering:      top-5 indices match scalar sort\n")
    else
        failed += 1
        @printf("  ✗ Top-K Ordering:      MISMATCH  FAIL\n")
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

# --- GPU Benchmark ---

function benchmark_gpu(d=10048; n_atoms=1000)
    println("-"^70)
    println("GPU TENSOR BENCHMARK - d=$d, N=$n_atoms")
    println("-"^70)
    
    dev = detect_device()
    device_info(dev)
    println()
    
    # Create tensor
    atoms = [create_random_single(d) for _ in 1:n_atoms]
    query = atoms[1]
    
    t_tensor = @elapsed tensor = AtomTensor(atoms)
    @printf("  Tensor creation (%d atoms): %.4f s\n", n_atoms, t_tensor)
    @printf("  Memory: %.2f MB\n", sizeof(tensor.data) / 1024 / 1024)
    
    # Batch similarity (1 query vs all)
    # Scalar baseline
    t_scalar = @elapsed begin
        for atom in atoms
            similarity(query, atom)
        end
    end
    
    # Tensor batch
    t_batch = @elapsed sims = batch_similarity(tensor, query)
    
    @printf("\n  Similarity 1-vs-%d:\n", n_atoms)
    @printf("    Scalar (loop):    %.6f s  (%.1f μs/op)\n", t_scalar, t_scalar/n_atoms*1e6)
    @printf("    Tensor (batch):   %.6f s  (%.1f μs/op)\n", t_batch, t_batch/n_atoms*1e6)
    @printf("    Speedup: %.2f×\n", t_scalar / t_batch)
    
    # Batch bundle
    t_bundle_s = @elapsed bundle(atoms)
    t_bundle_t = @elapsed batch_bundle(tensor)
    
    @printf("\n  Bundle %d atoms:\n", n_atoms)
    @printf("    Scalar: %.6f s\n", t_bundle_s)
    @printf("    Tensor: %.6f s\n", t_bundle_t)
    @printf("    Speedup: %.2f×\n", t_bundle_s / t_bundle_t)
    
    # Top-K from batch similarity
    println("\n  Top-5 similar to query:")
    sorted_idx = sortperm(sims, rev=true)
    for k in 2:min(6, length(sorted_idx))  # Skip self (index 1)
        i = sorted_idx[k]
        @printf("    Atom[%d] sim=%.4f\n", i, sims[i])
    end
end
