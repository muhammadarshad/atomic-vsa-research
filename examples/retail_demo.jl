#!/usr/bin/env julia

# ==============================================================================
# RETAIL DEMO — Supermarket Sales Dataset (1000 real transactions)
# Source: Kaggle / UCI — Myanmar supermarket chain, 3 cities, 3 months
# Fields: Invoice ID, Branch, City, Customer type, Gender, Product line,
#         Unit price, Quantity, Tax, Total, Date, Time, Payment, COGS,
#         Gross margin, Gross income, Rating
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
println("VSA RETAIL DEMO — SUPERMARKET SALES (1000 REAL TRANSACTIONS)")
println("="^70)
println("Time: ", Dates.now())
println("Source: Kaggle/UCI — Myanmar supermarket chain")
println()

# =====================================================================
# STEP 1: Download real dataset
# =====================================================================
data_dir = joinpath(@__DIR__, "..", "data")
csv_path = download_dataset("supermarket_sales", data_dir)
csv_path === nothing && error("Failed to download dataset")

# =====================================================================
# STEP 2: Configure schema and ingest
# =====================================================================
println("\nSTEP 2: Schema configuration and ingestion")
println("-"^70)

reg = VSARegistry()
db = VSADatabase(reg, DIM)

# Real supermarket fields
register_field!(db, "Branch", CategoricalEncoder(reg, "Branch", ["A", "B", "C"]))
register_field!(db, "City", CategoricalEncoder(reg, "City", ["Yangon", "Naypyitaw", "Mandalay"]))
register_field!(db, "Customer type", CategoricalEncoder(reg, "CustomerType", ["Member", "Normal"]))
register_field!(db, "Gender", CategoricalEncoder(reg, "Gender", ["Male", "Female"]))
register_field!(db, "Product line", CategoricalEncoder(reg, "ProductLine",
    ["Health and beauty", "Electronic accessories", "Home and lifestyle",
     "Sports and travel", "Food and beverages", "Fashion accessories"]))
register_field!(db, "Unit price", ThermometerEncoder(reg, "UnitPrice", 10.0, 100.0; levels=90))
register_field!(db, "Quantity", ThermometerEncoder(reg, "Quantity", 1, 10; levels=10))
register_field!(db, "Rating", ThermometerEncoder(reg, "Rating", 4.0, 10.0; levels=60))
register_field!(db, "Total", ThermometerEncoder(reg, "Total", 10.0, 1050.0; levels=100))
register_field!(db, "Payment", CategoricalEncoder(reg, "Payment", ["Ewallet", "Cash", "Credit card"]))

t_ingest = @elapsed n = ingest_csv!(db, csv_path; id_field="Invoice ID")
@printf("  ✓ Ingested %d real transactions in %.3f seconds\n", n, t_ingest)
@printf("  Fields:    %d features\n", length(db.encoders))
@printf("  Dimension: %d\n", db.dim)

# =====================================================================
# STEP 3: Encoding proof — price similarity
# =====================================================================
println("\n" * "="^70)
println("STEP 3: ENCODING PROOF — Price & Rating Similarity")
println("="^70)

price_enc = db.encoders["Unit price"]
if price_enc isa ThermometerEncoder
    p30 = encode(price_enc, 30, DIM)
    p32 = encode(price_enc, 32, DIM)
    p90 = encode(price_enc, 90, DIM)
    @printf("  Sim(Price=30, Price=32)  = %.4f  ← Close = similar\n", similarity(p30, p32))
    @printf("  Sim(Price=30, Price=90)  = %.4f  ← Far = dissimilar\n", similarity(p30, p90))
end

rating_enc = db.encoders["Rating"]
if rating_enc isa ThermometerEncoder
    r8 = encode(rating_enc, 8.0, DIM)
    r8_5 = encode(rating_enc, 8.5, DIM)
    r4 = encode(rating_enc, 4.0, DIM)
    @printf("  Sim(Rating=8.0, Rating=8.5) = %.4f\n", similarity(r8, r8_5))
    @printf("  Sim(Rating=8.0, Rating=4.0) = %.4f\n", similarity(r8, r4))
end

# =====================================================================
# STEP 4: Semantic queries on REAL transactions
# =====================================================================
println("\n" * "="^70)
println("STEP 4: SEMANTIC QUERIES ON REAL SALES DATA")
println("="^70)

println("\n  Query: Transactions at Branch A")
t1 = @elapsed r1 = query_exact(db, "Branch", "A"; top_k=5)
for (id, score) in r1
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t1)

println("\n  Query: 'Food and beverages' products")
t2 = @elapsed r2 = query_exact(db, "Product line", "Food and beverages"; top_k=5)
for (id, score) in r2
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t2)

println("\n  Query: High-value transactions (Total > 800)")
t3 = @elapsed r3 = query_range_gt(db, "Total", 800; top_k=5)
for (id, score) in r3
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t3)

println("\n  Query: High-rated transactions (Rating > 9)")
t3b = @elapsed r3b = query_range_gt(db, "Rating", 9.0; top_k=5)
for (id, score) in r3b
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t3b)

println("\n  Query: Transactions similar to first record")
first_id = db.record_ids[1]
t4 = @elapsed r4 = query_similar(db, first_id; top_k=5)
for (id, score) in r4
    @printf("    %s  sim=%.4f\n", id, score)
end
@printf("  Time: %.6f seconds\n", t4)

# =====================================================================
# STEP 5: Pattern mining on REAL sales data
# =====================================================================
println("\n" * "="^70)
println("STEP 5: PATTERN MINING ON REAL SALES DATA")
println("="^70)

# Co-occurrence: Gender × Product line
println("\n  Co-occurrence: Gender × Product Line:")
cooc = mine_cooccurrence(db, "Gender", "Product line")
@printf("    %-8s %-25s Count\n", "Gender", "Product Line")
@printf("    %-8s %-25s -----\n", "------", "------------")
for (val_a, val_b, count) in cooc[1:min(12, length(cooc))]
    @printf("    %-8s %-25s %d\n", val_a, val_b, count)
end

# Co-occurrence: City × Payment
println("\n  Co-occurrence: City × Payment Method:")
cooc2 = mine_cooccurrence(db, "City", "Payment")
@printf("    %-12s %-15s Count\n", "City", "Payment")
for (val_a, val_b, count) in cooc2
    @printf("    %-12s %-15s %d\n", val_a, val_b, count)
end

# Association rules
println("\n  Association Rules:")
t_rules = @elapsed rules = mine_association_rules(db; min_confidence=0.05)
@printf("  Found %d rules in %.3f seconds\n", length(rules), t_rules)
for (i, (ante, cons, conf)) in enumerate(rules[1:min(10, length(rules))])
    @printf("    %2d. IF %-30s THEN %-25s conf=%.4f\n", i, ante, cons, conf)
end

# Clustering
println("\n  Unsupervised Clustering (1000 transactions):")
t_clust = @elapsed clusters = discover_clusters(db; min_sim=0.7, min_size=5)
@printf("  Found %d natural clusters in %.3f seconds\n", length(clusters), t_clust)
for (ci, cluster) in enumerate(clusters[1:min(5, length(clusters))])
    @printf("    Cluster %d: %d transactions, avg_sim=%.4f\n", ci, length(cluster),
            sum(c[2] for c in cluster)/length(cluster))
end

# Coherence by product line
println("\n  Coherence by Product Line:")
field_clusters = cluster_by_field(db, "Product line")
for (cat, members) in field_clusters
    coh = measure_coherence(db, members[1:min(20, length(members))])
    @printf("    %-25s (%3d txns)  coherence=%.4f\n", cat, length(members), coh)
end

# =====================================================================
# STEP 6: Performance on 1000 records
# =====================================================================
println("\n" * "="^70)
println("STEP 6: PERFORMANCE ON 1000 REAL RECORDS")
println("="^70)

# GPU tensor batch
atoms = db.records
tensor = AtomTensor(atoms)
query = atoms[1]
for _ in 1:5; batch_similarity(tensor, query); end
t_tensor = @elapsed for _ in 1:50; batch_similarity(tensor, query); end
@printf("  Batch similarity (1 vs 1000): %.3f ms/query\n", t_tensor/50*1000)

# O(1) proof
println("\n  O(1) Complexity:")
build_superposition!(db)
for sz in [100, 500, 1000]
    sub_atoms = db.records[1:min(sz, length(db.records))]
    super = bundle(sub_atoms)
    q = sub_atoms[1]
    for _ in 1:100; similarity(q, super); end
    t = @elapsed for _ in 1:10000; similarity(q, super); end
    @printf("    N=%-5d  %.4f μs/query  O(1)\n", sz, t/10000*1e6)
end

# Determinism
println("\n  Determinism Proof:")
identical, _, _ = prove_determinism(db, "Branch", "A")
println("  Identical results: ", identical ? "✓ YES" : "✗ NO")

println("\n" * "="^70)
println("RETAIL DEMO COMPLETE — 1000 REAL SUPERMARKET TRANSACTIONS")
println("="^70)
