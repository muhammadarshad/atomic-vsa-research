# ==============================================================================
# VSA DATA DOWNLOADER
# Downloads real public datasets — no synthetic data
# ==============================================================================

using Downloads

const DATASETS = Dict(
    "heart_disease" => (
        url  = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv",
        file = "heart_disease_uci.csv",
        desc = "Heart Disease UCI — 303 patients, 14 features (Cleveland)"
    ),
    "supermarket_sales" => (
        url  = "https://raw.githubusercontent.com/selva86/datasets/master/supermarket_sales.csv",
        file = "supermarket_sales.csv",
        desc = "Supermarket Sales — 1000 transactions, 17 features (Myanmar)"
    )
)

function download_dataset(name::String, data_dir::String)
    if !haskey(DATASETS, name)
        println("  ERROR: Unknown dataset '$name'")
        println("  Available: ", join(keys(DATASETS), ", "))
        return nothing
    end
    
    ds = DATASETS[name]
    dest = joinpath(data_dir, ds.file)
    
    if isfile(dest)
        println("  ✓ $(ds.desc)")
        println("    Already exists: $dest")
        return dest
    end
    
    println("  ↓ Downloading: $(ds.desc)")
    println("    From: $(ds.url)")
    
    try
        Downloads.download(ds.url, dest)
        
        # Verify
        lines = readlines(dest)
        println("    ✓ Downloaded: $(length(lines)-1) records")
        println("    Headers: $(strip(lines[1]))")
        println("    Saved: $dest")
        return dest
    catch e
        println("    ERROR: Download failed — $e")
        return nothing
    end
end

function download_all(data_dir::String)
    mkpath(data_dir)
    println("─"^70)
    println("DOWNLOADING PUBLIC DATASETS")
    println("─"^70)
    
    paths = Dict{String, String}()
    for name in keys(DATASETS)
        path = download_dataset(name, data_dir)
        if path !== nothing
            paths[name] = path
        end
        println()
    end
    
    return paths
end
