include("src/vsa_core.jl")

using Printf

function test_uproot()
    reg = VSARegistry()
    
    # Request a 10048-D atom. 
    # Internally it should be created at 1024-D and uprooted.
    atom_ram = get_element(reg, "test", "atom1", 10048)
    
    # Check stored dimension
    stored_atom = reg.sectors["test"]["atom1"]
    stored_d = length(stored_atom.data.vec)
    
    println("Stored Dimension: ", stored_d)
    println("RAM Dimension:    ", length(atom_ram.data.vec))
    
    # Verify similarity preservation (roughly)
    # If we uproot Two atoms, their similarity should be preserved.
    a1_disk = create_random_single(1024)
    a2_disk = create_random_single(1024)
    
    sim_disk = similarity(a1_disk, a2_disk)
    
    a1_ram = uproot_atom(a1_disk, 10048)
    a2_ram = uproot_atom(a2_disk, 10048)
    
    sim_ram = similarity(a1_ram, a2_ram)
    
    @printf("Similarity (1024-D): %.4f\n", sim_disk)
    @printf("Similarity (10048-D): %.4f\n", sim_ram)
    
    if abs(sim_disk - sim_ram) < 0.05
        println("✓ Similarity preserved during uprooting.")
    else
        println("✗ Similarity distortion detected!")
    end
end

test_uproot()
