module Xtals

using AtomsBase,
    Bio3DView,
    Chemfiles,
    Graphs,
    LinearAlgebra,
    MetaGraphs,
    PeriodicTable,
    Printf,
    StaticArrays,
    Unitful
using PrecompileSignatures: @precompile_signatures

# global variable dictionary
global rc = Dict{Symbol, Any}()
rc[:paths] = Dict{Symbol, String}()

include("matter.jl")
include("box.jl")
include("crystal.jl")
include("chemfiles_io.jl")
include("pdb.jl")
include("distance.jl")
include("misc.jl")
include("repfactors.jl")
include("cpk_colors.jl")
include("covalent_radii.jl")
include("bonds.jl")
include("slab.jl")
include("adsorbate.jl")

rc[:atomic_masses] = Dict([
    (Symbol(elem.symbol), ustrip(elem.atomic_mass)) for elem in elements[1:118]
])
rc[:cpk_colors] = DEFAULT_CPK_COLORS
rc[:covalent_radii] = DEFAULT_COVALENT_RADII
DEFAULT_BONDING_RULES = bondingrules()
rc[:bonding_rules] = DEFAULT_BONDING_RULES

function __init__()
    # create path entries in global dictionary
    rc[:paths][:crystals] = ""
    rc[:paths][:data] = ""
    # set paths to data and crystals relative to pwd() at import
    return set_paths(joinpath(pwd(), "data"); no_warn=true)
end

export rc,
    # matter.jl
    Coords,
    Frac,
    Cart,
    Atoms,
    Charges,
    wrap!,
    neutral,
    net_charge,
    translate_by!,
    # box.jl
    Box,
    replicate,
    unit_cube,
    write_vtk,
    inside,
    # distance.jl
    nearest_image!,
    distance,
    overlap,
    remove_duplicates,
    pairwise_distances,
    # misc.jl
    read_xyz,
    write_xyz,
    read_mol,
    write_mol2,
    assert_P1_symmetry,
    set_paths,
    view_crystal,
    # crystal.jl
    Crystal,
    strip_numbers_from_atom_labels!,
    assign_charges,
    empirical_formula,
    molecular_weight,
    crystal_density,
    write_cif,
    has_charges,
    apply_symmetry_operations,
    write_cssr,
    rename_xtal,
    # AtomsBase things also from crystal
    position,
    velocity,
    cell_vectors,
    periodicity,
    species,
    chemical_formula,
    # bonds.jl
    infer_bonds!,
    write_bond_information,
    BondingRule,
    bond_sanity_check,
    remove_bonds!,
    read_bonding_rules,
    write_bonding_rules,
    add_bonding_rules,
    drop_cross_pb_bonds!,
    bondingrules,
    bond_angle,
    # slab.jl
    make_slab,
    make_slabs,
    surface_basis,
    find_near_square_supercell,
    get_terminations,
    are_terminations_equivalent,
    check_slab_distances,
    is_symmetric_slab,
    detect_molecules,
    dipole_moment,
    surface_dipole_moment,
    is_polar_surface,
    layer_dipoles,
    tasker_type,
    # adsorbate.jl
    make_adsorbate_slab,
    add_adsorbate!,
    read_adsorbate,
    # chemfiles_io.jl
    read_crystal_chemfiles,
    write_crystal,
    read_trajectory,
    get_bond_vector,
    calculate_bond_vectors!,
    clear_vectors!,
    bond_distance,
    infer_bonds,
    # pdb.jl
    write_crystal_pdb,
    write_water_pdb,
    standardize_md_pdb,
    cif_to_pdb

@precompile_signatures(Xtals)
end # module Xtals
