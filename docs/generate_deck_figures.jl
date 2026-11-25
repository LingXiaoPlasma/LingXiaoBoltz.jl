# Figure generation for the linear physics-deck demos (`iaw`, `pcai`).
#
#     julia --project=docs docs/generate_deck_figures.jl
#
# Deliberately separate from `docs/generate_figures.jl`: the eleven figures recorded there
# list that script (and `docs/plotting.jl`) as sources, so regenerating them would be the
# only way to keep their manifest entries valid after an edit. This script runs the two
# deck demos, writes their PNGs, and merges *only* those two entries into
# `docs/figures.toml`; every other entry is left untouched.
#
# `docs/check_figures.jl` then verifies the committed PNGs against the manifest hashes, and
# `docs/make.jl` runs this file when `GENERATE_DOCS_FIGURES=true`.

using LingXiaoBoltz
using CairoMakie

include(joinpath(@__DIR__, "plotting_decks.jl"))
using .PlottingDeckRecipes

include(joinpath(@__DIR__, "figure_manifest.jl"))
mkpath(FIGURES_DIR)

println("="^75)
println("LingXiaoBoltz.jl physics-deck figure generation")
println("Target output directory: ", FIGURES_DIR)
println("="^75)

# ----------------------------------------------------------------------------
# 1. Ion acoustic wave (unmagnetised hybrid, bipolar field, ion Landau damping)
# ----------------------------------------------------------------------------
println("\n[1/2] Ion acoustic wave demo (2500 steps, t = 50)...")
include(joinpath(@__DIR__, "..", "examples", "demo_iaw.jl"))
res_iaw = run_demo_iaw(; n_steps = 2500)
out_iaw = joinpath(FIGURES_DIR, "fig_demo_iaw.png")
println(
    "  fitted γ = ", round(res_iaw.gamma_fit, digits = 4),
    " (FLEKS reference ", res_iaw.gamma_ref, ")"
)
println("  Rendering fig_demo_iaw.png with CairoMakie...")
plot_demo_iaw(res_iaw, out_iaw)
println("  ✓ Successfully generated: ", out_iaw)

# ----------------------------------------------------------------------------
# 2. Proton cyclotron anisotropy instability (Bi-Maxwellian, β∥ = 1, T⊥/T∥ = 3)
# ----------------------------------------------------------------------------
println("\n[2/2] Proton cyclotron anisotropy demo (4500 steps, t = 90, saturated by t ≈ 52)...")
include(joinpath(@__DIR__, "..", "examples", "demo_pcai.jl"))
res_pcai = run_demo_pcai(; n_steps = 4500)
out_pcai = joinpath(FIGURES_DIR, "fig_demo_pcai.png")
ipk = argmax(res_pcai.dB)
println(
    "  |δB⊥| peaks at ", round(res_pcai.dB[ipk], sigdigits = 3),
    " (t = ", round(res_pcai.t[ipk], digits = 1), ");  T⊥/T∥: ",
    round(res_pcai.aniso[1], digits = 3), " → min ",
    round(minimum(res_pcai.aniso), digits = 3), " → ",
    round(res_pcai.aniso[end], digits = 3)
)
println("  Rendering fig_demo_pcai.png with CairoMakie...")
plot_demo_pcai(res_pcai, out_pcai)
println("  ✓ Successfully generated: ", out_pcai)

# ----------------------------------------------------------------------------
# Provenance: only these two entries are (re)written.
# ----------------------------------------------------------------------------
const DECK_FIGURE_SOURCES = Dict(
    "fig_demo_iaw" => (
        ["examples/demo_iaw.jl"], "run_demo_iaw(n_steps = 2500)",
    ),
    "fig_demo_pcai" => (
        ["examples/demo_pcai.jl"], "run_demo_pcai(n_steps = 4500)",
    ),
)

println("\nRecording provenance in $(basename(FIGURE_MANIFEST)) ...")
recorded = Dict{String, Any}()
for name in sort(collect(keys(DECK_FIGURE_SOURCES)))
    sources, params = DECK_FIGURE_SOURCES[name]
    record_figure!(
        recorded, name,
        vcat(sources, ["docs/plotting_decks.jl", "docs/generate_deck_figures.jl"]), params
    )
end
write_manifest!(
    recorded;
    generated_by = "docs/generate_figures.jl + docs/generate_deck_figures.jl"
)

println("="^75)
println("Deck figures complete: 2 generated, 2 manifest entries updated")
println("="^75)
