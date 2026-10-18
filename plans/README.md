# VlasovDG.jl Design & Planning Documentation

This directory contains the comprehensive design, development roadmaps, and architectural documentation for `VlasovDG.jl`.

---

## Document Index

| Document | Phase / Scope | Key Milestones Covered | Status |
|---|---|---|---|
| **[PHASE1_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE1_PLAN.md)** | **Phase 1:** Core Foundations & 1D3V Engine | **Milestones 1–4:**<br/>- Nodal GLL Tensor Product & SBP Metric Properties<br/>- 1D3V Vlasov Kinetic Core & Generalized Ohm's Law<br/>- Physical Verification (Alfvén Waves, Gyration, Shock Tubes)<br/>- Dynamic Block-Sparse Velocity Grids ($>500\times$ compression) | **Complete & Verified** |
| **[PHASE2_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE2_PLAN.md)** | **Phase 2:** Workflows, Performance & 2D3V Architecture | **Milestones 5–7:**<br/>- Workflow Pipelines (JLD2 Checkpointing, WriteVTK ParaView Export)<br/>- PlasmaBO.jl Linear Kinetic Dispersion Verification<br/>- 2-Register Low-Storage Integrator (33.3% memory saving, 1.27x speedup)<br/>- 2D3V Multi-Dimensional Architecture & Dedner GLM Divergence Cleaning | **Complete & Verified** |
| **[PROGRESS_SUMMARY.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PROGRESS_SUMMARY.md)** | **Progress & Lessons Learned:** Milestones 1–10 | - Comprehensive Review of All Completed Features (Phases 1–3)<br/>- Key Lessons: SBP-SAT, Boris Splitting, Mortars, Halo Packing<br/>- 651/651 Passing Tests Breakdown (100% Green) | **Current Status** |
| **[PHASE3_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE3_PLAN.md)** | **Phase 3:** Kinetic Science, CFL Alleviation & Scaling | **Milestones 8–10:**<br/>- GEM Magnetic Reconnection Challenge & 2D Collisionless Bow Shock Rippling<br/>- Production CFL Alleviation (Velocity Multi-Rate LTS, Boris Splitting)<br/>- Spatial Quadtree AMR & Distributed Domain Decomposition | **Complete & Verified** |
| **[PHASE4_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE4_PLAN.md)** | **Phase 4:** Modern Docs, Multi-D Parity & Spatial AMR Integration | **Milestones 11–13:**<br/>- DocumenterVitepress.jl Interactive Documentation Site & GitHub Pages CI<br/>- 2D3V Zhang-Shu Limiter, 2D3V Boris Splitting & Multi-Ion Species ($H^+, He^{++}, O^+$)<br/>- Coupled Quadtree AMR Simulation Loop & Multi-Process MPI.jl CI Test Harness | **Complete & Verified** |
| **[PHASE5_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE5_PLAN.md)** | **Phase 5:** 3D3V Phase Space, Field Splitting & Complex Boundaries | **Milestones 14–16:**<br/>- Intrinsic Magnetic Field Splitting ($\mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)$)<br/>- Outer Inflow/Outflow/Wall BCs & Immersed Spherical Obstacle Body ($R_B$)<br/>- Full 3D3V (6D) Phase-Space DG Architecture & 12-Face Advection Kernels<br/>- 3D Global Mini-Magnetosphere & Lunar Wake Production Benchmarks | **Complete & Verified** |
| **[PHASE6_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE6_PLAN.md)** | **Phase 6:** Automated Visualizations, In-Docs Demonstrations & CI Validations | **Milestones 17–19:**<br/>- ReadVTK.jl Programmatic Ingestion & CairoMakie.jl Multi-D Plotting<br/>- In-Docs Live Demonstration Pipelines (Bow Shock, GEM, Mini-Magnetosphere, Lunar Wake)<br/>- Automated GitHub Actions CI Validations & Visual Regression Harness | **Complete & Verified** |
| **[PHASE7_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE7_PLAN.md)** | **Phase 7:** AirspeedVelocity Benchmarking, Pristine 1D/2D Demos & Docs Restructuring | **Milestones 20–22:**<br/>- Standardized Performance Benchmarking with `BenchmarkTools.jl` & `AirspeedVelocity.jl`<br/>- High-Fidelity 1D/2D Demonstrations (Velocity Rotation, Alfvén Waves, Shock Tubes, 2D Flow Past Obstacle)<br/>- Documentation Restructuring (`physical_validations.md` vs `performance.md` & Step-by-Step Runnable Tutorials) | **Active Roadmap** |

---

## Milestone Timeline Overview

```mermaid
timeline
    title VlasovDG.jl Evolution Across Phases
    Phase 1 (Complete) : Milestone 1: Math Core & GLL Basis : Milestone 2: 1D3V Hybrid Field-Kinetic Solvers : Milestone 3: Wave & Shock Verification : Milestone 4: Dynamic Block-Sparse Phase Space
    Phase 2 (Complete) : Milestone 5: JLD2 Checkpointing & PlasmaBO Verification : Milestone 6: 2-Register Integrator & GPU Extensions : Milestone 7: 2D3V Multi-D Architecture & GLM
    Phase 3 (Complete) : Milestone 8: GEM Reconnection & Bow Shock Benchmarks : Milestone 9: Velocity Multi-Rate LTS & Boris Splitting : Milestone 10: Spatial AMR & Multi-GPU Halo Buffers
    Phase 4 (Complete) : Milestone 11: DocumenterVitepress.jl Site & Root README : Milestone 12: 2D3V Limiter/Boris Parity & Multi-Species : Milestone 13: Coupled Quadtree AMR & MPI.jl CI
    Phase 5 (Complete) : Milestone 14: Field Splitting & Obstacle Boundary System : Milestone 15: Full 3D3V Phase-Space Engine : Milestone 16: 3D Mini-Magnetosphere Benchmark
    Phase 6 (Complete) : Milestone 17: ReadVTK & CairoMakie Plotting : Milestone 18: In-Docs Demonstrations : Milestone 19: CI Visual Validations
    Phase 7 (Active)   : Milestone 20: AirspeedVelocity Benchmarking : Milestone 21: Pristine 1D/2D Demonstrations : Milestone 22: Step-by-Step Tutorials
```
