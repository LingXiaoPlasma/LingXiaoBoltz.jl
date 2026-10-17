# VlasovDG.jl Design & Planning Documentation

This directory contains the comprehensive design, development roadmaps, and architectural documentation for `VlasovDG.jl`.

---

## Document Index

| Document | Phase / Scope | Key Milestones Covered | Status |
|---|---|---|---|
| **[PHASE1_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE1_PLAN.md)** | **Phase 1:** Core Foundations & 1D3V Engine | **Milestones 1–4:**<br/>- Nodal GLL Tensor Product & SBP Metric Properties<br/>- 1D3V Vlasov Kinetic Core & Generalized Ohm's Law<br/>- Physical Verification (Alfvén Waves, Gyration, Shock Tubes)<br/>- Dynamic Block-Sparse Velocity Grids ($>500\times$ compression) | **Complete & Verified** |
| **[PHASE2_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE2_PLAN.md)** | **Phase 2:** Workflows, Performance & 2D3V Architecture | **Milestones 5–7:**<br/>- Workflow Pipelines (JLD2 Checkpointing, WriteVTK ParaView Export)<br/>- PlasmaBO.jl Linear Kinetic Dispersion Verification<br/>- 2-Register Low-Storage Integrator (33.3% memory saving, 1.27x speedup)<br/>- 2D3V Multi-Dimensional Architecture & Dedner GLM Divergence Cleaning | **Complete & Verified** |
| **[PROGRESS_SUMMARY.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PROGRESS_SUMMARY.md)** | **Progress & Lessons Learned:** Milestones 1–7 | - Comprehensive Review of All Completed Features<br/>- Key Lessons: SBP-SAT, Whistler CFL, Register Fusion, GPU Portability<br/>- 555/555 Passing Tests Breakdown | **Current Status** |
| **[PHASE3_PLAN.md](file:///c:/Users/hyzhou/Documents/GitHub/VlasovDG.jl/plans/PHASE3_PLAN.md)** | **Phase 3:** Kinetic Science, CFL Alleviation & Scaling | **Milestones 8–10:**<br/>- GEM Magnetic Reconnection Challenge & 2D Collisionless Bow Shock Rippling<br/>- Production CFL Alleviation (Velocity Multi-Rate LTS, Boris Splitting, IMEX-RK)<br/>- Spatial Quadtree AMR (`P4est.jl`) & Distributed Multi-GPU Scaling (`MPI.jl`) | **Active Roadmap** |

---

## Milestone Timeline Overview

```mermaid
timeline
    title VlasovDG.jl Evolution Across Phases
    Phase 1 (Complete) : Milestone 1: Math Core & GLL Basis : Milestone 2: 1D3V Hybrid Field-Kinetic Solvers : Milestone 3: Wave & Shock Verification : Milestone 4: Dynamic Block-Sparse Phase Space
    Phase 2 (Complete) : Milestone 5: JLD2 Checkpointing & PlasmaBO Verification : Milestone 6: 2-Register Integrator & GPU Extensions : Milestone 7: 2D3V Multi-D Architecture & GLM
    Phase 3 (Active) : Milestone 8: GEM Reconnection & Bow Shock Benchmarks : Milestone 9: Velocity Multi-Rate LTS & Boris Splitting : Milestone 10: Spatial AMR & Multi-GPU MPI Scaling
```
