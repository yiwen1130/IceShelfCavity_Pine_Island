# Ice Shelf Cavity Run Registry

This is the durable record of model experiments. Large output files stay outside Git; this
file records what was run, where the output lives, and which code produced it.

## Active question

Compare constant-melt cavity runs with and without Coriolis, including extruded 3-D cases.

## Run inventory

Details marked **inferred** come from the directory name and should be confirmed before they
are used in scientific comparisons.

| Run ID | Model | Melt setup | Coriolis | Target duration | Status | Code commit | Output location | Notes |
|---|---|---|---|---:|---|---|---|---|
| `constant_10m_1month_no_coriolis` | 2-D | constant, 10 m/yr (inferred) | off (inferred) | 1 month (inferred) | output present | unknown | `constant_run/constant_10m_1month_no_coriolis/` | Confirm grid, completion time, and diagnostics. |
| `constant_10m_75d_no_coriolis` | 2-D (inferred) | constant, 10 m/yr (inferred) | off (inferred) | 75 days (inferred) | output present | unknown | `constant_run/constant_10m_75d_no_coriolis/` | Confirm final simulated day. |
| `constant_10m_extruded_smoke` | extruded 3-D | constant, 10 m/yr (inferred) | unknown | smoke test | output present | unknown | `constant_run/constant_10m_extruded_smoke/` | Test run; not a production comparison. |
| `constant_extruded_coriolis_75d` | extruded 3-D | constant | on (inferred) | 75 days (inferred) | output present | unknown | `constant_run/constant_extruded_coriolis_75d/` | Confirm melt rate and final simulated day. |
| `constant_extruded_no_coriolis_75d` | extruded 3-D | constant | off (inferred) | 75 days (inferred) | output present | unknown | `constant_run/constant_extruded_no_coriolis_75d/` | Confirm melt rate and final simulated day. |
| `exponential_const10_no_coriolis_75d` | 2-D | constant, 10 m/yr | off | 75 days | planned | not committed | `constant_run/exponential_const10_no_coriolis_75d/` | Planned comparison with `constant_10m_75d_no_coriolis`; same supplied run flags except geometry, simulation name, and output folder. Target CFL is 0.5; assess whether observed CFL exceeds 0.1 after spin-up. |

## Planned run: exponential_const10_no_coriolis_75d

```text
Run ID: exponential_const10_no_coriolis_75d
Scientific question: How does replacing the original ice base with the fitted exponential ice base affect the 75-day, constant-10-m/yr, non-rotating 2-D cavity run?
Status: planned
Model: 2-D
Code commit: not committed; idealized_geometry.py and data/exponential_shelf.csv are currently untracked
Machine / job ID: not launched
Start date: not launched
End date: not launched
Command or submission settings: julia --project=. iceshelfcavity.jl --arch=cpu --dz=25 --aspect=10 --stop_time=75 --output_interval=300 --checkpoint_interval=1 --max_dt=30 --animate=true --tide=0 --melt_mode=constant --melt_rate=10 --simname=exponential_const10_no_coriolis_75d --bathymetry=exponential_shelf.csv --outdir=constant_run/exponential_const10_no_coriolis_75d
Grid (Nx, Ny, Nz; dx, dy, dz): Nx and Nz determined at initialization from the exponential geometry; requested dx=250 m from aspect=10 and dz=25 m; Ny not applicable
Physics (melt mode/rate, Coriolis, tide, drag, viscosity/diffusivity): constant melt, 10 m/yr; Coriolis is disabled in the current 2-D driver; tide=0; other settings use driver defaults and must be captured from the launch log
Time controls (target duration, initial dt, max dt, target CFL, observed CFL range): 75 days; initial dt=0.5 s in driver; max dt=30 s; TimeStepWizard target CFL=0.5; observed range pending; requirement is to assess CFL >0.1 after spin-up
Initial condition / pickup source: fresh initialization unless a matching checkpoint already exists in the output directory
Output location: constant_run/exponential_const10_no_coriolis_75d/
Diagnostics produced: pending
Outcome / interpretation: pending
Problems / follow-up: The model controls an upper CFL target but cannot guarantee a CFL lower bound, especially during initialization; monitor the logged CFL after spin-up.
```

## Record for each new run

Copy this section before launching a new experiment:

```text
Run ID:
Scientific question:
Status: planned | queued | running | completed | failed | stopped
Model: 2-D | extruded 3-D | full 3-D
Code commit:
Machine / job ID:
Start date:
End date:
Command or submission settings:
Grid (Nx, Ny, Nz; dx, dy, dz):
Physics (melt mode/rate, Coriolis, tide, drag, viscosity/diffusivity):
Time controls (target duration, initial dt, max dt, target CFL, observed CFL range):
Initial condition / pickup source:
Output location:
Diagnostics produced:
Outcome / interpretation:
Problems / follow-up:
```

## Workflow

1. Before a run, choose a unique Run ID and add a planned entry here.
2. Commit the source and configuration; record that commit ID in the run entry.
3. Launch the run and record the machine and scheduler job ID.
4. Update status when it starts, completes, fails, or is intentionally stopped.
5. Keep NetCDF, checkpoints, movies, and bulk figures outside GitHub. Record their location.
6. After analysis, record the main result and the next scientific decision.

## Naming convention

Use lowercase names that capture the comparison without becoming excessively long:

```text
<geometry>_<melt>_<rotation>_<duration>_<resolution-or-purpose>
```

Example:

```text
extruded_const10_coriolis_75d_prod
```
