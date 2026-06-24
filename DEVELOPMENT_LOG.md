# Development Log — Seamless Background Visualiser

This log tracks implementation of the background visualiser feature described in
`docs/background_visualiser_plan.md` (design B: symmetric `mjData`, ship the state vector).

Conventions: newest entries appended at the bottom. Never erase past history.

---

## 2026-06-24 16:38 — Session start / context gathering

**Current Status**
- Read the full plan (`docs/background_visualiser_plan.md`) and verified codebase ground truth:
  - `src/MuJoCo.jl`: `init_visualiser`/`install_visualiser` dep lists (≈221–246),
    `get_physics_state`/`set_physics_state!` (≈179–197).
  - `src/visualiser.jl`: `Visualiser` submodule, `visualise!` generic + exports.
  - `ext/VisualiserExt/`: `VisualiserExt.jl`, `visualiser.jl`, `types.jl`, `glfw.jl`,
    `defaulthandlers.jl` reviewed.
  - `Project.toml`: weakdeps + `VisualiserExt` extension list.
  - LibMuJoCo wrappers confirmed: `mj_stateSize` (1168), `mj_getState` (1176),
    `mj_setState` (1184), `mj_saveModel` (648), `mj_loadModel` (656).
  - State enum values (`src/LibMuJoCo/enums.jl`): `mjSTATE_PHYSICS=14`, `mjSTATE_CTRL=32`,
    `mjSTATE_XFRC_APPLIED=128`, `mjSTATE_MOCAP_POS=512`, `mjSTATE_MOCAP_QUAT=1024`.
  - `Base.cconvert(Ptr{mjModel}, ::Model)` / `Base.cconvert(Ptr{mjData}, ::Data)` exist.

**Environment**
- Julia 1.11.9. Dev box is WSL2.
- Depot already contains `ZMQ`, `GLFW`, `FFMPEG`, `Observables`, `BangBang`,
  `PrettyTables`, `StaticArrays` — no network installs required.
- No `Manifest.toml` in package root (bare package).

**Commands Executed**
- `julia --version` → 1.11.9
- Inspected `~/.julia/packages` → ZMQ + all visualiser deps present.

**Errors Encountered**
- None yet.

**Next Planned Steps**
1. Add `ZMQ` to `Project.toml` weakdeps + `VisualiserExt` extension list, and to the
   dep lists in `init_visualiser`/`install_visualiser`.
2. Declare `BackgroundViz`, `sync!`, `Base.close` stubs + `background` kw in
   `src/visualiser.jl`.
3. Implement `ext/VisualiserExt/ipc.jl` (ZMQ setup, (de)serialization, model save/load +
   hash, heartbeat helpers).

---

## 2026-06-24 16:42 — Steps 1–2: deps + public API stubs

**Current Status**
- DONE step 1 (deps):
  - `Project.toml`: added `ZMQ` to `[weakdeps]`, to the `VisualiserExt` extension list,
    and `ZMQ = "1"` to `[compat]`.
  - `src/MuJoCo.jl`: added `ZMQ` to `init_visualiser()` (`using ... ZMQ`),
    `install_visualiser()` (`Pkg.add`), the docstring package lists, and the legacy
    `@require` chain for Julia < 1.9.
- DONE step 2 (public API in `src/visualiser.jl`):
  - Defined `mutable struct BackgroundViz` with loosely-typed fields (so the base module
    needs no ZMQ types; the extension populates them). Fields: process, stdin_pipe, ctx,
    state_socket, input_socket, writer_task, model, data, spec, nstate, seq (Ref),
    endpoint, input_endpoint, mjb_path, rate_hz, closed (Ref). Empty `new()` ctor.
  - Declared `function sync! end` + docstring.
  - Exported `BackgroundViz`, `sync!` from `Visualiser` and re-exported from top-level
    `MuJoCo` (`import .Visualiser: visualise!, BackgroundViz, sync!`).
  - Documented the `background` keyword in the `visualise!` docstring.

**Commands Executed**
- Lint check on `src/visualiser.jl`, `src/MuJoCo.jl`, `Project.toml` → no errors.

**Errors Encountered**
- None.

**Next Planned Steps**
1. `ext/VisualiserExt/ipc.jl` — ZMQ PUB/SUB setup with `CONFLATE`, state-vector
   (de)serialization (`[seq::UInt64, nstate::Int64, state::Float64[nstate]]`), model
   save/load via temp `.mjb` + hash, heartbeat helpers.
2. `ext/VisualiserExt/renderer_main.jl` — child entrypoint w/ `MUJOCO_VIZ_HEADLESS=1`.
3. Wire `using ZMQ` + includes into `VisualiserExt.jl`.

---

## 2026-06-24 16:58 — Steps 3–7: IPC, child renderer, parent wiring, tests, example

**Current Status**
- DONE `ext/VisualiserExt/ipc.jl`: `BG_STATE_SPEC` (=1710), `bg_state_size/get/set`,
  `serialize_state`/`serialize_exit`/`deserialize_state`, `bg_save_model`/`bg_load_model`/
  `bg_model_hash`, ZMQ helpers (`bg_bind_pub`/`bg_bind_sub`/`bg_connect_pub`/
  `bg_connect_sub`, `bg_last_endpoint`, `bg_try_recv`, `bg_recv_latest`, `bg_send`).
  CONFLATE set before bind/connect; non-blocking recv via `events & POLLIN`.
- DONE `ext/VisualiserExt/renderer_main.jl`: `Visualiser._bg_child_entry()` reads ENV,
  loads model from `.mjb`, verifies hash, connects ZMQ, installs stdin-EOF watchdog +
  `prctl(PR_SET_PDEATHSIG)` (Linux), then runs headless loop or GL loop. GL loop reuses
  `UIState`/`create_window`/`WindowManager`/`mjv_makeScene`/`mjr_makeContext`/`alignscale!`
  and a view-only camera handler set; mirrors via `mj_setState`+`mj_forward` in try/catch.
- DONE parent side in `ext/VisualiserExt/visualiser.jl`: added `background=false` kw to
  `visualise!`; `_start_background_viz` (bind sockets, save model, launch child via
  `Base.julia_cmd() --project -e <bootstrap>` with config in ENV, stdout/stderr → temp
  `.log`, hold stdin open; wait for `MSG_READY` handshake, bounded 60s; spawn writer task;
  finalizer + atexit registry). `_bg_writer_loop` (mj_getState + PUB @60Hz, lock-guarded,
  watches child CLOSE + process exit). `sync!`, `Base.isopen`, `Base.close`,
  `_bg_finalize`, `_bg_cleanup_files`.
- DONE `BackgroundViz` gained `log_path` + `lock::ReentrantLock` fields.
- DONE wiring: `import ZMQ` (both branches) + `include("ipc.jl")`/`include("renderer_main.jl")`
  in `VisualiserExt.jl`. `_bg_child_entry` stub declared in `src/visualiser.jl`.
- DONE `examples/visualise_background.jl`.
- DONE `test/background_visualiser.jl`: `@testsetup BgVizSetup` + 5 `@testitem`s
  (serialization round-trip, model .mjb+hash, CONFLATE, headless lifecycle, orphan SIGKILL).
- DONE `Project.toml`: added visualiser weakdeps + ZMQ to `[extras]` and the `test` target.

**Commands Executed**
- Verified `open(cmd,"w")` returns `Base.Process`; `close(p)` closes child stdin → EOF;
  `getpid(p)` + `Base.process_running(p)` work.
- Built a temp env (`Pkg.develop` the package + add weakdeps), precompiled and loaded:
  `MuJoCo → VisualiserExt` precompiled OK; `ext.BG_STATE_SPEC == 1710` (14|32|128|512|1024).

**Errors Encountered**
- None so far. (`process_running` is `Base.process_running`, not exported — qualified all
  call sites.)

**Next Planned Steps**
1. Set up a persistent test env and run unit + headless + orphan tests with
   `JULIA_NUM_THREADS=2`; fix any issues.
2. Run existing package tests to confirm no regression.

---

## 2026-06-24 17:10 — Verification: all tests green

**Current Status**
- Built `/tmp/bgviz_env` (dev MuJoCo + weakdeps); precompiled `MuJoCo → VisualiserExt` OK.
- Smoke script (`/tmp/bgviz_smoke.jl`, `JULIA_NUM_THREADS=2`): serialization+mirror,
  model .mjb+hash, ZMQ CONFLATE (latest seq=50), and headless lifecycle (real child
  process: handshake + `sync!` + clean `close`) — ALL PASSED.
- Orphan script (`/tmp/bgviz_orphan.jl`): child self-exited **0.22s** after parent
  `kill -9` (stdin-EOF watchdog + PR_SET_PDEATHSIG). PASSED.
- Full `Pkg.test()` (`JULIA_NUM_THREADS=2`): **6218/6218 pass**, including all 6 background
  test items. Existing suite unaffected (no regression).

**Commands Executed**
- `julia ... Pkg.develop(path=".") + Pkg.add(weakdeps)` → temp + `/tmp/bgviz_env`.
- `JULIA_NUM_THREADS=2 julia --project=/tmp/bgviz_env /tmp/bgviz_smoke.jl` → all OK.
- `JULIA_NUM_THREADS=2 julia --project=/tmp/bgviz_env /tmp/bgviz_orphan.jl` → orphan OK.
- `JULIA_NUM_THREADS=2 julia --project=. -e 'using Pkg; Pkg.test()'` → 6218 pass.
- `ReadLints` on all new/changed files → no errors.

**Errors Encountered & Fixes**
1. `MethodError` calling `visualise!(...; background=true)`: pre-existing latent bug — the
   outer method annotated `channel::Channel = nothing`, and a typed kwarg's `nothing`
   default fails the type assertion (confirmed: `f(;c::Channel=nothing)=1; f()` throws).
   Fix: widened the outer `visualise!` annotation to `channel::Union{Channel,Nothing}`.
   In-process `run!`/`runui!` left untouched (unchanged path).
2. `Test setup BgVizSetup is not defined`: `TestItemRunner` exposes `@testmodule`, not
   `@testsetup`. Fix: converted the setup to `@testmodule BgVizSetup begin ... end`.
3. Orphan test failed under `Pkg.test` (`child_pid === nothing`) while passing standalone:
   inside a `@testitem` (module scope) the `child_pid = ...` assignment inside a `while`
   was treated as a NEW LOCAL (soft-scope warning), so the outer var stayed `nothing`.
   Fix: refactored the PID-read and gone-poll loops into helper functions (proper local
   scope). Re-ran: green.

**Feature summary (complete)**
- Opt-in `visualise!(m, d; background=true) -> BackgroundViz`; REPL stays free. Window runs
  in a separate child Julia process; state streamed parent→child over ZMQ PUB/SUB
  (CONFLATE), child mirrors via `mj_setState`+`mj_forward` and renders (local camera).
- Public API: `BackgroundViz`, `sync!(viz, m, d)`, `Base.close(viz)`, `Base.isopen(viz)`.
- Orphan safety: stdin-EOF watchdog (primary) + `PR_SET_PDEATHSIG` (Linux) + no-state
  timeout. Clean teardown via finalizer + atexit registry; temp `.mjb`/`.log` removed.
- Zero-overhead-when-off preserved: nothing new runs with `background=false`; in-process
  threaded path unchanged.
- Files: `ipc.jl`, `renderer_main.jl` (new), parent wiring in ext `visualiser.jl`, API
  stubs in `src/visualiser.jl`, `ZMQ` deps in `Project.toml`/`src/MuJoCo.jl`,
  `examples/visualise_background.jl`, `test/background_visualiser.jl`.

**Not done / future (per plan §9)**
- Manual on-display visual verification (needs WSLg/X/Wayland) — not run here; headless
  path validated instead.
- Perturbation feedback (child→parent forces); sysimage for faster child startup.
