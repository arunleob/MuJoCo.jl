# Plan: Seamless Background Visualiser for MuJoCo.jl

> **Status:** Approved design, ready to implement. This document is the single source of
> truth — implement design **B (symmetric `mjData`, ship the state vector)** as described.

## 0. For the executing agent — read first

**What you're building:** an opt-in `background=true` mode for `visualise!` that runs the
MuJoCo/GLFW window in a **separate child Julia process**, so the user's REPL stays free to
run their own loops (e.g. MPC) while the window renders the live state and stays
interactive. State is streamed parent→child over **ZMQ**; the child mirrors via
`mj_setState` + `mj_forward` and renders. See the diagram in §4.

**Non-negotiables (do not violate):**
1. **Zero overhead when off.** With `background=false` (the default) nothing new runs and
   `Model`/`Data`/`step!`/`forward!` are byte-for-byte unchanged. Do **not** wrap, hook,
   or lock the normal simulation path. (See §1 "Overriding principle".)
2. **No orphaned child.** If the REPL dies for any reason (incl. `kill -9`, segfault,
   closed terminal), the child must self-exit. Primary mechanism = stdin-pipe EOF
   watchdog; do not rely solely on `atexit`/finalizers. (See §6.)
3. **Existing API preserved.** The current `visualise!` signature and its in-process
   threaded path (controller / trajectory / passive modes) must keep working unchanged.
4. **`step!` stays only in main.** The child may call `mj_forward` (safe on valid states,
   guarded by try/catch) but must never integrate (`step!`). (See §4.)

**Where to start (build verifiable-without-a-display pieces first):**
1. API stubs: `Project.toml` + `src/MuJoCo.jl` + `src/visualiser.jl` (§7 steps 1–2).
2. `ext/VisualiserExt/ipc.jl` + unit tests: model `.mjb` round-trip, state round-trip,
   ZMQ `CONFLATE` (§8 "Unit").
3. `renderer_main.jl` with `MUJOCO_VIZ_HEADLESS=1` + the headless integration and
   **orphan-on-`kill -9`** tests (§8 "Integration"). These prove the hardest parts (IPC +
   lifecycle) on CI with no GPU/display.
4. Wire up the `background=true` branch + writer task in `visualiser.jl` (§7 step 5).
5. Only then do manual visual verification on a machine with a display (§8 "Manual").

**Ground truth about the codebase you'll touch is in the Appendix (§10)** — verified file
paths, line numbers, and existing symbols. Re-verify before editing; the repo may drift.

## 1. Goal

Let a user keep full control of the **main Julia REPL** (running their own loops, MPC
controllers, etc.) while a MuJoCo window runs **continuously and stays responsive in
the background**, rendering the live state of their simulation. This must:

- Be seamless / hidden from the user (no manual process juggling).
- Support the existing `visualise!` API and modes (controller / trajectory / passive).
- Keep changes minimal and confined to the visualiser extension where possible.

### Overriding principle: zero overhead when the window is closed
This feature is **purely additive and opt-in**. The common workflow — using MuJoCo headless
to query dynamics with no window — must be **byte-for-byte unchanged**:

- No changes to the `Model`/`Data` types.
- No wrapping, hooking, or locking of `step!` / `forward!` / any normal call.
- The only moving parts (a child process + a parent writer task) exist **only** between
  `visualise!(...; background=true)` and `close(viz)`. With `background=false` (default),
  nothing new runs. Closing the window tears everything down with zero residual cost.

## 2. Locked-in decisions

| Decision            | Choice                                                                 |
|---------------------|-----------------------------------------------------------------------|
| Platforms           | **macOS is a hard requirement** → separate renderer process (GLFW owns the child's main thread). |
| Architecture        | **Symmetric `mjData` on both sides.** Main is the source of truth and `step!`s; the child *mirrors* via `mj_setState` + `mj_forward` + `mjv_updateScene` + `mjr_render`. The child never `step!`s. |
| Interaction         | **View-only** for now: the REPL drives the sim; the window provides camera control locally. (Perturbation feedback is designed-for, not built — see §9.) |
| Liveness            | **Require `JULIA_NUM_THREADS ≥ 2`** so a parent writer task keeps the window live even during tight, non-yielding REPL loops. No `step!` hook (would violate the zero-overhead principle). |
| API                 | **`background=true` keyword** on `visualise!`, returning a `BackgroundViz` handle. Default (`false`) keeps current behaviour. |
| IPC                 | **ZMQ** (PUB/SUB, `CONFLATE=1`): main→child ships a small **state vector**; child→main ships an optional input/heartbeat message. One-time model transfer via temp `.mjb`. |
| Orphan safety       | **stdin-pipe EOF watchdog** (primary) + `PR_SET_PDEATHSIG` on Linux + ZMQ heartbeat (backups). |
| Sysimage            | Deferred (future optimization for child startup latency). |

## 3. Why this is hard (the core constraint)

GLFW must own an OS thread and pump its event loop **continuously**, and on macOS GLFW
**must** run on the process's *main* thread — which is also where Julia's REPL lives.
Julia tasks are **cooperatively** scheduled, so a tight REPL loop
(`for t in 1:N; step!(m,d); end`) that never yields starves any in-process render task.
The fix is to move GLFW into a **second process** that owns its own main thread and is
preempted by the OS independently of the REPL.

## 4. Architecture: symmetric `mjData`, ship the state vector

```
 ┌───────────────────────────────────────┐   ZMQ PUB/SUB    ┌──────────────────────────────┐
 │ Parent (user REPL) — source of truth  │  state vector    │ Child (mirror + render)      │
 │  - user runs step! / MPC on `data`    │ ───────────────▶ │  - mj_setState(state)        │
 │  - writer task @~60Hz:                │   (CONFLATE=1)   │  - mj_forward (recompute)    │
 │      mj_getState(live data) -> vec    │                  │  - mjv_updateScene(local cam)│
 │  - returns BackgroundViz handle       │  input/heartbeat │  - mjr_render + GLFW (main)  │
 │  - (optional) apply perturb from child│ ◀─────────────── │  - owns mjvCamera locally    │
 └───────────────────────────────────────┘                  │  - stdin-EOF watchdog        │
        model .mjb (temp file) at startup ─────────────────▶ └──────────────────────────────┘
```

### Why this split (vs. a render-only child)
- **The data-race surface is identical either way.** In *any* design the writer task must
  read the user's live `Data` to know what to show; that single read is the only inherent
  race. Moving `forward`/scene-building across the wire doesn't remove it. So the choice
  comes down to simplicity — and symmetric `mjData` is simpler on every other axis.
- **Trivial payload:** a flat `Float64` state vector, not a serialized `mjvScene`
  (variable-length POD geom/light arrays with version-sensitive layout).
- **No render copy of `Data` in main** — the child's data *is* the mirror.
- **Zero camera latency:** the child owns its `mjvCamera` and runs `mjv_updateScene`
  locally, so orbit/zoom are instant.
- **Tiny, constant bandwidth** regardless of scene size.
- **Cleaner future interaction:** the child has its own `Data`, so it can compute mouse
  perturbation forces and send a small force back for main to apply.

### Is "physics in the child" a problem? (revisiting the earlier Note)
The child only runs `mj_forward` on a state the main process *already stepped to and
validated*. `mj_forward` on a valid state is deterministic and safe — it surfaces no new
errors. The genuinely error-prone op, `step!` (integration / NaNs), stays **exclusively in
main**. As belt-and-suspenders, the child wraps `mj_setState`/`mj_forward` in `try/catch`
and skips a frame (keeping the last good render) rather than crashing on a pathological
state. This keeps the spirit of "errors surface in main" while being much simpler.

### The one (benign) data race
Main's writer task and the user's `step!` touch `Data` concurrently (`nthreads ≥ 2`). The
writer only ever calls `mj_getState`, which reads **fixed-size buffers** (qpos/qvel/act/
ctrl/mocap/xfrc) and **never the arena** that `step!` reallocates — so it is
**memory-safe** (no use-after-free). The worst case is a single cosmetically torn frame
(positions from two adjacent steps), which self-corrects next frame. No locking of the
user's path is required (preserving the zero-overhead principle).

### State spec
`mj_getState`/`mj_setState` with `spec = mjSTATE_PHYSICS | mjSTATE_CTRL | mjSTATE_MOCAP_POS
| mjSTATE_MOCAP_QUAT | mjSTATE_XFRC_APPLIED` (covers geometry, contact forces, mocap, and
perturbation visuals). Easy to widen later — it's just a longer vector.

### Why ZMQ (not raw mmap)
Payload is tiny and a hand-rolled cross-process seqlock was the riskiest piece. PUB/SUB +
`CONFLATE=1` gives "render newest, drop stale" for free, with explicit, loggable
connection errors. Transport: `tcp://127.0.0.1:<ephemeral>` (uniform across
macOS/Linux/Windows) or `ipc://` on unix.

## 5. Protocol

- **Model handshake (startup, once):** parent `mj_saveModel` → temp `.mjb` in `tempdir()`
  (PID in name); child `mj_loadModel`. A model hash is exchanged; mismatch → explicit
  error.
- **State stream (main → child, per frame):** `[seq::UInt64, nstate::Int64,
  state::Float64[nstate]]` as raw bytes. Child `mj_setState` + `mj_forward` + render.
- **Input stream (child → main, optional):** heartbeat-ack, window-close, and (future)
  perturbation forces. View-only mode needs only heartbeat + close.
- **Liveness:** stdin pipe (EOF watchdog) + periodic ZMQ heartbeat.

## 6. Lifecycle, seamlessness & orphan safety

### Startup
First `visualise!(m, d; background=true)`:
1. parent binds ZMQ sockets, writes temp `.mjb`,
2. launches the child with `open(cmd, "w")` where `cmd = Base.julia_cmd()` +
   `--project=<active project>` running a bundled `renderer_main.jl`; **the parent holds
   the child's stdin write-end open** (used purely as a liveness pipe), config passed via
   ARGS/env,
3. waits (bounded, with timeout) for the child's "ready" message,
4. spawns a **writer task** (`Threads.@spawn`) that `mj_getState`s and PUBs at ~60 Hz
   (needs `nthreads ≥ 2`; warn loudly otherwise),
5. returns a `BackgroundViz` handle; the REPL is immediately free.

The user then runs their loop / `step!` exactly as normal. `sync!(viz, m, d)` is also
exposed for an explicit/forced push.

### Orphan prevention (REPL crash must not orphan the child)
A crash (segfault, `kill -9`, closed terminal) skips `atexit`/finalizers, so cleanup
cannot depend on the parent. Layered defenses, primary first:

1. **stdin-pipe EOF watchdog (primary, robust to SIGKILL/segfault, cross-platform):** the
   child runs `@async` reading its stdin; the OS *guarantees* it closes the parent's pipe
   fds on process death, so the child sees EOF and calls `exit()`. No timing assumptions.
2. **`prctl(PR_SET_PDEATHSIG, SIGTERM)` on Linux/WSL2:** kernel signals the child the
   instant the parent dies (belt-and-suspenders).
3. **ZMQ heartbeat timeout:** if no heartbeat for N seconds, child exits (generous timeout
   so a busy/GC-pausing parent doesn't false-trigger — the writer thread keeps
   heart-beating even during tight loops).
4. **Clean path:** `close(viz)` sends an exit message, closes the stdin pipe, `wait`s on
   the process, removes temp files; wired to a finalizer + `atexit` for normal shutdowns.

## 7. Implementation steps (minimal, incremental)

1. **`Project.toml` / `src/MuJoCo.jl`:** add `ZMQ` as a weakdep + to `VisualiserExt`
   extension deps; update `init_visualiser`/`install_visualiser` package lists.
2. **`src/visualiser.jl`:** declare `BackgroundViz`, `sync!`, `Base.close`, and the
   `background` keyword (stubs + docstrings) in the `Visualiser` module so the public API
   exists without the extension loaded.
3. **`ext/VisualiserExt/ipc.jl`** (new): ZMQ setup, state-vector (de)serialization,
   model save/load + hash, heartbeat helpers.
4. **`ext/VisualiserExt/renderer_main.jl`** (new): child entrypoint — parse args, load
   model + own `Data`, build GL context + scene, connect ZMQ, install stdin-EOF watchdog +
   `PR_SET_PDEATHSIG`, then loop: recv state → `mj_setState`/`mj_forward` (in try/catch) →
   `mjv_updateScene` (local camera) → `mjr_render` → poll GLFW. Reuses existing
   window/manager/overlay/camera-input code.
5. **`ext/VisualiserExt/visualiser.jl`:** implement the `background=true` branch — spawn
   child (stdin pipe), writer task (`mj_getState` + PUB), `sync!`, `close`, finalizer,
   `atexit`.
6. **Existing modes untouched.** `background=false` keeps the current in-process threaded
   path verbatim.

## 8. Testing plan

- **Unit (no window):**
  - state round-trip: `mj_getState`(live) → ZMQ → `mj_setState`(child copy) →
    `mj_forward`; assert `get_physics_state` equality and live `data` unchanged.
  - `CONFLATE` behaviour: send N states, assert only the latest is received.
  - model round-trip: `mj_saveModel` → `mj_loadModel`, assert dims + hash match.
  - **zero-overhead check:** with `background=false`, assert no extra tasks/processes are
    spawned and the `Model`/`Data` code paths are unchanged.
- **Integration (headless-friendly, CI-safe):**
  - child launched with `MUJOCO_VIZ_HEADLESS=1` (skips GLFW, still connects ZMQ, mirrors
    state, emits heartbeat); verify handshake, state propagation, clean shutdown.
  - **orphan test (key):** start parent+child, `kill -9` the parent, assert the child
    exits within a bounded time (validates the stdin-EOF watchdog). Repeat for terminal
    close (SIGHUP).
  - lifecycle: `close(viz)` exits child; `atexit` cleans temp files; reopening works.
- **Manual / visual (local display):**
  - `examples/visualise_background.jl`: cartpole, `visualise!(...; background=true)`, REPL
    control loop; confirm live updates + interactive REPL + smooth local camera; tight-loop
    test with `nthreads ≥ 2`.
- **Regression:** existing in-process `visualise!` tests pass unchanged.

## 9. Pain points, risks, and how this could backfire

- **`nthreads == 1`.** The writer task needs a second thread; with one thread a tight,
  non-yielding REPL loop starves it and the window goes stale. We require/warn for
  `JULIA_NUM_THREADS ≥ 2` and expose `sync!` as a manual fallback. (We deliberately do
  **not** hook `step!`, to preserve the zero-overhead principle.)
- **Torn `getState` reads.** The writer reads live `Data` without locking the user's
  `step!`. Touches only fixed-size buffers (never the arena), so the worst case is one
  cosmetically inconsistent frame — never a crash. A `sync!`/quiescent push is available if
  exactness matters.
- **Two MuJoCo instances / model drift.** Parent and child each load the model; if the
  user reloads/edits the model mid-session the child won't know. Mitigation: model hash in
  the handshake + clear error; document that changing the model means restarting the
  window. (This is the main cost of symmetric `mjData`.)
- **`mj_forward` in the child.** Safe on already-valid states; guarded by `try/catch` so a
  pathological state skips a frame instead of crashing. A user who hand-sets an invalid
  state and never calls `forward!` in main could see it error first in the child's log —
  acceptable and logged.
- **Child startup latency & deps.** First launch pays Julia + package load + precompile
  (seconds); the child needs the visualiser deps (incl. `ZMQ`) in the **same project**.
  Sysimage deferred.
- **Networking surface.** `tcp://127.0.0.1` opens a loopback port (ephemeral mitigates
  collisions; bind loopback only). `ipc://` avoids ports on unix but isn't uniform on
  Windows.
- **Debuggability shifts to the child.** Child stdout/stderr must be tee'd to a log file
  (and optionally surfaced to the parent) or render-side failures look silent. Logging is
  mandatory.
- **Heartbeat false-positives.** Too tight a heartbeat timeout could kill the child during
  a long parent GC pause; the stdin-EOF watchdog is the real guarantee, so the heartbeat
  timeout can be generous.
- **WSL2 note.** Your dev box is WSL2: the child still needs a working display (WSLg /
  X / Wayland) to open a window. Headless integration tests avoid this; visual
  verification needs a display.
- **Maintenance burden.** A genuinely separate code path beside the in-process
  visualiser, justified by the macOS requirement. If that requirement ever relaxes,
  hardening the existing threaded path would be simpler.

## 10. Appendix — codebase ground truth (verified, re-check before editing)

Paths are relative to the package root (`.../MuJoCo.jl/`). Line numbers are approximate
and may drift — confirm with a quick read/grep.

**Package layout**
- `src/MuJoCo.jl` — top-level module. `init_visualiser()`/`install_visualiser()` list the
  visualiser deps (≈ lines 221–246); add `ZMQ` there. `get_physics_state`/
  `set_physics_state!` wrap `mj_getState`/`mj_setState` with `mjSTATE_PHYSICS` (≈ 179–197).
- `src/visualiser.jl` — the `Visualiser` submodule; declares `visualise!` (generic, no
  methods) + exports (≈ lines 41–95). Add `BackgroundViz`, `sync!`, `Base.close` stubs +
  the `background` kw docstring here so the public API exists without the extension loaded.
- `src/wrappers.jl` — `Model` (`mutable struct`, holds `internal_pointer::Ptr{mjModel}`,
  ≈ line 12) and `Data` (holds `internal_pointer::Ptr{mjData}` + `model::Model`, ≈ line
  23). Both have finalizers calling `mj_deleteModel`/`mj_deleteData`. **Pointer wrappers —
  do not memcpy across processes.**
- `src/io.jl` — `load_model(path[, type])`, `model_type`, `sample_model_and_data()`.
- `Project.toml` — `[weakdeps]` + `[extensions] VisualiserExt = [...]` (≈ lines 13–24).
  MuJoCo_jll is pinned (`3.1.6`), so C struct layouts are stable for this package version.

**Extension layout (`ext/VisualiserExt/`)**
- `VisualiserExt.jl` — module entry; `include`s the files below; `__init__` warns when
  `Threads.nthreads() == 1` (≈ 74–79). Add `using ...ZMQ` and `include("ipc.jl")` /
  `include("renderer_main.jl")` here.
- `visualiser.jl` — current `MuJoCo.Visualiser.visualise!` method (≈ lines 3–34) +
  `run!`/`runui!`/`runphysics!`/`prepare!`/`render!`. Today it spawns the engine via
  `Threads.@spawn` and sets `GLFW.ENABLE_THREAD_ASSERTIONS[] = false`. Add the
  `background` branch here; keep the existing path as-is.
- `types.jl` — `PhysicsState`, `UIState`, `Engine` (+ `Engine(...)` ctor that calls
  `mjv_makeScene`/`mjr_makeContext`/`create_window`).
- `glfw.jl` — `create_window` (≈ 58–65), `WindowManager`, event structs, input callbacks,
  camera/mouse handlers. The child reuses this for input + local camera.
- `modes.jl` — `EngineMode`s (`PassiveDynamics`, `Controller`, `Trajectory`) and
  `forwardstep!`/`pausestep!`. **In-process modes only; leave untouched** (background mode
  lives in the writer task, not here).
- `functions.jl`, `defaulthandlers.jl`, `util.jl`, `ratetimer.jl`, `gclobals.jl` — support
  code (overlays, scene prep, rate timing, C globals).

**Key MuJoCo C functions (already wrapped in `src/LibMuJoCo/functions.jl`)**
- `mj_stateSize(m, spec) -> Cint` (≈ 1168), `mj_getState(m, d, state, spec)` (≈ 1176),
  `mj_setState(m, d, state, spec)` (≈ 1184) — state (de)serialization. `state` is a
  `Ptr{mjtNum}`/`Vector{Float64}` of length `mj_stateSize`.
- `mj_saveModel(m, filename, buffer, buffer_sz)` (≈ 648) and `mj_loadModel` — model
  transfer via temp `.mjb`. `mj_copyData(dest, m, src)` exists (≈ 688) but is **in-process
  only** (fixes up arena pointers); not usable across processes.
- State spec enum values live in `src/LibMuJoCo/` (`mjSTATE_PHYSICS`, `mjSTATE_CTRL`,
  `mjSTATE_MOCAP_POS`, `mjSTATE_MOCAP_QUAT`, `mjSTATE_XFRC_APPLIED`, …). Build the spec
  mask from these (see §4 "State spec").

**Existing public API to preserve**
```julia
visualise!(m::Model, d::Data;
           controller=nothing, trajectories=nothing,
           channel=nothing, preferred_monitor=nothing,
           resolution=nothing, run_threaded=true)
```
Add `background=false` as a new keyword. When `false`, behaviour is exactly as today (so
`examples/visualise.jl` and existing tests keep passing). When `true`, return a
`BackgroundViz` handle instead of `(phys, rendertask)`.

**New files to create**
- `ext/VisualiserExt/ipc.jl`
- `ext/VisualiserExt/renderer_main.jl`
- `examples/visualise_background.jl`
- tests under the package's test setup (uses `TestItemRunner`/`TestItem` — see
  `Project.toml [extras]/[targets]`).

**Environment notes**
- Dev box is **WSL2**: GLFW needs a working display (WSLg/X/Wayland) for visual checks;
  the `MUJOCO_VIZ_HEADLESS=1` path must require none so CI stays green.
- Launch the child with `Base.julia_cmd()` + `--project=$(Base.active_project())` and pass
  config (ZMQ endpoint, `.mjb` path, state spec, parent PID) via env/ARGS. Hold the
  child's **stdin** open in the parent for the EOF watchdog.
