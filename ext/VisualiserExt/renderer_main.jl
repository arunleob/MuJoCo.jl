# Child renderer process for the background visualiser (design B).
#
# This file is `include`d into VisualiserExt so it can reuse the extension internals
# (UIState, create_window, WindowManager, camera handlers, scene/context helpers). The
# child process is launched by the parent as:
#
#   julia --project=<proj> -e 'using MuJoCo; MuJoCo.init_visualiser();
#                              MuJoCo.Visualiser._bg_child_entry()'
#
# with configuration passed via environment variables. The child:
#   1. loads the model from the temp .mjb handshake file and creates its own Data,
#   2. connects ZMQ (state SUB from parent, input PUB to parent),
#   3. installs liveness watchdogs (stdin-EOF primary, PR_SET_PDEATHSIG on Linux),
#   4. loops: recv newest state -> mj_setState + mj_forward (try/catch) ->
#      mjv_updateScene (local camera) -> mjr_render -> poll GLFW.
#
# With MUJOCO_VIZ_HEADLESS=1 the GL parts are skipped entirely (CI-safe): it still connects
# ZMQ, mirrors state and stays alive, which exercises the IPC + lifecycle without a display.

############ Config ############

struct BgChildConfig
    state_endpoint::String
    input_endpoint::String
    mjb::String
    model_hash::String
    spec::Int
    parent_pid::Int
    headless::Bool
    no_state_timeout::Float64
    resolution::Union{Nothing,Tuple{Int,Int}}
end

function _bg_env(key, default)
    v = get(ENV, key, "")
    return isempty(v) ? default : v
end

function _bg_config_from_env()
    res = let s = _bg_env("MUJOCO_VIZ_RESOLUTION", "")
        if isempty(s)
            nothing
        else
            parts = parse.(Int, split(s, ','))
            (parts[1], parts[2])
        end
    end
    return BgChildConfig(
        _bg_env("MUJOCO_VIZ_STATE_ENDPOINT", ""),
        _bg_env("MUJOCO_VIZ_INPUT_ENDPOINT", ""),
        _bg_env("MUJOCO_VIZ_MJB", ""),
        _bg_env("MUJOCO_VIZ_MODEL_HASH", ""),
        parse(Int, _bg_env("MUJOCO_VIZ_SPEC", string(BG_STATE_SPEC))),
        parse(Int, _bg_env("MUJOCO_VIZ_PARENT_PID", "0")),
        _bg_env("MUJOCO_VIZ_HEADLESS", "0") == "1",
        parse(Float64, _bg_env("MUJOCO_VIZ_NO_STATE_TIMEOUT", "10.0")),
        res,
    )
end

############ Logging ############

_bg_log(msg) = (println("[mujoco-bgviz child $(getpid())] ", msg); flush(stdout))

############ Liveness watchdogs ############

# Primary, cross-platform: the OS guarantees the parent's stdin pipe fds close on parent
# death (including kill -9 / segfault / closed terminal), so the child sees EOF and exits.
function _bg_install_stdin_watchdog()
    @async begin
        try
            eof(stdin)  # blocks until the parent closes the pipe (EOF)
        catch
        end
        _bg_log("stdin EOF detected — parent gone, exiting")
        exit(0)
    end
    return nothing
end

# Belt-and-suspenders on Linux/WSL2: the kernel sends SIGTERM the instant the parent dies.
function _bg_install_pdeathsig()
    @static if Sys.islinux()
        try
            PR_SET_PDEATHSIG = Cint(1)
            SIGTERM = Culong(15)
            ccall(:prctl, Cint, (Cint, Culong, Culong, Culong, Culong),
                  PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0)
        catch err
            _bg_log("prctl(PR_SET_PDEATHSIG) failed (non-fatal): $err")
        end
    end
    return nothing
end

############ Camera input handlers (view-only, local camera) ############

function _bg_child_handlers(ui::UIState, m::Model, d::Data, shouldexit::Ref{Bool})
    return [
        onevent(MouseMoveEvent) do s, ev
            ev.isdrag || return
            sdx = ev.dx / s.width
            sdy = ev.dy / s.height
            action = if s.right
                s.shift ? LibMuJoCo.mjMOUSE_MOVE_H : LibMuJoCo.mjMOUSE_MOVE_V
            elseif s.left
                s.shift ? LibMuJoCo.mjMOUSE_ROTATE_H : LibMuJoCo.mjMOUSE_ROTATE_V
            else
                LibMuJoCo.mjMOUSE_ZOOM
            end
            LibMuJoCo.mjv_moveCamera(m, action, sdx, sdy, ui.scn, ui.cam)
        end,

        onscroll(what = "Zoom camera") do s, ev
            LibMuJoCo.mjv_moveCamera(m, LibMuJoCo.mjMOUSE_ZOOM, 0.0, 0.05 * ev.dy, ui.scn, ui.cam)
        end,

        onevent(ButtonEvent) do s, ev
            ev.isdoubleclick || return
            selpnt = zeros(MVector{3,Float64})
            selgeom, selflexid, selskin = Ref(Cint(0)), Ref(Cint(0)), Ref(Cint(0))
            selbody = LibMuJoCo.mjv_select(
                m, d, ui.vopt,
                s.width / s.height, s.x / s.width, (s.height - s.y) / s.height,
                ui.scn, selpnt, selgeom, selflexid, selskin,
            )
            if isright(ev.button)
                selbody >= 0 && (ui.cam.lookat .= selpnt)
                if s.control && selbody > 0
                    ui.cam.type = LibMuJoCo.mjCAMERA_TRACKING
                    ui.cam.trackbodyid = selbody
                    ui.cam.fixedcamid = -1
                end
            elseif isleft(ev.button) && selbody >= 0
                ui.cam.lookat .= selpnt
            end
        end,

        onkey(GLFW.KEY_ESCAPE, what = "Quit") do s, ev
            ispress_or_repeat(ev.action) && (shouldexit[] = true)
        end,

        onkey(GLFW.KEY_A, MOD_CONTROL, what = "Align camera scale") do s, ev
            ispress_or_repeat(ev.action) && alignscale!(ui, m)
        end,

        onkey(GLFW.KEY_TAB, what = "Change camera view") do s, ev
            if ispress(ev.action)
                ui.cam.fixedcamid += 1
                ui.cam.type = LibMuJoCo.mjCAMERA_FIXED
                if ui.cam.fixedcamid >= m.ncam
                    ui.cam.fixedcamid = -1
                    ui.cam.type = LibMuJoCo.mjCAMERA_FREE
                end
            end
        end,
    ]
end

############ Mirror + render core ############

# Apply a received state frame to the child's Data. Returns true on success. Guarded so a
# pathological state skips a frame (keeping the last good render) rather than crashing.
function _bg_apply_state!(m::Model, d::Data, state::Vector{Float64}, spec::Int)
    try
        bg_set_state!(m, d, state, spec)
        LibMuJoCo.mj_forward(m, d)
        return true
    catch err
        _bg_log("skipping frame, mj_setState/mj_forward failed: $err")
        return false
    end
end

############ Entrypoint ############

function Visualiser._bg_child_entry()
    cfg = _bg_config_from_env()
    _bg_log("starting (headless=$(cfg.headless), parent_pid=$(cfg.parent_pid))")

    _bg_install_pdeathsig()
    _bg_install_stdin_watchdog()

    # --- Model handshake ---
    isfile(cfg.mjb) || error("background visualiser: model file not found: $(cfg.mjb)")
    if !isempty(cfg.model_hash)
        actual = bg_model_hash(cfg.mjb)
        actual == cfg.model_hash || error(
            "background visualiser: model hash mismatch (parent=$(cfg.model_hash), child=$actual). " *
            "The model was likely changed mid-session; restart the window.")
    end
    m = bg_load_model(cfg.mjb)
    d = MuJoCo.init_data(m)
    nstate = bg_state_size(m, cfg.spec)
    _bg_log("model loaded, nstate=$nstate")

    # --- ZMQ ---
    ctx = ZMQ.Context()
    state_sock = bg_connect_sub(ctx, cfg.state_endpoint)
    input_sock = isempty(cfg.input_endpoint) ? nothing : bg_connect_pub(ctx, cfg.input_endpoint)

    shouldexit = Ref(false)
    got_first_state = false
    last_state_time = time()

    send_ready() = input_sock !== nothing && (try; bg_send(input_sock, UInt8[MSG_READY]); catch; end)
    send_close() = input_sock !== nothing && (try; bg_send(input_sock, UInt8[MSG_CLOSE]); catch; end)

    # announce readiness a few times to beat PUB/SUB slow-joiner
    for _ in 1:5
        send_ready()
        sleep(0.02)
    end

    cleanup = function ()
        try; state_sock !== nothing && close(state_sock); catch; end
        try; input_sock !== nothing && close(input_sock); catch; end
        try; close(ctx); catch; end
    end

    # Returns :exit if an exit sentinel was received, :ok otherwise. Updates Data in place.
    handle_incoming = function ()
        msg = bg_recv_latest(state_sock)
        msg === nothing && return :ok
        seq, n, state = deserialize_state(msg)
        if n < 0
            _bg_log("received exit sentinel from parent")
            return :exit
        end
        last_state_time = time()
        if !got_first_state
            got_first_state = true
            _bg_log("first state received")
        end
        if n == nstate
            _bg_apply_state!(m, d, state, cfg.spec)
        else
            _bg_log("state size mismatch (got $n, expected $nstate) — skipping frame")
        end
        return :ok
    end

    timed_out = function ()
        if (time() - last_state_time) > cfg.no_state_timeout
            _bg_log("no state for $(cfg.no_state_timeout)s — assuming parent gone, exiting")
            return true
        end
        return false
    end

    if cfg.headless
        _bg_run_headless(cfg, m, d, shouldexit, handle_incoming, timed_out, send_ready, () -> got_first_state, cleanup)
    else
        _bg_run_gl(cfg, m, d, shouldexit, handle_incoming, timed_out, send_ready, send_close, () -> got_first_state, cleanup)
    end
    return nothing
end

############ Headless loop (no display, CI-safe) ############

function _bg_run_headless(cfg, m, d, shouldexit, handle_incoming, timed_out, send_ready, got_first_state, cleanup)
    _bg_log("entering headless loop")
    try
        while !shouldexit[]
            handle_incoming() === :exit && break
            got_first_state() || send_ready()
            timed_out() && break
            sleep(1 / 60)
        end
    finally
        cleanup()
        _bg_log("headless loop exited")
    end
    return nothing
end

############ GL render loop ############

function _bg_run_gl(cfg, m, d, shouldexit, handle_incoming, timed_out, send_ready, send_close, got_first_state, cleanup)
    GLFW.ENABLE_THREAD_ASSERTIONS[] = false
    window_size = cfg.resolution === nothing ? default_windowsize() : cfg.resolution

    ui = UIState()
    window = create_window(window_size..., "MuJoCo.jl (background)")
    manager = WindowManager(window)

    LibMuJoCo.mjv_makeScene(m, ui.scn, MAXGEOM)
    LibMuJoCo.mjr_makeContext(m, ui.con, LibMuJoCo.mjFONTSCALE_150)
    alignscale!(ui, m)
    init_figsensor!(ui.figsensor)

    # Sensible default render flags, matching the in-process visualiser.
    _toggle!(ui.scn.flags, 1)   # shadows
    _toggle!(ui.scn.flags, 3)   # reflections
    ui.vopt.label = 14          # label contact forces
    _toggle!(ui.vopt.flags, 16) # show contact force
    _toggle!(ui.vopt.flags, 17)

    pert = VisualiserPerturb()

    register!(manager, _bg_child_handlers(ui, m, d, shouldexit)...)

    GLFW.ShowWindow(window)
    _bg_log("entering GL render loop")

    try
        while !shouldexit[]
            if handle_incoming() === :exit
                break
            end
            got_first_state() || send_ready()

            GLFW.PollEvents()

            LibMuJoCo.mjv_updateScene(m, d, ui.vopt, pert, ui.cam, LibMuJoCo.mjCAT_ALL, ui.scn)

            w, h = GLFW.GetFramebufferSize(window)
            rect = mjrRect(Cint(0), Cint(0), Cint(w), Cint(h))
            LibMuJoCo.mjr_render(rect, ui.scn, ui.con)
            GLFW.SwapBuffers(window)

            if GLFW.WindowShouldClose(window)
                shouldexit[] = true
            end

            timed_out() && break
            yield()
        end
    finally
        send_close()
        try; GLFW.DestroyWindow(window); catch; end
        cleanup()
        _bg_log("GL render loop exited")
    end
    return nothing
end
