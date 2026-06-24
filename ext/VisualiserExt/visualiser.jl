# Adapted from https://github.com/Lyceum/LyceumMuJoCoViz.jl

function MuJoCo.Visualiser.visualise!(
    m::Model, d::Data; 
    controller = nothing, 
    trajectories = nothing,
    channel::Union{Channel, Nothing} = nothing, 
    preferred_monitor = nothing,
    resolution::Union{Tuple{Integer, Integer}, Nothing} = nothing,
    run_threaded = true,
    background::Bool = false,
)
    if background
        controller === nothing || @warn "background=true ignores the `controller` keyword: the REPL drives the simulation, the window only mirrors `data`."
        trajectories === nothing || @warn "background=true ignores the `trajectories` keyword (view-only mirror mode)."
        channel === nothing || @warn "background=true ignores the `channel` keyword."
        return _start_background_viz(m, d; resolution = resolution, preferred_monitor = preferred_monitor)
    end

    modes = EngineMode[]
    !isnothing(controller) && push!(modes, Controller(controller))
    !isnothing(trajectories) && push!(modes, Trajectory(trajectories))
    push!(modes, PassiveDynamics())

    window_size = if isnothing(resolution)
        default_windowsize()
    else
                @assert resolution[1] > 0 "Width of resolution should be greater than 0."
        @assert resolution[2] > 0 "Height of resolution should be greater than 0."
        resolution
    end

    phys = PhysicsState(m, d)
    if run_threaded
        GLFW.ENABLE_THREAD_ASSERTIONS[] = false # Make sure we can run threaded
        rendertask = Threads.@spawn run!(Engine(window_size, m, d, Tuple(modes), phys), channel = channel, preferred_monitor=preferred_monitor)
        return phys, rendertask
    else
        run!(Engine(window_size, m, d, Tuple(modes), phys), channel = channel, preferred_monitor=preferred_monitor)
        return nothing
    end
end

"""
Run the visualiser engine
"""
function run!(e::Engine; channel::Channel = nothing, preferred_monitor = nothing)
        # Have shadows and reflection off by default
    _toggle!(e.ui.scn.flags, 1) #Shadow
    _toggle!(e.ui.scn.flags, 3) #Reflections

    # Show and label contact forces by default
    e.ui.vopt.label = 14 # Label contact force
    _toggle!(e.ui.vopt.flags, 16) # Show contact force
    _toggle!(e.ui.vopt.flags, 17) # Show contact force

    # Render the first frame before opening window
    prepare!(e)
    e.ui.refreshrate = GetRefreshRate()
    e.ui.lastrender = time()

    # Set window position
    if preferred_monitor !== nothing
        preferred_monitor = clamp(preferred_monitor, 1, length(GLFW.GetMonitors()))
        monitor_pos = GLFW.GetMonitorPos(GLFW.GetMonitors()[preferred_monitor])
        monitor_data = GLFW.GetVideoMode(GLFW.GetMonitors()[preferred_monitor])
        GLFW.SetWindowSize(e.manager.state.window, 1440, 810)
        GLFW.SetWindowPos(e.manager.state.window, Int(floor(monitor_pos.x + monitor_data.width/2 - 1440/2)), Int(floor(monitor_pos.y + monitor_data.height/2 - 810/2)))
    end

    GLFW.ShowWindow(e.manager.state.window)

    # Run the simulation/mode in a different thread
    modetask = Threads.@spawn runphysics!(e)

    # Print help info
    println(ASCII)
    println("Press \"F1\" to show the help message.")

    # Run the visuals
    runui!(e, channel = channel)
    wait(modetask)
    return nothing
end

"""
Run the UI
"""
function runui!(e::Engine; channel::Channel = nothing)
    shouldexit = false
    trecord = 0.0
    try
        while !shouldexit

            # Check for window interaction and prepare visualisation
            @lock e.phys.lock begin
                GLFW.PollEvents()
                prepare!(e)
            end

            # Render
            render!(e)
            trender = time()

            # Match the rendering rate to desired rates
            rt = 1 / (trender - e.ui.lastrender)
            @lock e.ui.lock begin
                e.ui.refreshrate = RNDGAMMA * e.ui.refreshrate + (1 - RNDGAMMA) * rt
                e.ui.lastrender = trender
                shouldexit = e.ui.shouldexit | GLFW.WindowShouldClose(e.manager.state.window)
            end

            # Handle frame recording
            tnow = time()
            if e.ffmpeghandle !== nothing && tnow - trecord > 1 / e.min_refreshrate
                trecord = tnow
                recordframe(e)
            end

            # Check for external signals
            if channel != nothing && isready(channel)
                shouldexit = take!(channel)
            end

            yield() # Visualisation should give way to running the physics model
        end
    finally
        @lock e.ui.lock begin
            e.ui.shouldexit = true
        end
        GLFW.DestroyWindow(e.manager.state.window)
    end
    return
end

"""
Prepare the visualisation engine for rendering
"""
function prepare!(e::Engine)
    ui, p = e.ui, e.phys
    m, d = p.model, p.data
    LibMuJoCo.mjv_updateScene(
        m, 
        d, 
        ui.vopt, 
        p.pert, 
        ui.cam, 
        LibMuJoCo.mjCAT_ALL,
        ui.scn
    )
    prepare!(ui, p, mode(e))
    return e
end

"""
Render a frame
"""
function render!(e::Engine)
    w, h = GLFW.GetFramebufferSize(e.manager.state.window)
    rect = mjrRect(Cint(0), Cint(0), Cint(w), Cint(h))
    LibMuJoCo.mjr_render(rect, e.ui.scn, e.ui.con)
    e.ui.showinfo && overlay_info(rect, e)
    GLFW.SwapBuffers(e.manager.state.window)
    return nothing
end

"""
Run the MuJoCo model.

This function handles simulating the model in pause, forward, and reverse mode.
Note that reverse mode is only implemented for the `Trajectory` EngineMode.
"""
function runphysics!(e::Engine)
    p = e.phys
    ui = e.ui
    resettime!(p) # reset sim and world clocks to 0

    try
        while true
            shouldexit, lastrender, reversed, paused, refrate, = @lock_nofail ui.lock begin
                ui.shouldexit, ui.lastrender, ui.reversed, ui.paused, ui.refreshrate
            end

            if shouldexit
                break
            elseif (time() - lastrender) > 1 / e.min_refreshrate
                yield()
                continue
            else
                @lock p.lock begin
                    elapsedworld = time(p.timer)

                    # advance sim
                    if ui.paused
                        pausestep!(p, mode(e))
                    elseif ui.reversed && p.elapsedsim > elapsedworld
                        reversestep!(p, mode(e))
                        p.elapsedsim -= timestep(p.model)
                    elseif !ui.reversed && p.elapsedsim < elapsedworld
                        forwardstep!(p, mode(e))
                        p.elapsedsim += timestep(p.model)
                    end
                end
            end
        end
    finally
        @lock ui.lock begin
            ui.shouldexit = true
        end
    end
    return nothing
end


############################################################################
#### Background visualiser (separate child renderer process — design B)
############################################################################

# Registry of live handles so atexit can tear down any windows left open on a clean exit.
const _BG_ACTIVE = Set{BackgroundViz}()
const _BG_ATEXIT_REGISTERED = Ref(false)

function _bg_register_atexit!()
    if !_BG_ATEXIT_REGISTERED[]
        atexit() do
            for viz in collect(_BG_ACTIVE)
                try
                    close(viz)
                catch
                end
            end
        end
        _BG_ATEXIT_REGISTERED[] = true
    end
    return nothing
end

"""
    _start_background_viz(m, d; resolution, preferred_monitor) -> BackgroundViz

Parent-side startup for `visualise!(m, d; background=true)`. Binds ZMQ sockets, ships the
model via a temp `.mjb`, launches the child renderer process (holding its stdin open as a
liveness pipe), waits for the child's ready handshake, then spawns the writer task that
streams state at ~60 Hz. Returns immediately so the REPL stays free.
"""
function _start_background_viz(m::Model, d::Data; resolution = nothing, preferred_monitor = nothing)
    if Threads.nthreads() < 2
        @warn "background visualiser: JULIA_NUM_THREADS < 2. The parent writer task cannot " *
              "run during tight, non-yielding REPL loops, so the window may go stale. " *
              "Set JULIA_NUM_THREADS ≥ 2, or call `sync!(viz, m, d)` manually to push frames."
    end

    spec = BG_STATE_SPEC
    nstate = bg_state_size(m, spec)

    ctx = ZMQ.Context()
    state_sock, state_ep = bg_bind_pub(ctx)
    input_sock, input_ep = bg_bind_sub(ctx)

    mjb_path = bg_mjb_path()
    bg_save_model(m, mjb_path)
    model_hash = bg_model_hash(mjb_path)

    log_path = joinpath(tempdir(), "mujoco_bgviz_$(getpid())_$(rand(UInt32)).log")

    bootstrap = "using MuJoCo; MuJoCo.init_visualiser(); MuJoCo.Visualiser._bg_child_entry()"
    juliacmd = Base.julia_cmd()
    proj = Base.active_project()
    base_cmd = `$(juliacmd) --project=$(proj) --startup-file=no -e $(bootstrap)`

    envpairs = [
        "MUJOCO_VIZ_STATE_ENDPOINT" => state_ep,
        "MUJOCO_VIZ_INPUT_ENDPOINT" => input_ep,
        "MUJOCO_VIZ_MJB" => mjb_path,
        "MUJOCO_VIZ_MODEL_HASH" => model_hash,
        "MUJOCO_VIZ_SPEC" => string(spec),
        "MUJOCO_VIZ_PARENT_PID" => string(getpid()),
        "MUJOCO_VIZ_HEADLESS" => get(ENV, "MUJOCO_VIZ_HEADLESS", "0"),
    ]
    if resolution !== nothing
        push!(envpairs, "MUJOCO_VIZ_RESOLUTION" => "$(resolution[1]),$(resolution[2])")
    end

    cmd = pipeline(addenv(base_cmd, envpairs...); stdout = log_path, stderr = log_path)
    process = open(cmd, "w")  # child stdin is a pipe; held open as the EOF watchdog

    # --- wait for the child's ready handshake (bounded) ---
    ready_timeout = 60.0
    t0 = time()
    ready = false
    while (time() - t0) < ready_timeout
        if !Base.process_running(process)
            logtxt = isfile(log_path) ? read(log_path, String) : ""
            _bg_cleanup_files(mjb_path, log_path)
            error("background visualiser: child process exited during startup.\n--- child log ---\n$logtxt")
        end
        msg = bg_recv_latest(input_sock)
        if msg !== nothing && !isempty(msg) && msg[1] == MSG_READY
            ready = true
            break
        end
        sleep(0.02)
    end
    if !ready
        try; close(process); catch; end
        try; close(state_sock); close(input_sock); close(ctx); catch; end
        _bg_cleanup_files(mjb_path, log_path)
        error("background visualiser: timed out after $(ready_timeout)s waiting for the child renderer to start. See log: $log_path")
    end

    viz = BackgroundViz()
    viz.process = process
    viz.stdin_pipe = process
    viz.ctx = ctx
    viz.state_socket = state_sock
    viz.input_socket = input_sock
    viz.model = m
    viz.data = d
    viz.spec = spec
    viz.nstate = nstate
    viz.seq = Ref(UInt64(0))
    viz.endpoint = state_ep
    viz.input_endpoint = input_ep
    viz.mjb_path = mjb_path
    viz.log_path = log_path
    viz.rate_hz = 60.0
    viz.lock = ReentrantLock()
    viz.closed = Ref(false)

    push!(_BG_ACTIVE, viz)
    _bg_register_atexit!()
    finalizer(_bg_finalize, viz)

    viz.writer_task = Threads.@spawn _bg_writer_loop(viz)

    @info "Background visualiser running in a separate process (PID $(getpid(process))). The REPL is free; close it with `close(viz)`."
    return viz
end

function _bg_writer_loop(viz::BackgroundViz)
    state = Vector{Float64}(undef, viz.nstate)
    dt = 1 / viz.rate_hz
    try
        while !viz.closed[]
            if !Base.process_running(viz.process)
                viz.closed[] = true
                break
            end
            @lock viz.lock begin
                try
                    bg_get_state!(state, viz.model, viz.data, viz.spec)
                    viz.seq[] += 1
                    bg_send(viz.state_socket, serialize_state(viz.seq[], state))
                catch err
                    @warn "background visualiser writer error" exception = err
                end
                # Watch for the child signalling that its window was closed.
                msg = bg_recv_latest(viz.input_socket)
                if msg !== nothing && !isempty(msg) && msg[1] == MSG_CLOSE
                    viz.closed[] = true
                end
            end
            viz.closed[] && break
            sleep(dt)
        end
    catch err
        @warn "background visualiser writer task terminated" exception = err
    end
    return nothing
end

function MuJoCo.Visualiser.sync!(viz::BackgroundViz, m::Model, d::Data)
    viz.closed[] && return viz
    state = Vector{Float64}(undef, viz.nstate)
    @lock viz.lock begin
        bg_get_state!(state, m, d, viz.spec)
        viz.seq[] += 1
        bg_send(viz.state_socket, serialize_state(viz.seq[], state))
    end
    return viz
end

function Base.isopen(viz::BackgroundViz)
    isdefined(viz, :closed) || return false
    return !viz.closed[] && isdefined(viz, :process) && Base.process_running(viz.process)
end

function Base.close(viz::BackgroundViz)
    (isdefined(viz, :closed) && viz.closed[]) && return _bg_finalize(viz)
    isdefined(viz, :closed) && (viz.closed[] = true)

    # Stop the writer task first so no one else touches the sockets.
    if isdefined(viz, :writer_task)
        try
            wait(viz.writer_task)
        catch
        end
    end

    # Ask the child to exit cleanly (fast path), then close stdin (EOF watchdog backup).
    if isdefined(viz, :state_socket)
        try
            @lock viz.lock bg_send(viz.state_socket, serialize_exit(viz.seq[]))
        catch
        end
    end
    if isdefined(viz, :process)
        try; close(viz.process); catch; end          # close stdin -> child EOF-exits
        try
            Base.process_running(viz.process) && wait(viz.process)
        catch
        end
    end

    isdefined(viz, :state_socket) && (try; close(viz.state_socket); catch; end)
    isdefined(viz, :input_socket) && (try; close(viz.input_socket); catch; end)
    isdefined(viz, :ctx) && (try; close(viz.ctx); catch; end)

    isdefined(viz, :mjb_path) && _bg_cleanup_files(viz.mjb_path, isdefined(viz, :log_path) ? viz.log_path : "")
    delete!(_BG_ACTIVE, viz)
    return viz
end

# Minimal, finalizer-safe teardown: signal closed and kill the child via stdin EOF without
# task switches or socket IO (which are unsafe inside finalizers).
function _bg_finalize(viz::BackgroundViz)
    isdefined(viz, :closed) && (viz.closed[] = true)
    if isdefined(viz, :process)
        try; close(viz.process); catch; end
    end
    isdefined(viz, :mjb_path) && _bg_cleanup_files(viz.mjb_path, isdefined(viz, :log_path) ? viz.log_path : "")
    in(viz, _BG_ACTIVE) && delete!(_BG_ACTIVE, viz)
    return viz
end

function _bg_cleanup_files(mjb_path::AbstractString, log_path::AbstractString = "")
    try; !isempty(mjb_path) && isfile(mjb_path) && rm(mjb_path; force = true); catch; end
    try; !isempty(log_path) && isfile(log_path) && rm(log_path; force = true); catch; end
    return nothing
end
