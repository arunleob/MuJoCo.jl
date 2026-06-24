using TestItemRunner

# Loads the visualiser extension (all weakdeps) and exposes the extension module. Shared by
# the background-visualiser test items via `setup=[BgVizSetup]`.
@testmodule BgVizSetup begin
    using MuJoCo
    using BangBang, FFMPEG, GLFW, Observables, PrettyTables, Printf, StaticArrays, ZMQ
    export ext, small_model
    const ext = Base.get_extension(MuJoCo, :VisualiserExt)
    @assert ext !== nothing "VisualiserExt failed to load — are all weakdeps installed?"
    small_model() = MuJoCo.humanoid_model_file()
end


@testitem "Background visualiser: state get/set + serialization round-trip" setup=[BgVizSetup] begin
    using MuJoCo

    model = load_model(BgVizSetup.small_model())
    data = init_data(model)
    for _ in 1:10
        step!(model, data)
    end

    spec = ext.BG_STATE_SPEC
    n = ext.bg_state_size(model, spec)
    @test n > 0

    s = Vector{Float64}(undef, n)
    ext.bg_get_state!(s, model, data, spec)

    # Reading the state must not mutate the live data.
    before = copy(get_physics_state(model, data))
    ext.bg_get_state!(s, model, data, spec)
    @test get_physics_state(model, data) == before

    # Wire serialization round-trip.
    buf = ext.serialize_state(UInt64(7), s)
    seq, nn, s2 = ext.deserialize_state(buf)
    @test seq == UInt64(7)
    @test nn == n
    @test s2 == s

    # Mirror into a fresh model/data and confirm equality after mj_setState + mj_forward.
    model2 = load_model(BgVizSetup.small_model())
    data2 = init_data(model2)
    ext.bg_set_state!(model2, data2, s2, spec)
    forward!(model2, data2)
    @test get_physics_state(model, data) ≈ get_physics_state(model2, data2)

    # Exit sentinel decodes as nstate < 0.
    eseq, en, _ = ext.deserialize_state(ext.serialize_exit(UInt64(3)))
    @test eseq == UInt64(3)
    @test en < 0
end


@testitem "Background visualiser: model .mjb round-trip + hash" setup=[BgVizSetup] begin
    using MuJoCo

    model = load_model(BgVizSetup.small_model())
    path = ext.bg_mjb_path()
    try
        ext.bg_save_model(model, path)
        @test isfile(path)

        loaded = ext.bg_load_model(path)
        @test loaded.nq == model.nq
        @test loaded.nv == model.nv
        @test loaded.nbody == model.nbody

        h1 = ext.bg_model_hash(path)
        h2 = ext.bg_model_hash(path)
        @test h1 == h2
        @test !isempty(h1)
    finally
        rm(path; force=true)
    end
end


@testitem "Background visualiser: ZMQ PUB/SUB CONFLATE keeps only newest" setup=[BgVizSetup] begin
    using ZMQ

    ctx = ZMQ.Context()
    pub, ep = ext.bg_bind_pub(ctx)
    sub = ext.bg_connect_sub(ctx, ep)
    try
        sleep(0.3)  # allow the subscription to propagate
        for i in 1:50
            ext.bg_send(pub, ext.serialize_state(UInt64(i), Float64[i, 2i]))
        end
        sleep(0.3)

        msg = ext.bg_recv_latest(sub)
        @test msg !== nothing
        seq, n, st = ext.deserialize_state(msg)
        @test seq == UInt64(50)   # CONFLATE: only the latest survives
        @test st == Float64[50, 100]

        # Nothing else queued after draining.
        @test ext.bg_recv_latest(sub) === nothing
    finally
        close(pub); close(sub); close(ctx)
    end
end


@testitem "Background visualiser: headless lifecycle (handshake, sync!, close)" setup=[BgVizSetup] begin
    using MuJoCo

    withenv("MUJOCO_VIZ_HEADLESS" => "1") do
        model = load_model(BgVizSetup.small_model())
        data = init_data(model)

        viz = visualise!(model, data; background=true)
        try
            @test isopen(viz)
            @test viz isa BackgroundViz

            for _ in 1:20
                step!(model, data)
                sync!(viz, model, data)
                sleep(0.01)
            end
            @test isopen(viz)
        finally
            close(viz)
        end

        @test !isopen(viz)
        # Temp files cleaned up.
        @test !isfile(viz.mjb_path)
    end
end


@testitem "Background visualiser: orphan child self-exits on parent SIGKILL" setup=[BgVizSetup] begin
    using MuJoCo

    # Read the child PID line the launcher prints, or `nothing` on timeout/EOF. Wrapped in a
    # function so loop-body assignments use proper local scope (avoids the soft-scope trap
    # of assigning module globals inside a `while`).
    read_child_pid(io, timeout) = begin
        t0 = time()
        pid = nothing
        while (time() - t0) < timeout
            eof(io) && break
            line = readline(io)
            if startswith(line, "CHILD_PID=")
                pid = parse(Int, split(line, "=")[2])
                break
            end
        end
        pid
    end

    wait_until_gone(pid, timeout) = begin
        t0 = time()
        while (time() - t0) < timeout
            ispath("/proc/$pid") || return true
            sleep(0.2)
        end
        return false
    end

    if !Sys.islinux()
        @test_skip "orphan-on-SIGKILL test is Linux-only"
    else
        modelpath = BgVizSetup.small_model()
        proj = Base.active_project()
        script = """
        using MuJoCo
        init_visualiser()
        ENV["MUJOCO_VIZ_HEADLESS"] = "1"
        model = load_model(raw\"\"\"$(modelpath)\"\"\")
        data = init_data(model)
        viz = visualise!(model, data; background=true)
        println("CHILD_PID=", getpid(viz.process))
        flush(stdout)
        while true; sleep(0.5); end
        """
        cmd = `$(Base.julia_cmd()) --project=$(proj) --startup-file=no -e $script`
        launcher = open(cmd, "r")  # readable stdout

        child_pid = read_child_pid(launcher, 120)
        @test child_pid !== nothing

        if child_pid !== nothing
            @test ispath("/proc/$child_pid")           # child alive while parent lives
            kill(launcher, Base.SIGKILL)               # hard-kill the parent (no atexit)
            # Child must self-exit via the stdin-EOF watchdog within a bounded time.
            @test wait_until_gone(child_pid, 30)
        end
        try; kill(launcher, Base.SIGKILL); catch; end
    end
end
