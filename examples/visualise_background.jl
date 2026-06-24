# Background visualiser demo.
#
# Run with at least two threads so the parent writer task can keep the window live during
# tight loops:
#
#   JULIA_NUM_THREADS=2 julia --project examples/visualise_background.jl
#
# The window opens in a *separate process*, so your REPL (or this script) stays free to run
# its own control loop while the window renders the live state and stays interactive
# (orbit/zoom/pan with the mouse).

using Pkg; Pkg.activate(@__DIR__)
using MuJoCo
init_visualiser()

model = load_model(joinpath(@__DIR__, "cartpole.xml"))
data = init_data(model)
data.qpos[2] = 0.01

# Open the background window; returns immediately with a handle.
viz = visualise!(model, data; background=true);

# The REPL is now free. Drive the simulation however you like — the window mirrors `data`.
for t in 1:5000
    # Example "controller": gently excite the cart.
    data.ctrl .= 0.5 .* sin(2π * t / 200)
    step!(model, data)
    sleep(0.002)  # keep roughly real-time for the demo

    isopen(viz) || break  # stop if the user closed the window

    # If running single-threaded, uncomment to push frames manually:
    # sync!(viz, model, data)
end
# try
    
# finally
#     close(viz)  # tear down the child process + temp files
# end
