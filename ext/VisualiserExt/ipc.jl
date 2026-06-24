# IPC helpers for the background visualiser.
#
# Implements design B from docs/background_visualiser_plan.md: the parent (REPL) is the
# source of truth and ships a flat Float64 state vector to a child renderer process over
# ZMQ; the child mirrors via mj_setState + mj_forward and renders. This file contains the
# transport-agnostic pieces (state/model (de)serialisation, hashing, the mjtState spec)
# plus thin ZMQ socket helpers. The orchestration lives in visualiser.jl (parent) and
# renderer_main.jl (child).

############ State spec ############

# mjtState bitmask streamed every frame. Covers geometry (PHYSICS = TIME|QPOS|QVEL|ACT|
# WARMSTART), controls, mocap and applied perturbation forces. Easy to widen later — it is
# just a longer vector.
const BG_STATE_SPEC = Int(LibMuJoCo.mjSTATE_PHYSICS) |
                      Int(LibMuJoCo.mjSTATE_CTRL) |
                      Int(LibMuJoCo.mjSTATE_MOCAP_POS) |
                      Int(LibMuJoCo.mjSTATE_MOCAP_QUAT) |
                      Int(LibMuJoCo.mjSTATE_XFRC_APPLIED)

############ Control message tags (child -> parent input socket) ############

const MSG_READY = UInt8(0x01)  # child is connected, GL context up, rendering
const MSG_CLOSE = UInt8(0x02)  # user closed the window / child is exiting

# Sentinel `nstate` value on the state socket meaning "parent asked you to exit cleanly".
const NSTATE_EXIT = Int64(-1)

############ State size / get / set ############

bg_state_size(m::Model, spec::Integer = BG_STATE_SPEC) = Int(LibMuJoCo.mj_stateSize(m, UInt32(spec)))

function bg_get_state!(state::Vector{Float64}, m::Model, d::Data, spec::Integer = BG_STATE_SPEC)
    LibMuJoCo.mj_getState(m, d, state, UInt32(spec))
    return state
end

function bg_set_state!(m::Model, d::Data, state::Vector{Float64}, spec::Integer = BG_STATE_SPEC)
    LibMuJoCo.mj_setState(m, d, state, UInt32(spec))
    return nothing
end

############ State frame (de)serialisation ############
# Wire format (single ZMQ message, never multipart so CONFLATE works):
#   [ seq::UInt64 | nstate::Int64 | state::Float64[nstate] ]

function serialize_state(seq::UInt64, state::AbstractVector{Float64})
    nstate = length(state)
    io = IOBuffer(; sizehint = 16 + 8 * nstate)
    write(io, seq)
    write(io, Int64(nstate))
    write(io, Vector{Float64}(state))
    return take!(io)
end

# An "exit" frame the parent sends to ask the child to shut down cleanly.
function serialize_exit(seq::UInt64)
    io = IOBuffer(; sizehint = 16)
    write(io, seq)
    write(io, NSTATE_EXIT)
    return take!(io)
end

"""
    deserialize_state(buf) -> (seq::UInt64, nstate::Int64, state::Vector{Float64})

Decode a state frame. If `nstate < 0` the frame is a control sentinel (e.g. exit) and the
returned `state` is empty.
"""
function deserialize_state(buf::AbstractVector{UInt8})
    io = IOBuffer(buf)
    seq = read(io, UInt64)
    nstate = read(io, Int64)
    if nstate < 0
        return seq, nstate, Float64[]
    end
    state = Vector{Float64}(undef, nstate)
    read!(io, state)
    return seq, nstate, state
end

############ Model handshake via temp .mjb ############

function bg_mjb_path(pid::Integer = getpid())
    return joinpath(tempdir(), "mujoco_bgviz_$(pid)_$(rand(UInt32)).mjb")
end

function bg_save_model(m::Model, path::AbstractString)
    LibMuJoCo.mj_saveModel(m, path, C_NULL, 0)
    return path
end

function bg_load_model(path::AbstractString)
    return MuJoCo.load_model(String(path), :MJB)
end

# Non-cryptographic content hash of the .mjb file, used purely to detect parent/child model
# drift in the handshake. Avoids pulling in the SHA stdlib as an extension dependency.
function bg_model_hash(path::AbstractString)
    return string(hash(read(path)); base = 16)
end

############ ZMQ socket helpers ############

# Bind a PUB socket on an ephemeral loopback port; returns (socket, endpoint). CONFLATE is
# set before bind so only the newest queued message is ever delivered.
function bg_bind_pub(ctx::ZMQ.Context; conflate::Bool = true)
    s = ZMQ.Socket(ctx, ZMQ.PUB)
    conflate && (s.conflate = 1)
    s.linger = 0
    ZMQ.bind(s, "tcp://127.0.0.1:*")
    return s, bg_last_endpoint(s)
end

function bg_bind_sub(ctx::ZMQ.Context; conflate::Bool = true)
    s = ZMQ.Socket(ctx, ZMQ.SUB)
    conflate && (s.conflate = 1)
    s.linger = 0
    ZMQ.bind(s, "tcp://127.0.0.1:*")
    ZMQ.subscribe(s)  # subscribe to everything
    return s, bg_last_endpoint(s)
end

function bg_connect_pub(ctx::ZMQ.Context, endpoint::AbstractString; conflate::Bool = true)
    s = ZMQ.Socket(ctx, ZMQ.PUB)
    conflate && (s.conflate = 1)
    s.linger = 0
    ZMQ.connect(s, String(endpoint))
    return s
end

function bg_connect_sub(ctx::ZMQ.Context, endpoint::AbstractString; conflate::Bool = true)
    s = ZMQ.Socket(ctx, ZMQ.SUB)
    conflate && (s.conflate = 1)
    s.linger = 0
    ZMQ.connect(s, String(endpoint))
    ZMQ.subscribe(s)
    return s
end

# Strip the trailing NUL that libzmq appends to ZMQ_LAST_ENDPOINT.
function bg_last_endpoint(s::ZMQ.Socket)
    ep = s.last_endpoint
    return endswith(ep, '\0') ? ep[1:end-1] : ep
end

# Non-blocking receive: returns a Vector{UInt8} if a message is queued, else `nothing`.
# Relies on the ZMQ_EVENTS POLLIN flag so it never blocks the caller (important for the
# child's GLFW render loop, which must keep pumping).
function bg_try_recv(s::ZMQ.Socket)
    if (s.events & ZMQ.POLLIN) != 0
        return ZMQ.recv(s, Vector{UInt8})
    end
    return nothing
end

# Drain the socket and return only the most recent message (belt-and-suspenders alongside
# CONFLATE), or `nothing` if nothing is queued.
function bg_recv_latest(s::ZMQ.Socket)
    latest = nothing
    while (msg = bg_try_recv(s)) !== nothing
        latest = msg
    end
    return latest
end

bg_send(s::ZMQ.Socket, data) = ZMQ.send(s, data)
