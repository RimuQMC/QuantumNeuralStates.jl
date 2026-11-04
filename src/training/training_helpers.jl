
"""
    BlockStats(J = 1)

This structure accumulates each iteration's mean energy and variance, and for
`J > 1` replicas also the individual energies from the diagonalized energy matrix
(`eig[j]` holds the per-epoch values of state `j`, `j = 1` is the ground state).
It is used in [`block_summary`](@ref) for statistics over block.
"""
mutable struct BlockStats
    energies::Vector{Float32}             # total energy (E_mean) per epoch
    variances::Vector{Float32}            # variance per epoch
    eig::Vector{Vector{Float32}}          # eig[j][epoch]; empty for J = 1
end
BlockStats(J::Int = 1) = BlockStats(Float32[], Float32[],
                                    J > 1 ? [Float32[] for _ in 1:J] : Vector{Float32}[])

"""
    push_epoch!(bs::BlockStats, E, var, eig = nothing)

Record one epoch's energy and variance into `bs` [`BlockStats`](@ref), and with
replicas also the individual energies `eig` (one per state).
"""
function push_epoch!(bs::BlockStats, E, var, eig = nothing)
    push!(bs.energies, Float32(E))
    push!(bs.variances, Float32(var))
    if eig !== nothing
        for j in eachindex(bs.eig)
            push!(bs.eig[j], Float32(eig[j]))
        end
    end
end

"""
    block_summary(bs::BlockStats)
            -> E_mean, E_err, var_mean, eig_mean, eig_err

This function calculates statistics of training data over blocks. `eig_mean` and
`eig_err` are vectors with one entry per state (empty without replicas).
"""
function block_summary(bs::BlockStats)
    E_mean = mean(bs.energies)
    E_err = std(bs.energies) / sqrt(length(bs.energies))
    var_mean = mean(bs.variances)
    eig_mean = mean.(bs.eig)
    eig_err  = std.(bs.eig) ./ sqrt.(length.(bs.eig))
    return E_mean, E_err, var_mean, eig_mean, eig_err
end

"""
    StopBuffer

This structure holds all possible options for early stopping in neural 
network training loop. 

It is define either as `Float64`, value for chosen condition, or as 
`Nothing`, which means it is not used. By default all options are
set to `nothing`.

# Note

Special field is `require_all`, boolean. If `true` then all chosen 
conditions needs to be fulfilled before stop condition is triggered.
If `false` than stop condition is triggered when any condition is 
fulfilled.

# Example
```julia
stop = StopBuffer(var_thr=0.01)
stop = StopBuffer(var_thr=0.01, E_thr=0, require_all=true)
```
"""
Base.@kwdef struct StopBuffer
    ΔE_thr::Union{Float32, Nothing} = nothing       # difference of Energy over blocks
    Δvar_thr::Union{Float32, Nothing} = nothing     # difference of variance over blocks
    E_thr::Union{Float32, Nothing} = nothing        # energy of 1 block
    var_thr::Union{Float32, Nothing} = nothing      # variance of 1 block
    accept_thr::Union{Float32, Nothing} = nothing   # acceptence of Markov Chain threshold
    require_all::Bool = false      # if ALL or ANY conditions needs to meet
end

function Base.show(io::IO, s::StopBuffer)
    parts = String[]
    for name in fieldnames(StopBuffer)
        v = getfield(s, name)
        if name === :require_all
            v && push!(parts, "require_all=true")      # only if non-default
        elseif v !== nothing
            push!(parts, string(name, "=", v))
        end
    end
    print(io, "StopBuffer(", join(parts, ", "), ")")
end

"""
    check_stop(sb::StopBuffer, E_hist, var_hist, accept, patience)

This function is cheching if stop conditions chosen in [`StopBuffer`](@ref) have
been fulfilled or not. If stop condition is defined over blocks, then it will
look only in `patience` number of blocks for this condition.
"""
function check_stop(sb::StopBuffer, E_hist, var_hist, accept, patience)
    results = Bool[]
    n = length(E_hist)
    # chech conditions in last number of "patience" blocks 
    if !isnothing(sb.ΔE_thr) && n >= patience + 1
        push!(results, all(abs(E_hist[i] - E_hist[i-1]) < sb.ΔE_thr
                           for i in (n - patience + 1):n))
    end
    if !isnothing(sb.Δvar_thr) && n >= patience + 1
        push!(results, all(abs(var_hist[i] - var_hist[i-1]) < sb.Δvar_thr
                           for i in (n - patience + 1):n))
    end
    if !isnothing(sb.E_thr) && n >= 1
        push!(results, last(E_hist) < sb.E_thr)
    end
    if !isnothing(sb.var_thr) && n >= 1
        push!(results, last(var_hist) < sb.var_thr)
    end
    if !isnothing(sb.accept_thr) && !isnan(accept)
        push!(results, accept < sb.accept_thr)
    end
    isempty(results) && return false

    return sb.require_all ? Base.all(results) : Base.any(results)
end

"""
    TrainingPhase

One stage of training. This structure allows to define more training phases
with different parameters.

# Variables

* `mode`: define used loss function (and its gradients), see [`apply_loss!`](@ref) 
        (default `:energy`).
* `optimiser`: define what optimiser is used for parameters update 
        (default `:adam`, others `:minSR`, `:minSR_momentum`, `:descent`). See also
        [`adam`](@ref), [`descent`](@ref), [`minSR`](@ref).
* `vmc_sampler`: define type of VMC sampler (default `:metropolis`). See also
        [`vmc_sample!`](@ref).
* `stop`: define a early-stop conditions, see [`StopBuffer`](@ref).
* `η`: learning rate used with parameters update (default `0.001f0`).
* `λ`: Tikhonov regularisation used in [`minSR`](@ref) optimiser (default `0.001f0`).
* `d_loose`: maximal Fubini–Study distance per step of [`minSR`](@ref) in normal
        operation (default `0.1f0`, ≈ 5.7°). Typical values lie in `[0.01, 0.1]`, 
        see [`minSRBuffer`](@ref).
* `d_tight`: maximal Fubini–Study distance per step of [`minSR`](@ref) after a variance
        spike (default `0.01f0`, ≈ 0.57°). Must not exceed `d_loose`; otherwise
        `d_loose` is set to `d_tight`, see [`minSRBuffer`](@ref).
* `ρ`: maximal relative weight change `η‖Δθ‖/‖θ‖` per step of [`minSR`](@ref)
        (default `0.05f0`). During a drop of the Jacobian scale `s` it is tightened to
        `0.1 ρ`, see [`minSRBuffer`](@ref).
* `skip`: define how many VMC steps should be skip/burned before parameters update is made.
        Thermalisation of VMC sampler (default `(1, 100)`). Multiple options can be 
        stuck in Tuple of form `(epoch, burnin)` - which means from epoch number 
        `epoch` apply skip value `burnin`. Example: `[(1, 1000), (100, 500), 
        (1000, 100)]`. `skip` must be sorted by `epoch` value.
* `η_decrease`: allows to decrease `η` learning rate and can be stuck in similar
        way as `skip` variable. `(var_thr, factor)` when variance threashold is 
        reached than `factor` is applied to `η` as `η_new = η*factor`. Example:
        `[(1, 0.1), (0.1, 0.1)]` (defaultly not use).
* `truncation`: if in [`NeuralAnsatz`](@ref) truncation is defined, this value 
        allows to increase truncation with each phase. Allowing smoother 
        increase in input truncation space. It is recommended to ONLY increase
        truncation value! (defaultly nothing).
* `output_scale`: allows to rescale the weights in output layer of Neural Network. It has
        similar goal as `init_scale` in [`Dense`](@ref) or [`Conv`](@ref) to supress 
        wave-function ratios over unstable sectors (eg. `truncation` increase).
* `block_size`: define how many iterations should be stuck to `block` for 
        printout (happens in blocks) and block statistics [`BlockStats`](@ref),
        [`block_summary`](@ref) (default `10`).
* `block_min`: define how many blocks needs to be iterated before early 
        stop-conditions can be applied (default `3`).
* `patience`: used in [`check_stop`](@ref), if block-based stop condition is 
        chosen, the condition is checked in last `patience` number of blocks
        (default `3`).
* `max_epochs`: maximum epochs in learning loop (default `1000`). If none of
        early-stopping conditions are met this is safe-check stop condition. 

# Notes
* `λ`, `d_loose`, `d_tight`, and `ρ` are only used by the [`minSR`](@ref) optimisers.
* Usually there is no need to manually setup: `λ`, `d_loose`, `d_tight`, `ρ`, as the 
    default values works quite well. Only the `d_loose` can be tighten at the last stage 
    of training for very carfull optimization (`d_loose = 1f-2 = d_tight`).
"""
Base.@kwdef struct TrainingPhase
    mode::Union{Symbol, Tuple} = :energy
    optimiser::Symbol = :adam
    vmc_sampler::Symbol = :metropolis
    stop::StopBuffer = StopBuffer()
    η::Float32 = 0.001f0
    λ::Float32 = 0.001f0
    d_loose::Float32 = 1f-1
    d_tight::Float32 = 1f-2
    ρ::Float32 = 5f-2
    skip::Vector{Tuple{Int,   Int}} = [(1, 100)]
    η_decrease::Vector{Tuple{Float32,Float32}} = []
    truncation::Union{Nothing, Int} = nothing
    output_scale::Float32 = 1f0
    block_size::Int = 10
    block_min::Int = 5
    patience::Int = 3
    max_epochs::Int = 1_000
end
Base.show(io::IO, ::MIME"text/plain", ::TrainingPhase) = print(io, "TrainingPhase")

"""
    _get_burnin(skip, epoch) -> Int

Return the burn-in length for `epoch` from the `skip` schedule of a
[`TrainingPhase`](@ref).

Each `(start_epoch, burnin)` entry applies from `start_epoch` onward, until a
later entry takes over. Before the first `start_epoch`, the first entry's
burn-in is used. `skip` must be sorted by `start_epoch`; otherwise a wrong
burn-in may be returned.
"""
function _get_burnin(skip::Vector{Tuple{Int,Int}}, epoch::Int)
    burnin = skip[1][2]            
    for (ep, b) in skip
        if epoch >= ep 
            burnin = b  # last matching burnin stays 
        end
    end
    return burnin
end

"""
    _build_opt_buffer(phase, n_params, ansatz, var_track, s_track) -> (opt, buffer, vmc)

Create the optimiser buffer for a training `phase` (using `optimiser` field in `phase`).

Supported optimisers:

* `:minSR`: minimum step Stochastic Reconfiguration
* `:minSR_momentum`: minSR with momentum (`β = 0.9`)
* `:descent`: plain gradient descent
* `:adam`: Adam (`β1 = 0.9`, `β2 = 0.999`, `ε = 1e-3`)

Returns the optimiser symbol to dispatch on, the buffer, and the phase's VMC sampler symbol. 
"""
function _build_opt_buffer(phase, n_params, ansatz, var_track, s_track)
    opt = phase.optimiser
    vmc = phase.vmc_sampler
    d_loose = phase.d_loose
    d_tight = phase.d_tight
    ρ = phase.ρ
    B = ansatz.B

    if opt === :minSR return :minSR, minSRBuffer(B, n_params, ansatz; 
                                                 velocity=false, β=0.9f0,  
                                                 d_loose=d_loose, d_tight=d_tight, ρ=ρ,
                                                 var_track=var_track, s_track=s_track), vmc
    elseif opt === :minSR_momentum return :minSR, minSRBuffer(B, n_params, ansatz; 
                                                              velocity=true,  β=0.9f0,
                                                              d_loose=d_loose, d_tight=d_tight, ρ=ρ,
                                                              var_track=var_track, s_track=s_track), vmc
    elseif opt === :descent return :descent, DescentBuffer(B, n_params, ansatz), vmc
    elseif opt === :adam return :adam, AdamBuffer(B, n_params, ansatz; 
                                                  β1=0.9f0, β2=0.999f0, ε=1f-3), vmc
    else error("Unknown optimiser: $opt")
    end
end

"""
    _run_epoch(opt, vmc, opt_buf, jac_buf, vmc_buf, H, ansatz, addrs_n;
               burnin, mode, λ, η)

Run one training epoch with the update rule `opt` (`:minSR`, `:descent` or
`:adam`), as returned by [`_build_opt_buffer`](@ref).

`opt_buf` must be the buffer built for `opt`. `vmc`, `mode`, `λ` and `η` come
from the current [`TrainingPhase`](@ref), and `burnin` from
[`_get_burnin`](@ref).
"""
function _run_epoch(opt::Symbol, vmc::Symbol, opt_buf, jac_buf, vmc_buf, H, ansatz, addrs_n;
                    burnin, mode, λ, η)
    kw = (; vmc, burnin, mode, λ, η)

    if opt === :minSR return minSR(jac_buf, vmc_buf, opt_buf, H, ansatz, addrs_n; kw...)
    elseif opt === :descent return descent(jac_buf, vmc_buf, opt_buf, H, ansatz, addrs_n; kw...)
    elseif opt === :adam return adam(jac_buf, vmc_buf, opt_buf, H, ansatz, addrs_n; kw...)
    else error("Unknown optimiser: $opt")
    end
end
