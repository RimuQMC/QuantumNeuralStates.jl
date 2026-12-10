# using LinearAlgebra
# using Statistics

"""
    AdamBuffer(N::Int, p::Int, ansatz; β1=0.9f0, β2=0.999f0, ε=1f-5)

Pre-allocated buffer for the Adam optimiser.

# Arguments
* `N`: batch number.
* `p`: number of parameters inside ansatz model.
* `ansatz`: ansatz for wave-function evaluation. See [`NeuralAnsatz`](@ref).

## Fields
* `m`: 1st moment estimate (exponential moving average of gradients).
* `v`: 2nd moment estimate (exponential moving average of squared gradients).
* `Δθ`: reusable buffer for the parameter update vector.
* `t`: step counter (used for bias correction).
* `β1`: decay rate for 1st moment (default: `0.9`).
* `β2`: decay rate for 2nd moment (default: `0.999`).
* `ε`: numerical stability term (default: `1e-5`).

## Notes
Adam: A Method for Stochastic Optimization: https://arxiv.org/pdf/1412.6980.
"""
mutable struct AdamBuffer{T, V <: AbstractArray{T}}
    m::V        # 1st moment (mean of gradients)
    v::V        # 2nd moment (mean of squared gradients)
    Δθ::V       # update vector (reusable buffer)
    t::Int      # step counter
    β1::T
    β2::T
    ε::T
end
function AdamBuffer(N::Int, p::Int, ansatz; β1=0.9f0, β2=0.999f0, ε=1f-5)
    T = Float32
    l = last(ansatz.model.layers)
    m = fill!(similar(l.b, p), zero(T))
    v = fill!(similar(l.b, p), zero(T))
    Δθ = fill!(similar(l.b, p), zero(T))
    return AdamBuffer{T, typeof(m)}(m, v, Δθ, 0, β1, β2, ε)
end

# Single Adam step — all in-place, zero allocations
function adam_step!(buf::AdamBuffer, g)
    buf.t += 1
    β1, β2, ε, t = buf.β1, buf.β2, buf.ε, buf.t

    # bias correction scalars (CPU scalars, no GPU transfer needed)
    bc1 = one(β1) - β1^t
    bc2 = one(β2) - β2^t

    # 1st moment:  m = β1·m + (1-β1)·g
    @. buf.m = β1 * buf.m + (one(β1) - β1) * g

    # 2nd moment:  v = β2·v + (1-β2)·g^2
    @. buf.v = β2 * buf.v + (one(β2) - β2) * g * g

    # bias-corrected update:  Δθ = η · (m/bc1) / (√(v/bc2) + ε)
    @. buf.Δθ = (buf.m / bc1) / (sqrt(buf.v / bc2) + ε)
end

"""
    adam(jacobian_buf, vmc_buf, adam_buf, H, ansatz, addrs_n; kwargs...)
            -> E_mean, variance, last_addr, acceptance, eta_eff, eig_energies

Apply Adam moment updates and perform a gradient-descent step for parameter optimisation.

The parameter gradient is ``J g = \\sum_b g_b O_b`` with the per-walker gradients `O_b`
and the loss vector `g` from [`apply_loss!`](@ref), built with the gradient weights
(gradient mask applied). Since `E_mean` and `variance` come from the energy weights, `g`
is centred, ``g \\leftarrow g - w^G \\sum_b g_b``, so that it is the covariance gradient
over the gradient sample set (equivalent to centring `O_b`).

# Arguments
* `jacobian_buf`: holds all necessary variables about Jacobians and parameters.
  See [`JacobianBuffer`](@ref).
* `vmc_buf`: holds results from VMC, especially local energies. See [`VMCBuffer`](@ref).
* `adam_buf`: holds all necessary variables for the `adam` optimisation step.
  See [`AdamBuffer`](@ref).
* `H`: Hamiltonian defined in Rimu.
* `ansatz`: ansatz for evaluation of the wave function. See [`NeuralAnsatz`](@ref).
* `addrs_n`: current walker addresses; the updated ones are returned for the next
  iteration.

# Keyword Arguments
* `vmc`: VMC sampler (default `:metropolis`). See [`vmc_sample!`](@ref).
* `burnin`: number of thermalisation steps in VMC before the update (default `100`).
  See [`vmc_energy`](@ref).
* `mode`: loss function (default `:energy`). See [`apply_loss!`](@ref).
* `λ`: not used here (default `0.001f0`).
* `η`: learning rate for the parameter update (default `0.001f0`).
"""
function adam(jacobian_buf, vmc_buf, adam_buf, H, ansatz, addrs_n;
              vmc=:metropolis, burnin=100, mode=:energy, λ=0.001f0, η=0.001f0)

    E_mean, variance, last_addr, acceptance, weights, weights_grad, J, eig_energies =
        vmc_energy(H, ansatz, addrs_n, vmc_buf, jacobian_buf;
                   vmc_sampler=vmc, burnin=burnin, mode=mode)

    B = ansatz.B
    E_locs = vmc_buf.E_locs
    g = view(vmc_buf.ham_diag, 1:B)     # (B,) loss vector

    apply_loss!(g, E_locs, weights_grad, E_mean, variance, mode)
    g .-= weights_grad .* sum(g)        # centring: Σ_b g_b = 0 over the gradient sample set

    θ = jacobian_buf.θ
    Δθ = adam_buf.Δθ

    mul!(Δθ, J, g, 1f0, 0f0)            # Σ_b g_b O_b
    adam_step!(adam_buf, Δθ)

    @. θ = θ - η * Δθ
    update!(ansatz, jacobian_buf, θ)

    return E_mean, variance, last_addr, acceptance, η, eig_energies
end
