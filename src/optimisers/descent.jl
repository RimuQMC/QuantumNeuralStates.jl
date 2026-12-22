# using LinearAlgebra

"""
    DescentBuffer(N::Int, p::Int, ansatz)

Pre-allocated buffer for basic gradient descent optimisation.

# Arguments
* `N`: batch number.
* `p`: number of parameters inside ansatz model.
* `ansatz`: ansatz for wave-function evaluation. See [`NeuralAnsatz`](@ref).

## Fields
* `Δθ`: parameter gradient vector, shape `(p,)`.
"""
mutable struct DescentBuffer{T, V <: AbstractArray{T}}
    Δθ::V
end
function DescentBuffer(N::Int, p::Int, ansatz)
    T = Float32
    l = last(ansatz.model.layers)
    Δθ = fill!(similar(l.b, p), zero(T))
    V = typeof(Δθ)
    return DescentBuffer{T, V}(Δθ)
end

"""
    descent(jacobian_buf, vmc_buf, descent_buf, H, ansatz, addrs_n; kwargs...)
            -> E_mean, variance, last_addr, acceptance, eta_eff, eig_energies

Apply a basic gradient-descent step for parameter optimisation,

```math
\\theta \\leftarrow \\theta - \\eta\\,\\Delta\\theta, \\qquad \\Delta\\theta = J\\,\\tilde g ,
```

where `J` holds the per-walker gradients `O_b` (`grads_n` from [`vmc_energy`](@ref)) and
`g̃` is the weighted loss vector from [`apply_loss!`](@ref), built with the gradient
weights (gradient mask applied). Since `E_mean` and `variance` come from the energy
weights, `g̃` is centred, ``\\tilde g \\leftarrow \\tilde g - w^G \\sum_b \\tilde g_b``, so that
``J\\tilde g`` is the covariance gradient over the gradient sample set.

# Arguments
* `jacobian_buf`: holds all necessary variables about Jacobians and parameters.
  See [`JacobianBuffer`](@ref).
* `vmc_buf`: holds results from VMC, especially local energies. See [`VMCBuffer`](@ref).
* `descent_buf`: holds all necessary variables for the `descent` optimisation step.
  See [`DescentBuffer`](@ref).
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
function descent(jacobian_buf, vmc_buf, descent_buf, H, ansatz, addrs_n;
                 vmc=:metropolis, burnin=100, mode=:energy, λ=0.001f0, η = 0.001f0)

    E_mean, variance, last_addr, acceptance, weights, weights_grad, J, eig_energies =
        vmc_energy(H, ansatz, addrs_n, vmc_buf, jacobian_buf;
                   vmc_sampler=vmc, burnin=burnin, mode=mode)

    B = ansatz.B                                                       
    E_locs = vmc_buf.E_locs
    g = view(vmc_buf.ham_diag, 1:B)     # (B,) loss vector             

    apply_loss!(g, E_locs, weights_grad, E_mean, variance, mode)        
    g .-= weights_grad .* sum(g)        # centring: Σ_b g_b = 0 over the gradient sample set

    θ = jacobian_buf.θ
    Δθ = descent_buf.Δθ

    mul!(Δθ, J, g, 1f0, 0f0)    # (p,) = (p,B) × (B,)

    @. θ = θ - η*Δθ
    update!(ansatz, jacobian_buf, θ)

    return E_mean, variance, last_addr, acceptance, η, eig_energies
end
