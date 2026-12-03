
"""
    Replicas(backend, T, J, R, B, p; K_cap = 8 * R * B)

Buffers for the NES ansatz in matrix form, with `J` states and `R = J` replicas over
`B` walkers. NN columns are blocked by replica: column `c = (r - 1) * B + b` is
replica `r` of walker `b`.

# Fields
* `J`, `R`, `B`: number of states, replicas (`R == J`) and walkers.
* `Ψn`: (J, R, B) Ψ_b[j, r] = ψ_j(x_{b,r}); scratch, overwritten by the inversion.
* `Ψn_inv`: (R, J, B) Ψ_b^{-1}[r, j]; zero for singular walkers.
* `singular`: (B,) `true` if Ψ_b has no inverse (zero pivot in Gauss–Jordan).
* `ρ_m`: GPUGrowColumnBuffer (cap,) ratios ρ_g = D(X_{r←x'_g}) / D(X_b) of all off-diagonals.
* `grads`: (p, B) per-walker gradients ∂ log|D(X_b)| / ∂θ.
* `logψ_centering`: (J,) per-state centering.
"""
struct Replicas{A1<:AbstractVector, A2<:AbstractMatrix, A3<:AbstractArray,
                AB<:AbstractVector{Bool}}
    J::Int                      # number of states
    R::Int                      # number of replicas (= J)
    B::Int                      # number of walkers

    # walker matrices
    Ψn::A3                      # (J, R, B)  Ψ_b[j, r], scratch
    Ψn_inv::A3                  # (R, J, B)  Ψ_b^{-1}[r, j], 0 if singular
    singular::AB                # (B,)       true = no inverse

    # per-sample gradients - replica reduced
    grads::A2                   # (p, B), filled by reduce_replicas!
    logψ_centering::A1          # (J,) per-state centering, set by set_centering!

    # energy matrix and eigen-vectors transformation
    E_mat::A2                   # (J, J) device   Ē = Σ_b w_b E_L(X_b)  → S⁻¹H
    U::A2                       # (J, J) device   eigenvectors: φ_i = Σ_j U[j, i] ψ_j
end
function Replicas(backend, ::Type{T}, J::Int, R::Int, B::Int, p::Int) where {T}
    J == R || throw(ArgumentError("determinant needs R == J (got J=$J, R=$R)"))
    return Replicas(J, R, B,
            KernelAbstractions.allocate(backend, T, J, R, B),      # Ψn
            KernelAbstractions.allocate(backend, T, R, J, B),      # Ψn_inv  [r, j, b]
            KernelAbstractions.zeros(backend, Bool, B),            # singular
            KernelAbstractions.allocate(backend, T, p, B),         # grads
            KernelAbstractions.zeros(backend, T, J),               # logψ_centering
            KernelAbstractions.zeros(backend, T, J, J),            # E_mat
            KernelAbstractions.zeros(backend, T, J, J))            # U
end

# Ψn :: (J, R, B);  n_logψ, n_sign :: (J, R*B) from log_psi! on vals_n (blocked columns)
function build_Ψ!(Ψn, n_logψ, n_sign, B)
    backend = KernelAbstractions.get_backend(Ψn)
    _kernel_build_Ψ!(backend)(Ψn, n_logψ, n_sign, B; ndrange = B)
    return Ψn
end
    
"""
    build_Ψ_inv!(rep, n_logψ, n_sign) -> Ψn_inv

Build Ψ_b[j, r] = ψ_j(x_{b,r}) for every walker and invert it by Gauss–Jordan
elimination with partial pivoting. A zero pivot marks the walker as singular
(`rep.singular[b] = true`) and its inverse is set to zero.
"""
build_Ψ_inv!(::Nothing, n_logψ, n_sign) = nothing

function build_Ψ_inv!(rep::Replicas, n_logψ, n_sign; rtol = 1f-5)
    build_Ψ!(rep.Ψn, n_logψ, n_sign, rep.B)
    backend = KernelAbstractions.get_backend(rep.Ψn)
    T = eltype(rep.Ψn)
    _kernel_inv_batched!(backend)(rep.Ψn_inv, rep.singular, rep.Ψn, T(log(rtol)); 
                                  ndrange = rep.B)
    return rep.Ψn_inv
end

"""
    apply_replica_seed!(ansatz, seed, n_logψ, n_sign, mask; κ_max = 10) -> seed

Multiply the gradient seed of state j in column c = (r-1)·B + b by
A_b[j, r] = Ψ_b[j, r] · Ψ_b^{-1}[r, j], so that backprop + [`reduce_replicas!`](@ref)
gives ∂ log|det Ψ_b| / ∂θ (Jacobi's formula).

Also checks the conditioning of every walker: if any |A_b[j, r]| exceeds `κ_max`
(1 for a perfectly conditioned Ψ_b), or Ψ_b is singular, the walker is marked in
`mask` (true = removed), on top of the outliers already marked by the local
energy. The mask is applied once afterwards with [`mask_weights!`](@ref).
Must run after [`init_gradient_seed!`](@ref) and before backprop.
"""
apply_replica_seed!(ansatz, seed, n_logψ, n_sign, mask; κ_max = 10f0) =
    apply_replica_seed!(ansatz.replicas, ansatz, seed, n_logψ, n_sign, mask; κ_max)

# ground state: max |seed| per walker = gradient amplification factor (1 if nothing amplifies)
function apply_replica_seed!(::Nothing, ansatz, seed, n_logψ, n_sign, mask; κ_max = 10f0)
    backend = KernelAbstractions.get_backend(seed)
    _kernel_gs_condition!(backend)(mask, seed, eltype(seed)(κ_max); ndrange = length(mask))
    return seed
end

@kernel function _kernel_gs_condition!(mask, @Const(seed), κ_max)
    b = @index(Global, Linear)                    # walker
    κ = zero(eltype(seed))
    for row in axes(seed, 1)
        κ = max(κ, abs(seed[row, b]))
    end
    if !(κ <= κ_max)                              # amplified (or NaN) → remove
        mask[b] = true
    end
end

function apply_replica_seed!(rep::Replicas, ansatz, seed, n_logψ, n_sign, mask; κ_max = 10f0)
    S = ansatz.ansatz_type.num_outputs
    backend = KernelAbstractions.get_backend(seed)
    _kernel_replica_seed!(backend)(seed, mask, n_logψ, n_sign, rep.Ψn_inv, rep.singular,
                                   rep.B, S, eltype(seed)(κ_max); ndrange = rep.R * rep.B)
    return seed
end

@kernel function _kernel_replica_seed!(seed, mask, @Const(n_logψ), n_sign, @Const(Ψn_inv),
                                       @Const(singular), B, S, κ_max)
    c = @index(Global, Linear)                    # one thread per NN column (R·B of them)
    J = size(Ψn_inv, 2)
    T = eltype(seed)
    r = (c - 1) ÷ B + 1                           # which replica this column is
    b = (c - 1) % B + 1                           # which walker it belongs to

    if singular[b]                                # det = 0: no inverse
        for row in 1:(J * S)
            seed[row, c] = zero(T)                # → zero gradient for this walker
        end
        mask[b] = true                            # and removed from all averages
    else
        κ = zero(T)                               # max_j |A_b[j, r]| for this column
        for j in 1:J
            # A_b[j, r] = Ψ_b[j, r] · Ψ_b^{-1}[r, j]; Ψ_b[j, r] recomputed inline
            a = _sign_at(n_sign, j, c) * exp(clamp(n_logψ[j, c], T(-80), T(80))) * Ψn_inv[r, j, b]
            κ = max(κ, abs(a))
            for s in 1:S                          # all rows of state j (1 or 2)
                seed[(j - 1) * S + s, c] *= a     # multiply, keeping orig. seed factor
            end
        end
        if !(κ <= κ_max)                          # ill-conditioned (or NaN) → remove walker
            mask[b] = true
        end
    end
end
# """
#     apply_replica_seed!(ansatz, seed, n_logψ, n_sign) -> seed
#
# Multiply the gradient seed of state j in column c = (r-1)·B + b by
# A_b[j, r] = Ψ_b[j, r] · Ψ_b^{-1}[r, j], so that backprop + [`reduce_replicas!`](@ref)
# gives ∂ log|det Ψ_b| / ∂θ (Jacobi's formula). Walkers with det = 0 get a zero seed.
# Must run after [`init_gradient_seed!`](@ref) and before backprop.
# """
# apply_replica_seed!(ansatz, seed, n_logψ, n_sign) =
#     apply_replica_seed!(ansatz.replicas, ansatz, seed, n_logψ, n_sign)
#
# apply_replica_seed!(::Nothing, ansatz, seed, n_logψ, n_sign) = seed
#
# function apply_replica_seed!(rep::Replicas, ansatz, seed, n_logψ, n_sign)
#     S = ansatz.ansatz_type.num_outputs
#     backend = KernelAbstractions.get_backend(seed)
#     _kernel_replica_seed!(backend)(seed, n_logψ, n_sign, rep.Ψn_inv, rep.singular, rep.B, S;
#                                    ndrange = rep.R * rep.B)
#     return seed
# end
#
# @kernel function _kernel_replica_seed!(seed, @Const(n_logψ), n_sign, @Const(Ψn_inv),
#                                        @Const(singular), B, S)
#     c = @index(Global, Linear)                    # one thread per NN column (R·B of them)
#     J = size(Ψn_inv, 2)
#     T = eltype(seed)
#     r = (c - 1) ÷ B + 1                           # which replica this column is
#     b = (c - 1) % B + 1                           # which walker it belongs to
#
#     if singular[b]                                # det = 0: no inverse, weight is 0 anyway
#         for row in 1:(J * S)
#             seed[row, c] = zero(T)                # → zero gradient for this walker
#         end
#     else
#         for j in 1:J
#             # A_b[j, r] = Ψ_b[j, r] · Ψ_b^{-1}[r, j]; Ψ_b[j, r] recomputed inline
#             a = _sign_at(n_sign, j, c) * exp(clamp(n_logψ[j, c], T(-80), T(80))) * Ψn_inv[r, j, b]
#             for s in 1:S                          # all rows of state j (1 or 2)
#                 seed[(j - 1) * S + s, c] *= a     # multiply, keeping orig. seed factor
#             end
#         end
#     end
# end

"""
    reduce_replicas!(rep, J_all) -> grads

grads[:, b] = Σ_r J_all[:, (r-1)·B + b], i.e. ∂ log|D(X_b)| / ∂θ, shape (p, B).
"""
reduce_replicas!(::Nothing, J_all) = J_all

function reduce_replicas!(rep::Replicas, J_all)
    B = rep.B
    grads = rep.grads
    copyto!(grads, view(J_all, :, 1:B))                       # replica 1
    for r in 2:rep.R
        grads .+= view(J_all, :, ((r - 1) * B + 1):(r * B))   # + replica r
    end
    return grads
end

# replicas: one value per state, from its log row only
function _set_centering!(rep::Replicas, ansatz, out)
    S = ansatz.ansatz_type.num_outputs
    log_rows = view(out, 1:S:(S * rep.J), :)                          # (J, ·) out[2j−1] / out[j]
    backend = KernelAbstractions.get_backend(out)
    _kernel_state_max!(backend)(rep.logψ_centering, log_rows; ndrange = rep.J)
    return rep.logψ_centering
end

