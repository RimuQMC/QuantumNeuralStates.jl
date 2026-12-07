
"""
    Replicas(backend, T, J, R, B, p)

Buffers for the NES ansatz in matrix form, with `J` states and `R = J` replicas over
`B` walkers. NN columns are blocked by replica: column `c = (r - 1) * B + b` is
replica `r` of walker `b`.

◆ CHANGED: each walker matrix is stored fully equilibrated,

    Â_b[j, r] = sign ψ_j(x_c) · exp(log|ψ_j(x_c)| − α_j − β_c − γ_{j,b}),
    β_c     = max_j (log|ψ_j(x_c)| − α_j)              column shift, (R·B,)
    γ_{j,b} = max_r (log|ψ_j(x_c)| − α_j − β_c) ≤ 0    row shift,    (J, B)

so |Â_b| ≤ 1 and (Hadamard) |det Â_b| ≤ J^{J/2}, |adj Â_b| ≤ J^{(J−1)/2}: both are
always representable. β and γ cancel in every ratio within one walker (spawns of
column c use β_c and γ_{·,b}); α_j (`logψ_centering`, already in `n_logψ`) is the
batch-global gauge.

◆ CHANGED: instead of the inverse, adjugate and determinant are stored separately,
Â_b^{-1} = adj Â_b / det Â_b. Division by det happens only where needed (local
energy, gradient seed, energy matrix).

# Fields
* `J`, `R`, `B`: number of states, replicas (`R == J`) and walkers.
* `Ψn`: (J, R, B) scratch: Â_b during the elimination, E_walker in `energy_matrix!`.
* `Ψn_adj`: (R, J, B) adj(Â_b)[r, j]; zero for invalid walkers.          ◆ NEW (was Ψn_inv)
* `logdet`: (B,) log|det Â_b|; 0 for invalid walkers.                    ◆ NEW
* `sgndet`: (B,) sign of det Â_b; 0 = invalid walker.                    ◆ NEW (replaces singular)
* `logβ`: (R·B,) column shifts β_c.                                      ◆ NEW
* `logγ`: (J, B) row shifts γ_{j,b}.                                     ◆ NEW
* `grads`: (p, B) per-walker gradients ∂ log|D(X_b)| / ∂θ.
* `logψ_centering`: (J,) per-state centering α_j.
* `E_mat`: (J, J) weighted energy matrix Ē ≈ S⁻¹H.
* `U`: (J, J) eigenvectors, φ_i = Σ_j U[j, i] ψ_j (α-centered basis).
"""
struct Replicas{A1<:AbstractVector, A2<:AbstractMatrix, A3<:AbstractArray}   # ◆ CHANGED: AB removed
    J::Int                      # number of states
    R::Int                      # number of replicas (= J)
    B::Int                      # number of walkers

    # walker matrices (fully equilibrated): adj + det
    Ψn::A3                      # (J, R, B)  scratch
    Ψn_adj::A3                  # (R, J, B)  adj(Â_b)[r, j]              ◆ NEW (was Ψn_inv)
    logdet::A1                  # (B,)       log|det Â_b|                ◆ NEW
    sgndet::A1                  # (B,)       sign det Â_b, 0 = invalid   ◆ NEW (replaces singular)
    logβ::A1                    # (B·R,)     column shift β_c            ◆ NEW
    logγ::A2                    # (J, B)     row shift γ_{j,b}           ◆ NEW

    # per-sample gradients - replica reduced
    grads::A2                   # (p, B), filled by reduce_replicas!
    logψ_centering::A1          # (J,) per-state centering α_j, set by set_centering!

    # energy matrix and eigen-vectors transformation
    E_mat::A2                   # (J, J) device   Ē = Σ_b w_b E_L(X_b)  → S⁻¹H
    U::A2                       # (J, J) device   eigenvectors: φ_i = Σ_j U[j, i] ψ_j
end
function Replicas(backend, ::Type{T}, J::Int, R::Int, B::Int, p::Int) where {T}
    J == R || throw(ArgumentError("determinant needs R == J (got J=$J, R=$R)"))
    return Replicas(J, R, B,
            KernelAbstractions.allocate(backend, T, J, R, B),      # Ψn
            KernelAbstractions.zeros(backend, T, R, J, B),         # Ψn_adj  [r, j, b]   ◆ NEW
            KernelAbstractions.zeros(backend, T, B),               # logdet              ◆ NEW
            KernelAbstractions.zeros(backend, T, B),               # sgndet              ◆ NEW
            KernelAbstractions.zeros(backend, T, R * B),           # logβ                ◆ NEW
            KernelAbstractions.zeros(backend, T, J, B),            # logγ                ◆ NEW
            KernelAbstractions.allocate(backend, T, p, B),         # grads
            KernelAbstractions.zeros(backend, T, J),               # logψ_centering
            KernelAbstractions.zeros(backend, T, J, J),            # E_mat
            KernelAbstractions.zeros(backend, T, J, J))            # U
end

# ◆ NEW: determinant access, dispatched on replicas / ground state (no det → factor 1)
_det_args(::Nothing) = (nothing, nothing)
_det_args(rep::Replicas) = (rep.logdet, rep.sgndet)

"""
    build_adj!(rep, n_logψ, n_sign, grad_mask) -> Ψn_adj          ◆ NEW (replaces build_Ψ_inv!)

For every walker: compute the shifts β_c (columns) and γ_{j,b} (rows), build the
fully equilibrated Â_b, and run Gauss–Jordan with partial pivoting to get Â_b^{-1}
and det Â_b; store adj Â_b = det Â_b · Â_b^{-1} and (log|det|, sign) separately.

A numerically zero pivot (|piv| < eps; entries of Â are ≤ 1) is replaced by ±eps:
a round-off-level perturbation of Â, so the result is the adjugate of a matrix within
rounding of Â (adj is continuous). There is no singular case: at det → 0 the CTMC
weight → 0 while adj and the proposal stay well defined.

Only non-finite network output (NaN / +Inf) makes a walker invalid: adj = 0,
logdet = 0, sgndet = 0, `grad_mask[b] = true`. All its ratios are then 0, so it is
also dead (Γ = 0) → energy mask + escape move. `grad_mask` is only set to `true` here
and must be reset before (see [`ctmc_sample!`](@ref)).
"""
build_adj!(::Nothing, n_logψ, n_sign, grad_mask) = nothing

function build_adj!(rep::Replicas, n_logψ, n_sign, grad_mask)
    backend = KernelAbstractions.get_backend(rep.Ψn)
    _kernel_adj_batched!(backend)(rep.Ψn_adj, rep.Ψn, rep.logdet, rep.sgndet, rep.logβ,
                                  rep.logγ, grad_mask, n_logψ, n_sign, rep.B; ndrange = rep.B)
    return rep.Ψn_adj
end

"""
    apply_replica_seed!(ansatz, seed, n_logψ, n_sign, grad_mask; κ_max = 100) -> seed

Multiply the gradient seed of state j in column c = (r-1)·B + b by

    A_b[j, r] = Â_b[j, r] · adj(Â_b)[r, j] / det Â_b   (= Ψ_b[j, r] Ψ_b^{-1}[r, j]),   ◆ CHANGED

so that backprop + [`reduce_replicas!`](@ref) gives O_b = ∂ log|det Ψ_b| / ∂θ
(Jacobi's formula). β and γ cancel.

◆ CHANGED, hard gradient mask: if κ_b = max_{j,r} |A_b[j, r]| > κ_max (1 for a
perfectly conditioned Ψ_b), A is non-finite, or the walker is already in `grad_mask`
(invalid), all R seed columns of walker b are zeroed and `grad_mask[b] = true`.
Near a node 1/det makes κ_b large, so those walkers are caught here.
The energy mask `clipped` is NOT touched anymore.

Without replicas only non-finite or amplified (> κ_max) seeds are masked.
Must run after [`init_gradient_seed!`](@ref) and before backprop.
"""
apply_replica_seed!(ansatz, seed, n_logψ, n_sign, grad_mask; κ_max = 100f0) =
    apply_replica_seed!(ansatz.replicas, ansatz, seed, n_logψ, n_sign, grad_mask; κ_max)

# ground state
function apply_replica_seed!(::Nothing, ansatz, seed, n_logψ, n_sign, grad_mask; κ_max = 100f0)
    backend = KernelAbstractions.get_backend(seed)
    _kernel_gs_condition!(backend)(seed, grad_mask, eltype(seed)(κ_max);   # ◆ CHANGED arg order
                                   ndrange = length(grad_mask))
    return seed
end

function apply_replica_seed!(rep::Replicas, ansatz, seed, n_logψ, n_sign, grad_mask; κ_max = 100f0)
    S = ansatz.ansatz_type.num_outputs
    backend = KernelAbstractions.get_backend(seed)
    _kernel_replica_seed!(backend)(seed, grad_mask, n_logψ, n_sign, rep.Ψn_adj, rep.logdet,
                                   rep.sgndet, rep.logβ, rep.logγ, rep.B, S,
                                   eltype(seed)(κ_max); ndrange = rep.B)   # ◆ CHANGED: B threads
    return seed
end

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

