
"""
    Replicas(backend, T, J, R, B, p)

Buffers for the NES ansatz in matrix form, with `J` states and `R = J` replicas over
`B` walkers. NN columns are blocked by replica: column `c = (r - 1) * B + b` is
replica `r` of walker `b`.

Each walker matrix is stored fully equilibrated,

    `Â_b[j, r] = sign ψ_j(x_c) · exp(log|ψ_j(x_c)| − α_j − β_c − γ_{j,b})`,
    `β_c     = max_j (log|ψ_j(x_c)| − α_j)`              column shift, (R·B,)
    `γ_{j,b} = max_r (log|ψ_j(x_c)| − α_j − β_c) ≤ 0`    row shift,    (J, B)

so |Â_b| ≤ 1 and (Hadamard) |det Â_b| ≤ J^{J/2}, |adj Â_b| ≤ J^{(J−1)/2}: both are
always representable. β and γ cancel in every ratio within one walker (spawns of
column c use β_c and γ_{·,b}); α_j (`logψ_centering`, already in `n_logψ`) is the
batch-global gauge.

Instead of the inverse, adjugate and determinant are stored separately,
Â_b^{-1} = adj Â_b / det Â_b. Division by det happens only where needed (local
energy, gradient seed, energy matrix).

# Fields
* `J`, `R`, `B`: number of states, replicas (`R == J`) and walkers.
* `Ψn`: (J, R, B) scratch: Â_b during the elimination, E_walker in `energy_matrix!`.
* `Ψn_adj`: (R, J, B) adj(Â_b)[r, j]; zero for invalid walkers.         
* `logdet`: (B,) log|det Â_b|; 0 for invalid walkers.                   
* `sgndet`: (B,) sign of det Â_b; 0 = invalid walker.               
* `logβ`: (R·B,) column shifts β_c.                                     
* `logγ`: (J, B) row shifts γ_{j,b}.                                
* `grads`: (p, B) per-walker gradients ∂ log|D(X_b)| / ∂θ.
* `logψ_centering`: (J,) per-state centering α_j.
* `E_mat`: (J, J) weighted energy matrix Ē ≈ S⁻¹H.
* `U`: (J, J) eigenvectors, φ_i = Σ_j U[j, i] ψ_j (α-centered basis).
"""
struct Replicas{A1<:AbstractVector, A2<:AbstractMatrix, A3<:AbstractArray}
    J::Int                      # number of states
    R::Int                      # number of replicas (= J)
    B::Int                      # number of walkers

    # walker matrices (fully equilibrated): adj + det
    Ψn::A3                      # (J, R, B)  scratch
    Ψn_adj::A3                  # (R, J, B)  adj(Â_b)[r, j]     
    logdet::A1                  # (B,)       log|det Â_b|               
    sgndet::A1                  # (B,)       sign det Â_b, 0 = invalid   
    logβ::A1                    # (B·R,)     column shift β_c           
    logγ::A2                    # (J, B)     row shift γ_{j,b}          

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
            KernelAbstractions.zeros(backend, T, R, J, B),         # Ψn_adj
            KernelAbstractions.zeros(backend, T, B),               # logdet         
            KernelAbstractions.zeros(backend, T, B),               # sgndet     
            KernelAbstractions.zeros(backend, T, R * B),           # logβ               
            KernelAbstractions.zeros(backend, T, J, B),            # logγ           
            KernelAbstractions.allocate(backend, T, p, B),         # grads
            KernelAbstractions.zeros(backend, T, J),               # logψ_centering
            KernelAbstractions.zeros(backend, T, J, J),            # E_mat
            KernelAbstractions.zeros(backend, T, J, J))            # U
end

"""
    _det_args(rep) -> (logdet, sgndet)

Return the stored determinant data of the walker matrices for use inside kernels.

* `rep::Replicas`: `(rep.logdet, rep.sgndet)`, the (B,) vectors of
  log|det Â_b| and sign(det Â_b) (`sgndet[b] = 0` marks an invalid walker).
* `rep::Nothing` (ground state, no replicas): `(nothing, nothing)`, so that
  [`_inv_det`](@ref) and [`_abs_det`](@ref) dispatch to the factor 1.

Lets the same kernel serve both cases without branching on replicas.
"""
_det_args(::Nothing) = (nothing, nothing)
_det_args(rep::Replicas) = (rep.logdet, rep.sgndet)

"""
    build_adj!(rep, n_logψ, n_sign, grad_mask) -> Ψn_adj

Compute, for every walker, the adjugate and determinant of its equilibrated matrix
Â_b by launching [`_kernel_adj_batched!`](@ref) (one thread per walker). Results are
written to `rep.Ψn_adj`, `rep.logdet`, `rep.sgndet`, `rep.logβ` and `rep.logγ`;
`rep.Ψn` is used as scratch. Without replicas (`rep::Nothing`) this is a no-op.

Storing adj and det instead of the inverse keeps everything finite at nodes:
proposals use the adjugate, the CTMC weight only multiplies by |det|, and division
by det happens only where the true ratio is needed.

`grad_mask` only receives `true` (invalid walkers) and must be reset before the
call (see [`ctmc_sample!`](@ref)).
"""
build_adj!(::Nothing, n_logψ, n_sign, grad_mask) = nothing

function build_adj!(rep::Replicas, n_logψ, n_sign, grad_mask)
    backend = KernelAbstractions.get_backend(rep.Ψn)
    _kernel_adj_batched!(backend)(rep.Ψn_adj, rep.Ψn, rep.logdet, rep.sgndet, rep.logβ,
                                  rep.logγ, grad_mask, n_logψ, n_sign, rep.B; ndrange = rep.B)
    return rep.Ψn_adj
end

"""
    apply_replica_seed!(ansatz, seed, n_logψ, n_sign, grad_mask; κ_max = 1000) -> seed

Turn the prefilled gradient seed (from [`init_gradient_seed!`](@ref)) into the seed
of log|D| and apply the hard gradient mask. Must run after `init_gradient_seed!` and
before backprop.

* With replicas: launches [`_kernel_replica_seed!`](@ref). Afterwards backprop +
  [`reduce_replicas!`](@ref) gives O_b = ∂ log|det Ψ_b| / ∂θ (Jacobi's formula).
* Without replicas: launches [`_kernel_gs_condition!`](@ref), which only checks and
  masks the seed.

Walkers whose final seed is non-finite or exceeds `κ_max` (close to a node) get a
zero seed and `grad_mask[b] = true`. Only the gradient mask is written; the energy
mask `clipped` is not touched.
"""
apply_replica_seed!(ansatz, seed, n_logψ, n_sign, grad_mask; κ_max = 1000f0) =
    apply_replica_seed!(ansatz.replicas, ansatz, seed, n_logψ, n_sign, grad_mask; κ_max)

# ground state
function apply_replica_seed!(::Nothing, ansatz, seed, n_logψ, n_sign, grad_mask; κ_max = 1000f0)
    backend = KernelAbstractions.get_backend(seed)
    _kernel_gs_condition!(backend)(seed, grad_mask, eltype(seed)(κ_max);
                                   ndrange = length(grad_mask))
    return seed
end

function apply_replica_seed!(rep::Replicas, ansatz, seed, n_logψ, n_sign, grad_mask; κ_max = 1000f0)
    S = ansatz.ansatz_type.num_outputs
    backend = KernelAbstractions.get_backend(seed)
    _kernel_replica_seed!(backend)(seed, grad_mask, n_logψ, n_sign, rep.Ψn_adj, rep.logdet,
                                   rep.sgndet, rep.logβ, rep.logγ, rep.B, S,
                                   eltype(seed)(κ_max); ndrange = rep.B)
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

