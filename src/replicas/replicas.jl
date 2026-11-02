
"""
    Replicas(backend, T, J, R, B, p; K_cap = 8 * R * B)

Buffers for the NES determinant ansatz with `J` states and `R = J` replicas over
`B` walkers. NN columns are blocked by replica: column `c = (r - 1) * B + b` is
replica `r` of walker `b`.

# Fields
* `J`, `R`, `B`: number of states, replicas (`R == J`) and walkers.
* `Ψn`: (J, R, B) scratch for Ψ_b[j, r] = ψ_j(x_{b,r}); overwritten by the
  determinant and inverse kernels.
* `Ψn_inv`: (J, R, B) inverse Ψ_b^{-1}, stored as `Ψn_inv[r, j, b]`; filled by
  [`build_Ψ_inv!`](@ref), used by the gradient seed and the matrix local energy.
* `logD_n`, `sD_n`: (B,) log|det Ψ_b| and its sign for the current walkers.
* `Ψm`: GPUGrowColumnBuffer (J, R, cap) scratch for the off-diagonal matrices.
* `logD_m`, `sD_m`: GPUGrowColumnBuffer (cap,) off-diagonal log|det| and sign.
* `grads`: (p, B) per-walker gradients ∂ log|D(X_b)| / ∂θ, filled by
  [`reduce_replicas!`](@ref).
"""
struct Replicas{A1<:AbstractVector, A2<:AbstractMatrix, A3<:AbstractArray, GM, GV}
    J::Int                      # number of states
    R::Int                      # number of replicas (= J)
    B::Int                      # number of walkers

    # original states
    Ψn::A3                      # (J, R, B)  scratch, overwritten by LU / Gauss–Jordan
    Ψn_inv::A3                  # (J, R, B)  Ψ_b^{-1}, stored as [r, j, b]
    logD_n::A1                  # (B,)
    sD_n::A1                    # (B,)

    # offdiagonals states
    Ψm::GM                      # GPUGrowColumnBuffer, (J, R, cap)
    logD_m::GV                  # GPUGrowColumnBuffer, (cap,)
    sD_m::GV                    # GPUGrowColumnBuffer, (cap,)

    # per-sample gradients - replica reduced
    grads::A2                   # (p, B), filled by reduce_replicas!
    logψ_centering::A1          # (J,) per-state centering, set by set_centering!
end

function Replicas(backend, ::Type{T}, J::Int, R::Int, B::Int, p::Int; K_cap::Int = 8 * R * B) where {T}
    J == R || throw(ArgumentError("determinant needs R == J (got J=$J, R=$R)"))
    return Replicas(J, R, B,
            KernelAbstractions.allocate(backend, T, J, R, B),      # Ψn
            KernelAbstractions.allocate(backend, T, J, R, B),      # Ψn_inv
            KernelAbstractions.allocate(backend, T, B),            # logD_n
            KernelAbstractions.allocate(backend, T, B),            # sD_n
            GPUGrowColumnBuffer(backend, T, (J, R), K_cap),        # Ψm
            GPUGrowColumnBuffer(backend, T, K_cap),                # logD_m
            GPUGrowColumnBuffer(backend, T, K_cap),                # sD_m
            KernelAbstractions.allocate(backend, T, p, B),         # grads
            KernelAbstractions.allocate(backend, T, J))         # per-state centering
end

# Ψn :: (J, R, B);  n_logψ, n_sign :: (J, R*B) from log_psi! on vals_n (blocked columns)
function build_Ψ!(Ψn, n_logψ, n_sign, B)
    backend = KernelAbstractions.get_backend(Ψn)
    _kernel_build_Ψ!(backend)(Ψn, n_logψ, n_sign, B; ndrange = B)
    return Ψn
end
    
"""
    build_Ψ_inv!(rep, n_logψ, n_sign) -> Ψn_inv

Rebuild Ψ_b[j, r] = ψ_j(x_{b,r}) (destroyed by the determinant) and invert it,
for every walker b. Result in `rep.Ψn_inv` (J, R, B), stored as Ψn_inv[r, j, b].
Singular walkers (sD_n = 0) are left undefined; consumers must check `sD_n`.
"""
build_Ψ_inv!(::Nothing, n_logψ, n_sign) = nothing

function build_Ψ_inv!(rep::Replicas, n_logψ, n_sign)
    build_Ψ!(rep.Ψn, n_logψ, n_sign, rep.B)           # Ψn is scratch again
    inv_batched!(rep.Ψn_inv, rep.Ψn, rep.sD_n, rep.B)  # overwrites Ψn
    return rep.Ψn_inv
end


# current configurations → (B,)
function determinants!(rep::Replicas, n_logψ, n_sign)
    build_Ψ!(rep.Ψn, n_logψ, n_sign, rep.B)
    logabsdet_batched!(rep.logD_n, rep.sD_n, rep.Ψn, rep.B)    # overwrites Ψn
    return rep.logD_n, rep.sD_n
end

# off-diagonals → (total,)
function determinants!(rep::Replicas, n_logψ, n_sign, m_logψ, m_sign, offsets, total::Int)
    Ψm = ensure_capacity!(rep.Ψm, total)
    logD_m = ensure_capacity!(rep.logD_m, total)
    sD_m = ensure_capacity!(rep.sD_m, total)

    build_Ψ_offdiag!(Ψm, n_logψ, n_sign, m_logψ, m_sign, offsets, rep.B, rep.R)
    logabsdet_batched!(logD_m, sD_m, Ψm, total)                # overwrites Ψm
    return view(logD_m, 1:total), view(sD_m, 1:total)
end

# walkers: (B,) amplitudes. Without replicas, the "determinant" is just ψ itself.
walker_amplitudes!(::Nothing, n_logψ, n_sign) = (n_logψ, n_sign)
walker_amplitudes!(rep::Replicas, n_logψ, n_sign) = determinants!(rep, n_logψ, n_sign)

# off-diagonals: (total,) amplitudes. Without replicas, the "determinant" is just ψ itself.
walker_amplitudes!(::Nothing, n_logψ, n_sign, m_logψ, m_sign, offsets, total) = (m_logψ, m_sign)
walker_amplitudes!(rep::Replicas, n_logψ, n_sign, m_logψ, m_sign, offsets, total) =
    determinants!(rep, n_logψ, n_sign, m_logψ, m_sign, offsets, total)

"""
    apply_replica_seed!(ansatz, seed, n_logψ, n_sign) -> seed

Multiply the gradient seed of state j in column c = (r-1)·B + b by
A_b[j, r] = Ψ_b[j, r] · Ψ_b^{-1}[r, j], so that backprop + [`reduce_replicas!`](@ref)
gives ∂ log|det Ψ_b| / ∂θ (Jacobi's formula). Walkers with det = 0 get a zero seed.
Must run after [`init_gradient_seed!`](@ref) and before backprop.
"""
apply_replica_seed!(ansatz, seed, n_logψ, n_sign) =
    apply_replica_seed!(ansatz.replicas, ansatz, seed, n_logψ, n_sign)

apply_replica_seed!(::Nothing, ansatz, seed, n_logψ, n_sign) = seed

function apply_replica_seed!(rep::Replicas, ansatz, seed, n_logψ, n_sign)
    S = ansatz.ansatz_type.num_outputs
    backend = KernelAbstractions.get_backend(seed)
    _kernel_replica_seed!(backend)(seed, n_logψ, n_sign, rep.Ψn_inv, rep.sD_n, rep.B, S;
                                   ndrange = rep.R * rep.B)
    return seed
end

@kernel function _kernel_replica_seed!(seed, @Const(n_logψ), n_sign, @Const(Ψn_inv),
                                       @Const(sD_n), B, S)
    c = @index(Global, Linear)                    # one thread per NN column (R·B of them)
    J = size(Ψn_inv, 1)
    T = eltype(seed)
    r = (c - 1) ÷ B + 1                           # which replica this column is
    b = (c - 1) % B + 1                           # which walker it belongs to

    if sD_n[b] == zero(T)                         # det = 0: no inverse, weight is 0 anyway
        for row in 1:(J * S)
            seed[row, c] = zero(T)                # → zero gradient for this walker
        end
    else
        for j in 1:J
            # A_b[j, r] = Ψ_b[j, r] · Ψ_b^{-1}[r, j]; Ψ_b[j, r] recomputed inline
            a = _sign_at(n_sign, j, c) * exp(clamp(n_logψ[j, c], T(-80), T(80))) * Ψn_inv[r, j, b]
            for s in 1:S                          # all rows of state j (1 or 2)
                seed[(j - 1) * S + s, c] *= a     # multiply, keeping orig. seed factor
            end
        end
    end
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

