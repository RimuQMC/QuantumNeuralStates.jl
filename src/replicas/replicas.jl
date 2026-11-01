
struct Replicas{A1<:AbstractVector, A2<:AbstractMatrix, A3<:AbstractArray, GM, GV}
    J::Int                      # number of states
    R::Int                      # number of replicas (= J)
    B::Int                      # number of walkers

    # original states
    Ψn::A3                      # (J, R, B)
    logD_n::A1                  # (B,)
    sD_n::A1                    # (B,)

    # offdiagonals states
    Ψm::GM                      # GPUGrowColumnBuffer, (J, R, cap)
    logD_m::GV                  # GPUGrowColumnBuffer, (cap,)
    sD_m::GV                    # GPUGrowColumnBuffer, (cap,)

    # per-sample gradients - replica reduced
    grads::A2                   # (p, B), filled by reduce_replicas!
end

function Replicas(backend, ::Type{T}, J::Int, R::Int, B::Int, p::Int; K_cap::Int = 8 * R * B) where {T}
    J == R || throw(ArgumentError("determinant needs R == J (got J=$J, R=$R)"))
    return Replicas(J, R, B,
            KernelAbstractions.allocate(backend, T, J, R, B),
            KernelAbstractions.allocate(backend, T, B),
            KernelAbstractions.allocate(backend, T, B),
            GPUGrowColumnBuffer(backend, T, (J, R), K_cap),
            GPUGrowColumnBuffer(backend, T, K_cap),
            GPUGrowColumnBuffer(backend, T, K_cap),
            KernelAbstractions.allocate(backend, T, p, B))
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
