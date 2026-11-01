
# parent p: is a position on R*B 

@inline _sign_at(s::AbstractArray, j, c) = s[j, c]
@inline _sign_at(s::Number, j, c) = s

# Ψn :: (J, R, B);  n_logψ, n_sign :: (J, R*B) from log_psi! on vals_n (blocked columns)
function build_Ψ!(Ψn, n_logψ, n_sign, B)
    backend = KernelAbstractions.get_backend(Ψn)
    _kernel_build_Ψ!(backend)(Ψn, n_logψ, n_sign, B; ndrange = B)
    return Ψn
end

@kernel function _kernel_build_Ψ!(Ψn, @Const(n_logψ), @Const(n_sign), B)
    b = @index(Global)
    J, R = size(Ψn, 1), size(Ψn, 2)
    for r in 1:R
        col = (r - 1) * B + b
        for j in 1:J
            Ψn[j, r, b] = _sign_at(n_sign, j, col) * exp(n_logψ[j, col])
        end
    end
end

# Ψm :: (J, R, K_cap);  m_logψ, m_sign :: (J, total) from log_psi! on vals_offdiag_valid
# one thread per parent p, loops over its off-diagonals
function build_Ψ_offdiag!(Ψm, n_logψ, n_sign, m_logψ, m_sign, offsets, B, R)
    backend = KernelAbstractions.get_backend(Ψm)
    _kernel_build_Ψ_offdiag!(backend)(Ψm, n_logψ, n_sign, m_logψ, m_sign, offsets, B;
                                      ndrange = R * B)
    return Ψm
end

@kernel function _kernel_build_Ψ_offdiag!(Ψm, @Const(n_logψ), @Const(n_sign),
                                          @Const(m_logψ), @Const(m_sign), @Const(offsets), B)
    p = @index(Global)
    J, R = size(Ψm, 1), size(Ψm, 2)
    rp = (p - 1) ÷ B + 1                       # replica being replaced
    b  = (p - 1) % B + 1                       # walker
    k0 = p == 1 ? 0 : Int(offsets[p - 1])
    k1 = Int(offsets[p])
    for k in (k0 + 1):k1
        for r in 1:R
            if r == rp                          # the off-diagonal configuration
                for j in 1:J
                    Ψm[j, r, k] = _sign_at(m_sign, j, k) * exp(m_logψ[j, k])
                end
            else                                # the other, unchanged replicas
                col = (r - 1) * B + b
                for j in 1:J
                    Ψm[j, r, k] = _sign_at(n_sign, j, col) * exp(n_logψ[j, col])
                end
            end
        end
    end
end

# log|det| and sign of many small matrices (LU, partial pivoting), overwrites A
function logabsdet_batched!(logabs, sgn, A, N)
    N == 0 && return logabs, sgn                     # nothing to do, don't launch
    backend = KernelAbstractions.get_backend(A)
    _kernel_logabsdet_batched!(backend)(logabs, sgn, A; ndrange = N)
    return logabs, sgn
end

@kernel function _kernel_logabsdet_batched!(logabs, sgn, A)
    n = @index(Global)
    J = size(A, 1)
    T = eltype(A)
    la = zero(T); sg = one(T)
    for k in 1:J
        p = k; amax = abs(A[k, k, n])
        for i in (k + 1):J
            v = abs(A[i, k, n])
            if v > amax
                amax = v; p = i
            end
        end
        if amax == zero(T)                    # singular: equal replicas or underflow
            la = T(-Inf); sg = zero(T)
            break
        end
        if p != k
            for jj in k:J
                tmp = A[k, jj, n]; A[k, jj, n] = A[p, jj, n]; A[p, jj, n] = tmp
            end
            sg = -sg
        end
        piv = A[k, k, n]
        la += log(abs(piv)); sg *= sign(piv)
        for i in (k + 1):J
            f = A[i, k, n] / piv
            for jj in (k + 1):J
                A[i, jj, n] -= f * A[k, jj, n]
            end
        end
    end
    logabs[n] = la
    sgn[n] = sg
end
