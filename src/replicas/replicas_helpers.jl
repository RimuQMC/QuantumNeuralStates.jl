
# parent p: is a position on R*B 

@inline _sign_at(s::AbstractArray, j, c) = s[j, c]
@inline _sign_at(s::Number, j, c) = s


@kernel function _kernel_build_Ψ!(Ψn, @Const(n_logψ), @Const(n_sign), B)
    b = @index(Global)
    J, R = size(Ψn, 1), size(Ψn, 2)
    T = eltype(Ψn)
    for r in 1:R
        col = (r - 1) * B + b
        for j in 1:J
            Ψn[j, r, b] = _sign_at(n_sign, j, col) * exp(clamp(n_logψ[j, col], T(-80), T(80)))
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
    T = eltype(Ψm)
    rp = (p - 1) ÷ B + 1                        # replica being replaced
    b = (p - 1) % B + 1                         # walker
    k0 = p == 1 ? 0 : Int(offsets[p - 1])
    k1 = Int(offsets[p])
    for k in (k0 + 1):k1
        for r in 1:R
            if r == rp                          # the off-diagonal configuration
                for j in 1:J
                    Ψm[j, r, k] = _sign_at(m_sign, j, k) * exp(clamp(m_logψ[j, k], T(-80), T(80)))
                end
            else                                # the other, unchanged replicas
                col = (r - 1) * B + b
                for j in 1:J
                    Ψm[j, r, k] = _sign_at(n_sign, j, col) * exp(clamp(n_logψ[j, col], T(-80), T(80)))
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

# inverse of many small matrices (Gauss–Jordan, partial pivoting), overwrites A
function inv_batched!(A_inv, A, sD, N)
    N == 0 && return A_inv
    backend = KernelAbstractions.get_backend(A)
    _kernel_inv_batched!(backend)(A_inv, A, sD; ndrange = N)
    return A_inv
end

@kernel function _kernel_inv_batched!(A_inv, A, @Const(sD))
    n = @index(Global)
    J = size(A, 1)
    T = eltype(A)

    if sD[n] != zero(T)                               # singular: skip, seed sets 0 anyway
        for i in 1:J, jj in 1:J                       # A_inv = I
            A_inv[i, jj, n] = i == jj ? one(T) : zero(T)
        end
        for k in 1:J
            p = k; amax = abs(A[k, k, n])
            for i in (k + 1):J
                v = abs(A[i, k, n])
                if v > amax
                    amax = v; p = i
                end
            end
            if p != k                                 # row swap in both halves
                for jj in k:J
                    tmp = A[k, jj, n]; A[k, jj, n] = A[p, jj, n]; A[p, jj, n] = tmp
                end
                for jj in 1:J
                    tmp = A_inv[k, jj, n]; A_inv[k, jj, n] = A_inv[p, jj, n]; A_inv[p, jj, n] = tmp
                end
            end
            inv_piv = one(T) / A[k, k, n]             # normalize pivot row
            for jj in k:J
                A[k, jj, n] *= inv_piv
            end
            for jj in 1:J
                A_inv[k, jj, n] *= inv_piv
            end
            for i in 1:J                              # eliminate column k in all other rows
                i == k && continue
                f = A[i, k, n]
                f == zero(T) && continue
                for jj in k:J
                    A[i, jj, n] -= f * A[k, jj, n]
                end
                for jj in 1:J
                    A_inv[i, jj, n] -= f * A_inv[k, jj, n]
                end
            end
        end
    end
end

# c_j = max over all columns of state j; one thread per state
@kernel function _kernel_state_max!(shift, @Const(logψ))
    j = @index(Global)
    T = eltype(shift)
    mx = T(-Inf)
    for c in 1:size(logψ, 2)
        mx = max(mx, logψ[j, c])
    end
    shift[j] = mx
end


