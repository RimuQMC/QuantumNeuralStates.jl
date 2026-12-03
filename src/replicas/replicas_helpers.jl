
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

# Gauss–Jordan with partial pivoting; overwrites A, writes A_inv[r, j, n] and singular[n]
@kernel function _kernel_inv_batched!(A_inv, singular, A, log_rtol)
    n = @index(Global)
    J = size(A, 1)
    T = eltype(A)

    for i in 1:J, jj in 1:J                           # A_inv = I
        A_inv[i, jj, n] = i == jj ? one(T) : zero(T)
    end

    # edit A: log of the column scales, Σ_k log max_i |A[i,k]|  (before A is overwritten)
    log_scale = zero(T)
    for k in 1:J
        cmax = zero(T)
        for i in 1:J
            cmax = max(cmax, abs(A[i, k, n]))
        end
        log_scale += log(cmax)
    end
    log_det = zero(T)

    ok = true
    for k in 1:J
        p = k
        amax = abs(A[k, k, n])                 # pivot search in column k
        for i in (k + 1):J
            v = abs(A[i, k, n])
            if v > amax
                amax = v; p = i
            end
        end
        if !(amax > zero(T))
            ok = false
            break
        end
        log_det += log(amax)
        # if amax == zero(T)                            # zero pivot: no inverse
        #     ok = false
        #     break
        # end
        if p != k                                     # row swap in both halves
            for jj in k:J
                tmp = A[k, jj, n]; A[k, jj, n] = A[p, jj, n]; A[p, jj, n] = tmp
            end
            for jj in 1:J
                tmp = A_inv[k, jj, n]; A_inv[k, jj, n] = A_inv[p, jj, n]; A_inv[p, jj, n] = tmp
            end
        end
        inv_piv = one(T) / A[k, k, n]                 # normalize pivot row
        for jj in k:J
            A[k, jj, n] *= inv_piv
        end
        for jj in 1:J
            A_inv[k, jj, n] *= inv_piv
        end
        for i in 1:J                                  # eliminate column k in all other rows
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

    # edit C: near-singular = |det| tiny relative to the column scales (scale-free)
    if ok && !(log_det - log_scale > log_rtol)
        ok = false
    end
    # P4 edit 2: a finished inverse with Inf/NaN entries counts as singular too
    if ok
        for i in 1:J, jj in 1:J
            isfinite(A_inv[i, jj, n]) || (ok = false)
        end
    end
    if !ok                                            # singular: zero inverse, safe for consumers
        for i in 1:J, jj in 1:J
            A_inv[i, jj, n] = zero(T)
        end
    end
    singular[n] = !ok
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


