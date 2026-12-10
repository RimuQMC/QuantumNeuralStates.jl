
# parent p: is a position on R*B 

"""
    _sign_at(s, j, c)

Return the sign of state `j` in NN column `c`.

* `s::AbstractArray`: per-state, per-column signs (e.g. `n_sign` of shape (J, R·B)),
  returns `s[j, c]`.
* `s::Number`: a single sign for all entries (e.g. real, positive ansatz without
  sign output), returned unchanged.
"""
@inline _sign_at(s::AbstractArray, j, c) = s[j, c]
@inline _sign_at(s::Number, j, c) = s

"""
    _inv_det(logdet, sgndet, b, T) -> T

Return `1 / det Â_b` for walker `b`, computed as
`sgndet[b] · exp(−logdet[b])` with the exponent capped at 80 to avoid overflow.
Gives `0` for invalid walkers (`sgndet[b] = 0`) and `1` without replicas
(`logdet = sgndet = nothing`). 

Used where the true ratio ρ = ρ̃ / det Â_b is required (local energy, gradient seed).
"""
@inline _inv_det(::Nothing, ::Nothing, b, ::Type{T}) where {T} = one(T)
@inline _inv_det(logdet, sgndet, b, ::Type{T}) where {T} =
    sgndet[b] * exp(min(-logdet[b], T(80)))                 # 1 / det Â_b, 0 if invalid

"""
    _abs_det(logdet, b, T) -> T

Return `|det Â_b| = exp(logdet[b])` for walker `b`, or `1` without replicas
(`logdet = nothing`). Used for the CTMC weight w_b ∝ |det Â_b| / Σ_g |ρ̃_g|,
where the determinant is only multiplied, never divided.
"""
@inline _abs_det(::Nothing, b, ::Type{T}) where {T} = one(T)
@inline _abs_det(logdet, b, ::Type{T}) where {T} = exp(logdet[b])   # |det Â_b|

"""
    _kernel_adj_batched!(adj, A, logdet, sgndet, logβ, logγ, grad_mask, n_logψ, n_sign, B)

One thread per walker `b`. Computes the column shifts β_c and row shifts γ_{j,b},
builds the equilibrated matrix Â_b (|entries| ≤ 1) in `A`, and inverts it by
Gauss–Jordan with partial pivoting (numerically zero pivots → ±eps). Stores the
adjugate `adj[:, :, b] = det Â_b · Â_b⁻¹`, `logdet[b] = log|det Â_b|` and
`sgndet[b] = sign(det Â_b)`. Walkers with non-finite input or result get
`adj = 0`, `sgndet = 0` and `grad_mask[b] = true`. `A` is overwritten (scratch).
"""
@kernel function _kernel_adj_batched!(adj, A, logdet, sgndet, logβ, logγ, grad_mask,
                                      @Const(n_logψ), n_sign, B)
    b = @index(Global)
    J = size(A, 1)
    T = eltype(A)
    δ = eps(T)
    ok = true

    # --- 1) column shifts β_c = max_j logψ[j, c] -------------------------------------
    for r in 1:J
        c = (r - 1) * B + b
        β = T(-Inf)
        for j in 1:J
            v = n_logψ[j, c]
            (isnan(v) || v == T(Inf)) && (ok = false)      # −Inf (ψ = 0) is legitimate
            β = max(β, v)
        end
        isfinite(β) || (β = zero(T))                       # all-zero column: det = 0, fine
        logβ[c] = β
    end

    # --- 2) row shifts γ_{j,b} = max_r (logψ[j, c] − β_c) ≤ 0 ------------------------
    for j in 1:J
        γ = T(-Inf)
        for r in 1:J
            c = (r - 1) * B + b
            γ = max(γ, n_logψ[j, c] - logβ[c])
        end
        isfinite(γ) || (γ = zero(T))                       # state j zero on all replicas
        logγ[j, b] = γ
    end

    # --- 3) Â_b (|entries| ≤ 1) and the identity on the right-hand side ---------------
    for r in 1:J
        c = (r - 1) * B + b
        for j in 1:J
            A[j, r, b] = _sign_at(n_sign, j, c) *
                         exp(max(n_logψ[j, c] - logβ[c] - logγ[j, b], T(-80)))
        end
    end
    for i in 1:J, jj in 1:J
        adj[i, jj, b] = i == jj ? one(T) : zero(T)
    end

    # --- 4) Gauss–Jordan: [Â | I] → [I | Â^{-1}], det = sign · Π pivots ----------------
    log_abs = zero(T)
    sgn = one(T)
    if ok
        for k in 1:J
            p = k
            amax = abs(A[k, k, b])                         # pivot search in column k
            for i in (k + 1):J
                v = abs(A[i, k, b])
                if v > amax
                    amax = v; p = i
                end
            end
            if p != k                                      # row swap in both halves
                for jj in k:J
                    tmp = A[k, jj, b]; A[k, jj, b] = A[p, jj, b]; A[p, jj, b] = tmp
                end
                for jj in 1:J
                    tmp = adj[k, jj, b]; adj[k, jj, b] = adj[p, jj, b]; adj[p, jj, b] = tmp
                end
                sgn = -sgn                                 # swap flips the sign of det
            end
            piv = A[k, k, b]
            if abs(piv) < δ                                # numerically zero → ±eps
                piv = signbit(piv) ? -δ : δ
                A[k, k, b] = piv
            end
            log_abs += log(abs(piv))
            piv < zero(T) && (sgn = -sgn)

            inv_piv = one(T) / piv                         # normalize pivot row
            for jj in k:J
                A[k, jj, b] *= inv_piv
            end
            for jj in 1:J
                adj[k, jj, b] *= inv_piv
            end
            for i in 1:J                                   # eliminate column k in other rows
                i == k && continue
                f = A[i, k, b]
                f == zero(T) && continue
                for jj in k:J
                    A[i, jj, b] -= f * A[k, jj, b]
                end
                for jj in 1:J
                    adj[i, jj, b] -= f * adj[k, jj, b]
                end
            end
        end

        # --- 5) adj Â = det Â · Â^{-1} (bounded by Hadamard) -----------------------------
        d = sgn * exp(log_abs)
        for i in 1:J, jj in 1:J
            v = adj[i, jj, b] * d
            isfinite(v) || (ok = false)
            adj[i, jj, b] = v
        end
    end

    # --- 6) invalid walker (non-finite input / result) ----------------------------------
    if !ok
        for i in 1:J, jj in 1:J
            adj[i, jj, b] = zero(T)
        end
        log_abs = zero(T)
        sgn = zero(T)
        grad_mask[b] = true
    end
    logdet[b] = log_abs
    sgndet[b] = sgn
end

"""
    _kernel_gs_condition!(seed, grad_mask, κ_max)

Ground state (no replicas), one thread per walker `b`. Checks the prefilled
gradient seed: if any entry of `seed[:, b]` is non-finite or exceeds `κ_max` in
magnitude (for `LogPsiSignTanh`: |o₂| < 1/κ_max, i.e. close to a node), or the
walker is already in `grad_mask`, all its seeds are set to zero and
`grad_mask[b] = true`. Zeroing (instead of relying on weight 0) keeps NaN out of
the Jacobian.
"""
@kernel function _kernel_gs_condition!(seed, grad_mask, κ_max)
    b = @index(Global, Linear)                    # walker
    T = eltype(seed)
    drop = grad_mask[b]
    for row in axes(seed, 1)
        v = abs(seed[row, b])
        (isfinite(v) && v <= κ_max) || (drop = true)
    end
    if drop
        grad_mask[b] = true
        for row in axes(seed, 1)
            seed[row, b] = zero(T)
        end
    end
end

"""
    _seed_factor(n_logψ, n_sign, adj, logβ, logγ, inv_d, j, r, c, b, T) -> T

Jacobi factor A_b[j, r] = Ψ_b[j, r] · Ψ_b⁻¹[r, j] of state `j` and replica `r`
(NN column `c`) of walker `b`, computed from the stored quantities as

    A_b[j, r] = Â_b[j, r] · adj(Â_b)[r, j] · (1 / det Â_b),

with Â_b[j, r] = sign · exp(ℓ_jc − β_c − γ_jb). The shifts β, γ cancel exactly.
The bounded product Â · adj is formed first, then multiplied by [`_inv_det`](@ref).
"""
@inline function _seed_factor(n_logψ, n_sign, adj, logβ, logγ, inv_d, j, r, c, b, ::Type{T}) where {T}
    Âjr = _sign_at(n_sign, j, c) * exp(max(n_logψ[j, c] - logβ[c] - logγ[j, b], T(-80)))
    return (Âjr * adj[r, j, b]) * inv_d
end

"""
    _kernel_replica_seed!(seed, grad_mask, n_logψ, n_sign, adj, logdet, sgndet,
                          logβ, logγ, B, S, κ_max)

With replicas, one thread per walker `b`. Turns the prefilled seed
(∂ log ψ_j / ∂ output) into the seed of log|det Ψ_b| by multiplying the rows of
state `j` in column `c = (r-1)·B + b` with A_b[j, r] (see [`_seed_factor`](@ref)),
so that backprop + replica reduction gives O_b = ∂ log|det Ψ_b| / ∂θ.

Pass 1 checks all final seed values `A_b[j, r] · seed` of the walker: if any is
non-finite or exceeds `κ_max` in magnitude, or the walker is already in
`grad_mask` (invalid), pass 2 sets all its `J·S` rows in all `R` columns to zero and
marks `grad_mask[b] = true`; otherwise the seeds are multiplied in place.
"""
@kernel function _kernel_replica_seed!(seed, grad_mask, @Const(n_logψ), n_sign, @Const(adj),
                                       @Const(logdet), @Const(sgndet), @Const(logβ),
                                       @Const(logγ), B, S, κ_max)
    b = @index(Global, Linear)
    R, J = size(adj, 1), size(adj, 2)
    T = eltype(seed)
    inv_d = _inv_det(logdet, sgndet, b, T)

    # pass 1: decide on the FINAL seed values (invalid walkers are already in grad_mask)
    drop = grad_mask[b]
    if !drop
        for r in 1:R, j in 1:J
            c = (r - 1) * B + b
            a = _seed_factor(n_logψ, n_sign, adj, logβ, logγ, inv_d, j, r, c, b, T)
            for s in 1:S                                       # ◆ CHANGED: check A · prefilled seed
                v = abs(seed[(j - 1) * S + s, c] * a)
                (isfinite(v) && v <= κ_max) || (drop = true)
            end
        end
    end

    # pass 2: zero the whole walker, or multiply by A_b[j, r]
    if drop
        grad_mask[b] = true
        for r in 1:R
            c = (r - 1) * B + b
            for row in 1:(J * S)
                seed[row, c] = zero(T)
            end
        end
    else
        for r in 1:R, j in 1:J
            c = (r - 1) * B + b
            a = _seed_factor(n_logψ, n_sign, adj, logβ, logγ, inv_d, j, r, c, b, T)
            for s in 1:S                                 # all rows of state j (1 or 2)
                seed[(j - 1) * S + s, c] *= a
            end
        end
    end
end

"""
    _kernel_state_max!(shift, logψ)

One thread per state `j`. Writes `shift[j] = max_c logψ[j, c]`, the maximum
log-amplitude of state `j` over all NN columns (the whole batch). Used to set the
batch-global per-state centering α_j ([`logψ_centering`](@ref)).
"""
@kernel function _kernel_state_max!(shift, @Const(logψ))
    j = @index(Global)
    T = eltype(shift)
    mx = T(-Inf)
    for c in 1:size(logψ, 2)
        mx = max(mx, logψ[j, c])
    end
    shift[j] = mx
end


