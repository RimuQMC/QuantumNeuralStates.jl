# using Rimu
# using NNlib
# using Statistics
# using StatsBase
# using KernelAbstractions

# ---------------------------------------------------------------------------
# Metropolis Monte Carlo sampler (works for both single/batch inputs)
# inspiration: https://arxiv.org/pdf/2402.11014
# ---------------------------------------------------------------------------

@inline _sgn(s::Number, i) = s
@inline _sgn(s::AbstractArray, i) = s[i]

"""
    VMCBuffer(ansatz, addr; K_init = nothing)

This structure holds all intermediate variables of a VMC step. All buffers live on the
device of `ansatz.model` (CPU or GPU), except the host scratch `median_cpu`.

Two masks and two weight vectors, used with and without replicas:
* `clipped` → `weights`: energy, variance, energy matrix (E_L outliers, dead walkers).
* `grad_mask` → `weights_grad`: gradient / minSR (invalid walkers, ill-conditioned or
  non-finite seeds, plus everything in `clipped`).

# Variables
* `ansatz`: [`NeuralAnsatz`](@ref).
* `addr`: Rimu address, used for the address type and to initialise address buffers.

# Keyword Arguments
* `K_init`: initial number of off-diagonal slots per sample. Defaults to the global
    estimate `num_offdiagonals(ansatz.hamiltonian)` if available, otherwise to
    `num_offdiagonals(ansatz.hamiltonian * addr)`. This is only a starting guess; the
    off-diagonal buffers grow automatically if a sample has more connections.
"""
mutable struct VMCBuffer{A, VA<:AbstractVector{A},
                         GRA<:GPUGrowRowBuffer, GRF<:GPUGrowRowBuffer, GC<:GPUGrowColumnBuffer,
                         GCR<:GPUGrowColumnBuffer,
                         BAI<:AbstractArray{Int32}, BAF<:AbstractArray{Float32},
                         BAB<:AbstractVector{Bool}}
    # --- per parent (NN column): P=R*B -----------------------------------------
    addrs_m::VA                     # (P,)    proposed addresses (full tuple per walker)
    addrs_offdiag_buf::GRA          # (K, P)  off-diagonal addresses
    vals_offdiag_buf::GC            # (out_dim, n) network outputs of the off-diagonals
    ham_offdiag_buf::GRF            # (K, P)  off-diagonal matrix elements
    ham_diag::BAF                   # (P,)    diagonal elements H_nn
    offsets::BAI                    # (P,)    cumulative number of off-diagonals
    ratio_buf::GCR                  # (n,)    ρ (no replicas) / ρ̃ = det Â · ρ (replicas)

    # --- per walker: B ---------------------------------------------------------
    E_locs::BAF                     # (B,)    local energies (also rand_vals in CTMC)
    accepted::BAB                   # (B,)    acceptance decision per walker
    clipped::BAB                    # (B,)    mask for clipped configs from E_locs
    grad_mask::BAB                  # (B,)    gradient mask (⊇ clipped after the step)  ◆ NEW
    median_cpu::Vector{Float32}     # (B,)    host scratch for the E_loc median
    weights::BAF                    # (B,)    sampler weights
    weights_grad::BAF               # (B,)    weights for the gradient / minSR          ◆ NEW

    start::Bool                     # when to start E_loc calculations (after thermalisation)

    # outside VMC use
    block_idx::Int
    E_mean::BAF                     # (1,)
    variance::BAF                   # (1,)
end
function VMCBuffer(ansatz, addr; K_init = nothing)
    B = ansatz.B
    R = ansatz.R
    P = B*R
    model_z = last(ansatz.model.layers).z
    out_dim = size(model_z, 1)
    A = typeof(addr)
    T = eltype(model_z)
    backend = KernelAbstractions.get_backend(model_z)

    K0 = if K_init !== nothing
        K_init
    else
        try
            num_offdiagonals(ansatz.hamiltonian)             # global estimate, if available
        catch err
            err isa MethodError || rethrow()                 # fall back only if the method is missing
            num_offdiagonals(ansatz.hamiltonian * addr)      # always available: this column's count
        end
    end
    K0 = max(Int(K0), 1)

    # --- per parent ------------------------------------------------------------
    # proposed addresses: initialised with a valid address, never garbage
    addrs_m = KernelAbstractions.allocate(backend, A, P)
    fill!(addrs_m, addr)

    # off-diagonals: (K, B), grow in K
    addrs_offdiag_buf = GPUGrowRowBuffer(backend, A, K0, (P,))
    ham_offdiag_buf = GPUGrowRowBuffer(backend, T, K0, (P,))

    # network outputs of the off-diagonals: (out_dim, n), grow in n
    vals_offdiag_buf = GPUGrowColumnBuffer(backend, T, (out_dim,), K0 * P)
    # ratios of all off-diagonals: (n,), grow in n
    ratio_buf = GPUGrowColumnBuffer(backend, T, K0 * P)

    ham_diag = KernelAbstractions.zeros(backend, T, P)
    offsets = KernelAbstractions.zeros(backend, Int32, P)

    # --- per walker ------------------------------------------------------------
    E_locs = KernelAbstractions.zeros(backend, T, B)
    accepted = KernelAbstractions.zeros(backend, Bool, B)
    clipped = KernelAbstractions.zeros(backend, Bool, B)
    grad_mask = KernelAbstractions.zeros(backend, Bool, B)          # ◆ NEW
    median_cpu = Vector{Float32}(undef, B)
    weights = KernelAbstractions.zeros(backend, T, B)
    weights_grad = KernelAbstractions.zeros(backend, T, B)          # ◆ NEW

    E_mean = KernelAbstractions.zeros(backend, T, 1)
    variance = KernelAbstractions.zeros(backend, T, 1)

    start = false

    VA = typeof(addrs_m)
    GRA = typeof(addrs_offdiag_buf)
    GRF = typeof(ham_offdiag_buf)
    GC = typeof(vals_offdiag_buf)
    BAI = typeof(offsets)
    BAF = typeof(ham_diag)
    BAB = typeof(accepted)
    GCR = typeof(ratio_buf)

    return VMCBuffer{A,VA,GRA,GRF,GC,GCR,BAI,BAF,BAB}(
                addrs_m, addrs_offdiag_buf, vals_offdiag_buf, ham_offdiag_buf, ham_diag, offsets,
                ratio_buf, E_locs, accepted, clipped, grad_mask, median_cpu,      # ◆ CHANGED
                weights, weights_grad, start, 1, E_mean, variance)                # ◆ CHANGED
end

Base.show(io::IO, ::MIME"text/plain", ::VMCBuffer) = print(io, "VMCBuffer")

"""
    offdiag_ratios!(rep, ratio_buf, n_logψ, n_sign, m_logψ, m_sign, offsets, total) -> ρ

Amplitude ratios of every off-diagonal, in stream order (total,):

* without replicas: ρ_g = ψ(x'_g) / ψ(x_p)  (true ratio)
* ◆ CHANGED, with replicas: unnormalized ratio
      ρ̃_g = (adj Â_b · û_g)_r = det Â_b · D(X_{r←x'_g}) / D(X_b),
      û_j = sign ψ_j(x'_g) · exp(log|ψ_j(x'_g)| − β_p − γ_{j,b})

ρ̃ is the true ratio times the per-walker constant det Â_b, so it is never divided by
det and stays finite at nodes. Proposal probabilities and the (multiplicative)
meanfield factor are unaffected; the local energy multiplies by 1/det, the CTMC
weights by |det|. Invalid walkers have adj = 0 → all ratios 0 → dead.
"""
function offdiag_ratios!(::Nothing, ratio_buf, n_logψ, n_sign, m_logψ, m_sign, offsets, total::Int)
    ρ = ensure_capacity!(ratio_buf, total)
    backend = KernelAbstractions.get_backend(ρ)
    _kernel_ratio_single!(backend)(ρ, n_logψ, n_sign, m_logψ, m_sign, offsets;
                                   ndrange = length(offsets))
    return view(ρ, 1:total)
end

function offdiag_ratios!(rep::Replicas, ratio_buf, n_logψ, n_sign, m_logψ, m_sign, offsets, total::Int)
    ρ = ensure_capacity!(ratio_buf, total)
    backend = KernelAbstractions.get_backend(ρ)
    _kernel_ratio_replicas!(backend)(ρ, rep.Ψn_adj, rep.logβ, rep.logγ, m_logψ, m_sign,   # ◆ CHANGED
                                     offsets, rep.B; ndrange = rep.R * rep.B)
    return view(ρ, 1:total)
end

# one thread per parent p: ψ(x'_g) / ψ(x_p)
@kernel function _kernel_ratio_single!(ρ, @Const(n_logψ), n_sign, @Const(m_logψ), m_sign,
                                       @Const(offsets))
    p = @index(Global, Linear)
    T = eltype(ρ)
    for g in (_column_start(offsets, p) + 1):Int(offsets[p])
        ρ[g] = _sgn(m_sign, g) * _sgn(n_sign, p) *
               exp(clamp(m_logψ[g] - n_logψ[p], T(-40), T(40)))
    end
end

# ◆ CHANGED: one thread per parent p = replica r of walker b: ρ̃_g = (adj Â_b · û_g)_r
@kernel function _kernel_ratio_replicas!(ρ, @Const(adj), @Const(logβ), @Const(logγ),
                                         @Const(m_logψ), m_sign, @Const(offsets), B)
    p = @index(Global, Linear)
    J = size(adj, 2)                           # adj is (R, J, B)
    T = eltype(ρ)
    r = (p - 1) ÷ B + 1
    b = (p - 1) % B + 1
    β = logβ[p]                                # ◆ NEW: shift of the column being replaced
    for g in (_column_start(offsets, p) + 1):Int(offsets[p])
        total = zero(T)
        for j in 1:J
            total += adj[r, j, b] * _sign_at(m_sign, j, g) *
                     exp(clamp(m_logψ[j, g] - β - logγ[j, b], T(-80), T(60)))   # ◆ CHANGED
        end
        ρ[g] = total
    end
end

"""
    ctmc_state_proposal!(ansatz, addrs_m, addrs_n, addrs_m_all, offsets, ρ, rand_vals)

Per walker b: choose one move over all R replica segments with probability
|ρ_g| / Σ_g |ρ_g| (inverse CDF), and write the full new tuple into `addrs_m` (R·B).
Unchosen replicas are copies of `addrs_n`. Without replicas (R = 1) this is the
ordinary CTMC proposal ∝ |ψ(x')/ψ(x)|.

# Variables
* `addrs_m`: (R·B,) receives the proposed tuple of every walker.
* `addrs_n`: (R·B,) current addresses.
* `addrs_m_all`: (K, R·B) off-diagonal addresses; column p belongs to parent p.
* `offsets`: (R·B,) cumulative number of valid off-diagonals per parent.
* `ρ`: (total,) amplitude ratios, see [`offdiag_ratios!`](@ref).
* `rand_vals`: (B,) overwritten with uniforms (E_locs can be reused).

## Note
* a dead walker (Σ|ρ| = 0: no possible move, rank ≤ J−2 or invalid) escapes with
a uniformly chosen move. Its weight is 0 anyway, and in an exact CTMC such a state
would be left immediately. Without this, dead walkers are absorbing.
"""
function ctmc_state_proposal!(ansatz, addrs_m, addrs_n, addrs_m_all, offsets, ρ, rand_vals)
    R, B = ansatz.R, ansatz.B
    Random.rand!(rand_vals)                    # (B,) one uniform per walker
    backend = KernelAbstractions.get_backend(rand_vals)
    _ctmc_proposal_kernel!(backend)(addrs_m, addrs_n, addrs_m_all, offsets, ρ, rand_vals, B, R;
                                    ndrange = B)
    return addrs_m
end

@kernel function _ctmc_proposal_kernel!(addrs_m, @Const(addrs_n), @Const(addrs_m_all),
                                        @Const(offsets), @Const(ρ), @Const(rand_vals), B, R)
    b = @index(Global, Linear)
    T = eltype(ρ)

    for r in 1:R
        p = (r - 1) * B + b
        addrs_m[p] = addrs_n[p]
    end

    tot = zero(T)
    for r in 1:R
        p = (r - 1) * B + b
        start = _column_start(offsets, p)                                          # P1
        for g in (start + 1):Int(offsets[p])
            tot += _move_rate(ρ, g, g - start, p, b, r, addrs_n, addrs_m_all, B, R)   # P1
        end
    end

    if tot > zero(T)
        target = rand_vals[b] * tot
        cumul  = zero(T)
        found  = false
        p_sel  = 0
        k_sel  = 0
        for r in 1:R
            p = (r - 1) * B + b
            start = _column_start(offsets, p)
            for g in (start + 1):Int(offsets[p])
                w = _move_rate(ρ, g, g - start, p, b, r, addrs_n, addrs_m_all, B, R)  # P1
                w > zero(T) || continue
                p_sel = p
                k_sel = g - start
                cumul += w
                if cumul >= target
                    found = true
                    break
                end
            end
            found && break
        end
        addrs_m[p_sel] = addrs_m_all[k_sel, p_sel]
    else                                        # ◆ NEW: escape branch for dead walkers
        n_tot = 0
        for r in 1:R
            p = (r - 1) * B + b
            n_tot += Int(offsets[p]) - _column_start(offsets, p)
        end
        if n_tot > 0
            t = min(n_tot, floor(Int, rand_vals[b] * n_tot) + 1)
            for r in 1:R
                p = (r - 1) * B + b
                start = _column_start(offsets, p)
                n_p = Int(offsets[p]) - start
                if t <= n_p
                    addrs_m[p] = addrs_m_all[t, p]
                    break
                end
                t -= n_p
            end
        end
    end
end


"""
    metropolis_state_proposal!(addrs_m, addrs_m_all, offsets, rand_vals)

Propose for every parent `b` one of its valid off-diagonals in column `b` of
`addrs_m_all`, uniformly at random. A parent without off-diagonals leaves `addrs_m[b]`
unchanged (it is rejected later by a zero count ratio).

# Variables
* `addrs_m`: (B,) device vector, receives the proposed address of each parent.
* `addrs_m_all`: (K, B) off-diagonal addresses; column `b` belongs to parent `b`.
* `offsets`: device vector of length `B`, cumulative number of valid off-diagonals per
    parent. Parent `b` owns stream positions `_column_start(offsets, b) + 1 : offsets[b]`.
* `rand_vals`: (B,) device buffer, refilled with uniform random numbers in `[0, 1)`.
"""
function metropolis_state_proposal!(addrs_m, addrs_m_all, offsets, rand_vals)
    Random.rand!(rand_vals)                     # in place, on the device
    backend = KernelAbstractions.get_backend(rand_vals)
    _metropolis_proposal_kernel!(backend)(addrs_m, addrs_m_all, offsets, rand_vals;
                                          ndrange = length(addrs_m))
    return nothing
end

@kernel function _metropolis_proposal_kernel!(addrs_m, @Const(addrs_m_all), @Const(offsets),
                                              @Const(rand_vals))
    b = @index(Global, Linear)
    start = _column_start(offsets, b)
    n = Int(offsets[b]) - start                     # valid off-diagonals of parent b
    if n > 0
        k = min(n, floor(Int, rand_vals[b] * n) + 1)    # uniform row 1..n
        addrs_m[b] = addrs_m_all[k, b]
    end
end

"""
    metropolis_count_ratio!(ratio, addrs_m, offsets, hamiltonian, mask)

Write `N_n / N_m` into `ratio[b]`: the number of valid off-diagonals of parent `b`
(from `offsets`) over that of its proposal `addrs_m[b]`. Needed for detailed balance
with uniform proposals. Parents without off-diagonals get `0` (always rejected).
"""
function metropolis_count_ratio!(ratio, addrs_m, offsets, hamiltonian, mask)
    backend = KernelAbstractions.get_backend(ratio)
    _metropolis_count_ratio_kernel!(backend)(ratio, addrs_m, offsets, hamiltonian, mask;
                                             ndrange = length(addrs_m))
    return nothing
end

@kernel function _metropolis_count_ratio_kernel!(ratio, @Const(addrs_m), @Const(offsets),
                                                 hamiltonian, mask)
    b = @index(Global, Linear)
    Nn = Int(offsets[b]) - _column_start(offsets, b)
    Nm = 0
    for (a2, v) in offdiagonals(hamiltonian * addrs_m[b])
        if !iszero(v) && !_skip_truncated(a2, mask)
            Nm += 1
        end
    end
    ratio[b] = (Nn > 0 && Nm > 0) ? Float32(Nn) / Float32(Nm) : 0f0
end

"""
    update_addresses!(rep, addrs_n, addrs_m, accepted) -> addrs_n

Move accepted walkers to their proposed tuple. `addrs_m` (R·B) holds the full
new tuple of every walker (unchosen replicas are copies of `addrs_n`), so walker b
takes all R columns (r-1)·B + b from `addrs_m` if `accepted[b]`, or keeps all of
them otherwise. `accepted` is (B,), one decision per walker.
"""
function update_addresses!(ansatz, addrs_n, addrs_m, accepted)
    R, B = ansatz.R, ansatz.B
    An = reshape(addrs_n, B, R)                # An[b, r] = addrs_n[(r-1)·B + b], shares memory
    Am = reshape(addrs_m, B, R)
    An .= ifelse.(accepted, Am, An)            # accepted (B,) broadcasts over the R replicas
    return addrs_n
end

"""
    get_ctmc_weights!(ansatz, weights, ρ, offsets, addrs, addrs_m_all, mask) -> weights

CTMC holding-time weights for the energy,

    ◆ CHANGED:  w_b ∝ |det Â_b| / Γ̃_b,   Γ̃_b = Σ_g |ρ̃_g|  (all R segments, collisions excluded),

which equals 1/Γ_b with the true ratios, but det is only multiplied, never divided:
at a node w_b → 0 smoothly instead of the walker becoming dead. Without replicas
|det| = 1 and this is the usual 1/Γ_b. Walkers with Γ̃_b = 0 / NaN / Inf (dead) are
added to `mask`; all masked walkers get weight 0. Normalized to Σ_b w_b = 1.
"""
function get_ctmc_weights!(ansatz, weights, ρ, offsets, addrs, addrs_m_all, mask)
    R, B = ansatz.R, ansatz.B
    logdet, _ = _det_args(ansatz.replicas)                                    # ◆ NEW
    backend = KernelAbstractions.get_backend(weights)
    _ctmc_rates_kernel!(backend)(weights, mask, ρ, offsets, addrs, addrs_m_all, logdet, B, R;
                                 ndrange = B)                                  # ◆ CHANGED
    # ◆ REMOVED: weights .= inv.(weights)  (the kernel writes the weights directly)
    mask_weights!(weights, mask)                    # masked → 0, then normalized
    isfinite(sum(weights)) || error("CTMC: no usable walker (all masked, dead or w = 0)")
    return weights
end

# ◆ CHANGED: writes the (unnormalized) weight |det Â_b| / Γ̃_b instead of the rate Γ_b
@kernel function _ctmc_rates_kernel!(w, mask, @Const(ρ), @Const(offsets),
                                     @Const(addrs_n), @Const(addrs_m_all), logdet, B, R)
    b = @index(Global, Linear)
    T = eltype(w)
    tot = zero(T)
    for r in 1:R
        p = (r - 1) * B + b
        start = _column_start(offsets, p)
        for g in (start + 1):Int(offsets[p])
            tot += _move_rate(ρ, g, g - start, p, b, r, addrs_n, addrs_m_all, B, R)
        end
    end

    if isfinite(tot) && tot > zero(T)
        w[b] = _abs_det(logdet, b, T) / tot         # ◆ NEW: |det Â_b| / Γ̃_b (1/Γ without replicas)
    else                                            # dead → masked, escapes in the proposal
        w[b] = zero(T)
        mask[b] = true
    end
end

"""
    grad_weights!(weights_grad, weights, grad_mask) -> weights_grad          ◆ NEW

Weights for the gradient / minSR: the energy weights with the gradient mask applied on
top, renormalized to Σ = 1. Used with and without replicas.
"""
function grad_weights!(weights_grad, weights, grad_mask)
    weights_grad .= ifelse.(grad_mask, zero(eltype(weights_grad)), weights)
    s = sum(weights_grad)
    (isfinite(s) && s > 0) || error("CTMC: no usable walker for the gradient")
    weights_grad ./= s
    return weights_grad
end

# P1: rate of move g (row k of parent p = replica r of walker b).
# A move whose target equals the current address of another replica of the same walker
# gets rate 0: the exact value is |D(X')/D(X)| = 0, Float32 only gives ~ε·κ.
# For R = 1 (ground state) the loop is empty, so this is just abs(ρ[g]).
@inline function _move_rate(ρ, g, k, p, b, r, addrs_n, addrs_m_all, B, R)
    w = abs(ρ[g])
    isfinite(w) || return zero(w)          # NaN/Inf never enters Γ or the CDF
    a = addrs_m_all[k, p]
    for r2 in 1:R
        r2 == r && continue
        a == addrs_n[(r2 - 1) * B + b] && return zero(w)
    end
    return w
end

"""
    mask_weights!(weights, mask) -> weights

Set the weights of masked walkers (outliers) to zero and renormalize to Σ w = 1,
so they drop out of the energy, the variance, the energy matrix and the minSR step.
"""
function mask_weights!(weights, mask)
    weights .= ifelse.(mask, zero(eltype(weights)), weights)
    weights ./= sum(weights)
    return weights
end

"""
    collect_offdiagonals!(addrs_buf, hmn_buf, diag, offsets, hamiltonian, addrs_n, mask)

Collect, on the device, the diagonal element and all valid off-diagonal connections of
every address in `addrs_n`.

Column `b` of `addrs_buf.data` and `hmn_buf.data` receives the off-diagonal addresses and
offdiagonal matrix elements of parent `b`; `diag[b]` its diagonal element; `offsets` the 
cumulative sum of number of offdiagonals. Off-diagonals with a zero matrix element, and 
(if `mask !== nothing`) those violating the truncation, are skipped.

If any parent has more off-diagonals than the current number of rows `K` (in `addrs_buf` or
`hmn_buf`), both row buffers are grown to fit the largest count and the collection is repeated, 
so no connection is ever lost. The grown size is kept for later calls.

# Variables
* `addrs_buf`: [`GPUGrowRowBuffer`](@ref) of addresses, `(K, B)`.
* `hmn_buf`: [`GPUGrowRowBuffer`](@ref) of Float32 matrix elements, `(K, B)`.
* `diag`: (B,) receives the diagonal elements.
* `offsets`: (B,) Int32 device vector, receives `cumsum(num_offdiagonals)`.
* `hamiltonian`: Rimu Hamiltonian; has to be Float32/isbits compatible.
* `addrs_n`: (B,) vector of the current addresses.
* `mask`: truncation mask on the device, or `nothing` for no truncation. See also 
    [`TruncationBuffer`](@ref).
"""
function collect_offdiagonals!(addrs_buf::GPUGrowRowBuffer, hmn_buf::GPUGrowRowBuffer,
                               diag, offsets, hamiltonian, addrs_n, mask)
    B = length(addrs_n)
    B == 0 && return nothing
    backend = KernelAbstractions.get_backend(diag)

    while true
        addrs_offdiag = addrs_buf.data          # (K, B)
        hmn = hmn_buf.data                      # (K, B)
        _collect_offdiagonals_kernel!(backend)(addrs_offdiag, hmn, diag, offsets,
                                               hamiltonian, addrs_n, mask; ndrange = B)

        kmax = Int(maximum(offsets))                    # largest true count
        kmax <= size(addrs_offdiag, 1) && break         # everything fitted

        ensure_capacity!(addrs_buf, kmax)               # grow K for both, then repeat
        ensure_capacity!(hmn_buf, kmax)
    end

    cumsum!(offsets, offsets)                          # cumulative offsets, on the device
    return nothing
end

# one thread per parent b: iterates the column H * addrs_n[b]
@kernel function _collect_offdiagonals_kernel!(addrs_offdiag, hmn, diag, counts,
                                               hamiltonian, @Const(addrs_n), mask)
    b = @index(Global, Linear)              # parent
    K = size(addrs_offdiag, 1)                    # rows available per parent
    addr = addrs_n[b]
    k = 0                                   # valid off-diagonals found

    col = hamiltonian * addr
    diag[b] = diagonal_element(col)

    for (a2, v) in offdiagonals(col)
        if !iszero(v) && !_skip_truncated(a2, mask)
            k += 1
            if k <= K                       # write only what fits array
                addrs_offdiag[k, b] = a2
                hmn[k, b] = v
            end
        end
    end

    counts[b] = Int32(k)            # always the true count
end

# truncation switch resolved by dispatch: with `nothing`
@inline _skip_truncated(addr, ::Nothing) = false
@inline _skip_truncated(addr, mask) = violates_truncation(onr(addr), mask)

