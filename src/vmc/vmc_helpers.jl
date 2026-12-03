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
device of `ansatz.model` (CPU or GPU), except `accepted` and the host scratch `median_cpu`.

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
    ratio_buf::GCR                  # (n,)    ρ_g = amplitude(X'_g) / amplitude(X_b), stream order

    # --- per walker: B ---------------------------------------------------------
    E_locs::BAF                     # (B,)    local energies (also rand_vals in CTMC)
    accepted::BAB                   # (B,)    acceptance decision per walker
    clipped::BAB                    # (B,)    mask for clipped configs from E_locs
    median_cpu::Vector{Float32}     # (B,)    host scratch for the E_loc median
    weights::BAF                    # (B,)    sampler weights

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
    median_cpu = Vector{Float32}(undef, B)
    weights = KernelAbstractions.zeros(backend, T, B)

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
                ratio_buf, E_locs, accepted, clipped, median_cpu, weights, start, 1, E_mean, variance)
end

Base.show(io::IO, ::MIME"text/plain", ::VMCBuffer) = print(io, "VMCBuffer")

"""
    offdiag_ratios!(rep, ratio_buf, n_logψ, n_sign, m_logψ, m_sign, offsets, total) -> ρ

Amplitude ratio of every off-diagonal to its walker, in stream order (total,):

* without replicas: ρ_g = sign ψ(x'_g) · sign ψ(x_p) · exp(log|ψ(x'_g)| − log|ψ(x_p)|)
* with replicas:    ρ_g = D(X_{r←x'_g}) / D(X_b) = Σ_j Ψ_b^{-1}[r, j] ψ_j(x'_g)

Singular walkers have a zero inverse, so all their ratios are 0. With replicas,
[`build_Ψ_inv!`](@ref) must run first.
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
    _kernel_ratio_replicas!(backend)(ρ, rep.Ψn_inv, m_logψ, m_sign, offsets, rep.B;
                                     ndrange = rep.R * rep.B)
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

# one thread per parent p = replica r of walker b: (Ψ_b^{-1} u_g)_r
@kernel function _kernel_ratio_replicas!(ρ, @Const(Ψn_inv), @Const(m_logψ), m_sign,
                                         @Const(offsets), B)
    p = @index(Global, Linear)
    J = size(Ψn_inv, 2)                        # Ψn_inv is (R, J, B)
    T = eltype(ρ)
    r = (p - 1) ÷ B + 1
    b = (p - 1) % B + 1
    for g in (_column_start(offsets, p) + 1):Int(offsets[p])
        total = zero(T)
        for j in 1:J
            total += Ψn_inv[r, j, b] * _sign_at(m_sign, j, g) *
                     exp(clamp(m_logψ[j, g], T(-80), T(80)))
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
A walker with Σ|ρ| = 0 keeps its tuple; [`get_ctmc_weights!`](@ref) reports it.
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
    end
end

# @kernel function _ctmc_proposal_kernel!(addrs_m, @Const(addrs_n), @Const(addrs_m_all),
#                                         @Const(offsets), @Const(ρ), @Const(rand_vals), B, R)
#     b = @index(Global, Linear)
#     T = eltype(ρ)
#
#     # 0) unchosen replicas stay as old address
#     for r in 1:R
#         p = (r - 1) * B + b
#         addrs_m[p] = addrs_n[p]
#     end
#
#     # 1) total rate Γ_b = Σ |ρ_g| over the R segments of walker b
#     tot = zero(T)
#     for r in 1:R
#         p = (r - 1) * B + b
#         for g in (_column_start(offsets, p) + 1):Int(offsets[p])
#             tot += abs(ρ[g])
#         end
#     end
#
#     if tot > zero(T)                           # at least one possible move (false for NaN)
#         # 2) inverse CDF across the R segments
#         target = rand_vals[b] * tot
#         cumul  = zero(T)
#         found  = false
#         p_sel  = 0
#         k_sel  = 0
#         for r in 1:R
#             p = (r - 1) * B + b
#             start = _column_start(offsets, p)
#             for g in (start + 1):Int(offsets[p])
#                 w = abs(ρ[g])
#                 w > zero(T) || continue        # skip zero-rate moves (collisions)
#                 p_sel = p
#                 k_sel = g - start              # last positive = rounding fallback
#                 cumul += w
#                 if cumul >= target
#                     found = true
#                     break                      # exits g-loop
#                 end
#             end
#             found && break                     # exits r-loop
#         end
#         addrs_m[p_sel] = addrs_m_all[k_sel, p_sel]   # replace only the chosen replica
#     end
# end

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
    get_ctmc_weights!(ansatz, weights, ρ, offsets) -> weights

CTMC holding-time weights per walker,

```math
w_b \\propto \\frac{1}{\\Gamma_b}, \\qquad \\Gamma_b = \\sum_g |\\rho_g| ,
```

summed over all R replica segments of walker b, normalized to `Σ_b w_b = 1`.
`weights` (B,) first holds Γ_b, then the weights.

## Note
Γ_b = 0 (no possible move, or a singular walker) or NaN raises an error.
"""
# function get_ctmc_weights!(ansatz, weights, ρ, offsets, addrs)
#     R, B = ansatz.R, ansatz.B
#     backend = KernelAbstractions.get_backend(weights)
#     _ctmc_rates_kernel!(backend)(weights, ρ, offsets, B, R; ndrange = B)

function get_ctmc_weights!(ansatz, weights, ρ, offsets, addrs, addrs_m_all, mask)   # P1: + addrs_m_all
    R, B = ansatz.R, ansatz.B
    backend = KernelAbstractions.get_backend(weights)
    _ctmc_rates_kernel!(backend)(weights, mask, ρ, offsets, addrs, addrs_m_all, B, R; ndrange = B)  # P1

    # Γmin = minimum(weights)
    # (isfinite(Γmin) && Γmin > 0) ||
    #     error("CTMC: a walker has Γ_tot = 0 (no possible move, or singular Ψ) or NaN rates; " *
    #           "check truncation mask / initial replicas")
    weights .= inv.(weights)          # dead walkers become Inf / NaN here ...
    mask_weights!(weights, mask)      # ... and are set to 0 here, then normalized

    if !isfinite(sum(weights))        # every walker masked: nothing to normalize
        error("CTMC: no usable walker (all masked or dead)")
    end

    return weights
end

# @kernel function _ctmc_rates_kernel!(Γ, @Const(ρ), @Const(offsets), B, R)
#     b = @index(Global, Linear)
#     T = eltype(ρ)
#     tot = zero(T)
#     for r in 1:R
#         p = (r - 1) * B + b
#         for g in (_column_start(offsets, p) + 1):Int(offsets[p])
#             tot += abs(ρ[g])
#         end
#     end
#     Γ[b] = tot
# end

@kernel function _ctmc_rates_kernel!(Γ, mask, @Const(ρ), @Const(offsets),
                                     @Const(addrs_n), @Const(addrs_m_all), B, R)   # P1: + addresses
    b = @index(Global, Linear)
    T = eltype(Γ)
    tot = zero(T)
    for r in 1:R
        p = (r - 1) * B + b
        start = _column_start(offsets, p)                                         # P1: needed for k
        for g in (start + 1):Int(offsets[p])
            tot += _move_rate(ρ, g, g - start, p, b, r, addrs_n, addrs_m_all, B, R)  # P1
        end
    end
    Γ[b] = tot

    # P8: a walker with no usable move (Γ = 0, NaN or Inf) is dead → mask it
    healthy = isfinite(tot) && (tot > zero(T))
    if !healthy
        mask[b] = true
    end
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

