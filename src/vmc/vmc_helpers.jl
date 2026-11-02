# using Rimu
# using NNlib
# using Statistics
# using StatsBase
# using KernelAbstractions

# ---------------------------------------------------------------------------
# Metropolis Monte Carlo sampler (works for both single/batch inputs)
# inspiration: https://arxiv.org/pdf/2402.11014
# ---------------------------------------------------------------------------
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
                         BAI<:AbstractArray{Int32}, BAF<:AbstractArray{Float32},
                         BAB<:AbstractVector{Bool}}
    # --- per parent (NN column): P=R*B -----------------------------------------
    addrs_m::VA                     # (P,)    proposed addresses (full tuple per walker)
    addrs_offdiag_buf::GRA          # (K, P)  off-diagonal addresses
    vals_offdiag_buf::GC            # (out_dim, n) network outputs of the off-diagonals
    ham_offdiag_buf::GRF            # (K, P)  off-diagonal matrix elements
    ham_diag::BAF                   # (P,)    diagonal elements H_nn
    offsets::BAI                    # (P,)    cumulative number of off-diagonals

    # --- per walker: B ---------------------------------------------------------
    E_locs::BAF                     # (B,)    local energies (also rand_vals in CTMC)
    accepted::BAB                   # (B,)    acceptance decision per walker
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

    ham_diag = KernelAbstractions.zeros(backend, T, P)
    offsets = KernelAbstractions.zeros(backend, Int32, P)

    # --- per walker ------------------------------------------------------------
    E_locs = KernelAbstractions.zeros(backend, T, B)
    accepted = KernelAbstractions.zeros(backend, Bool, B)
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

    return VMCBuffer{A,VA,GRA,GRF,GC,BAI,BAF,BAB}(
                addrs_m, addrs_offdiag_buf, vals_offdiag_buf, ham_offdiag_buf, ham_diag, offsets,
                E_locs, accepted, median_cpu, weights, start, 1, E_mean, variance)
end

Base.show(io::IO, ::MIME"text/plain", ::VMCBuffer) = print(io, "VMCBuffer")

"""
    ctmc_state_proposal!(addrs_m, addrs_m_all, offsets, distro, rand_vals)

This function proposes a new address for every spawning address in a CTMC sampler
step. From each spawning address `b` all valid off-diagonal connections are collected
in column `b` of `addrs_m_all`; the new address is drawn among them with probability
proportional to `exp(distro)`, by inverse-CDF sampling. The chosen address is written
directly into `addrs_m[b]` on the device.

For numerical stability the maximum of `distro` over each parent's off-diagonals is
subtracted before exponentiating, so every term is `≤ 1` and the largest is exactly `1`.

# Variables
* `addrs_m`: (B,) device vector, receives the proposed address of each parent.
* `addrs_m_all`: (K, B) off-diagonal addresses; column `b` belongs to parent `b`.
* `offsets`: device vector of length `B`, cumulative number of valid off-diagonals per
    parent. Parent `b` owns stream positions `_column_start(offsets, b) + 1 : offsets[b]`.
* `distro`: log-weights of all valid off-diagonals, packed in stream order (length
    `last(offsets)`). For example `logψ` of the off-diagonals for ψ-weighted proposals,
    or zeros for uniform proposals.
* `rand_vals`: (B,) device buffer, refilled with uniform random numbers in `[0, 1)`.

## Note
A parent without off-diagonals leaves `addrs_m[b]` unchanged.
"""

"""
    ctmc_state_proposal!(rep, addrs_m, addrs_n, addrs_m_all, offsets, m_logD, rand_vals)

Per walker b: sample one move X_b → X' over all R replica segments with
probability ∝ |D(X')|, and write the full new tuple into `addrs_m` (R·B).
`n_logD` is not needed: it is the same for all moves of a walker and cancels.
`rand_vals` (B,) is overwritten with uniforms (E_locs can be reused).
"""
function ctmc_state_proposal!(ansatz, addrs_m, addrs_n, addrs_m_all, offsets, m_logD, rand_vals)
    R, B = ansatz.R, ansatz.B
    Random.rand!(rand_vals)     # (B,) one uniform per walker
    backend = KernelAbstractions.get_backend(rand_vals)
    _ctmc_proposal_kernel!(backend)(addrs_m, addrs_n, addrs_m_all, offsets,
                                    m_logD, rand_vals, B, R; ndrange = B)
    return addrs_m
end

@kernel function _ctmc_proposal_kernel!(addrs_m, @Const(addrs_n), @Const(addrs_m_all),
                                        @Const(offsets), @Const(m_logD),
                                        @Const(rand_vals), B, R)
    b = @index(Global, Linear)
    T = eltype(m_logD)

    # 0) unchosen replicas stay as old address
    for r in 1:R
        p = (r - 1) * B + b
        addrs_m[p] = addrs_n[p]
    end

    # 1) maximum of m_logD over the R segments of walker b
    mx = T(-Inf)
    for r in 1:R
        p = (r - 1) * B + b
        for g in (_column_start(offsets, p) + 1):Int(offsets[p])
            mx = max(mx, m_logD[g])
        end
    end

    if mx > T(-Inf)         # at least one non-singular move
        # 2) stabilized total: every term ≤ 1  (-Inf → 0)
        tot = zero(T)
        for r in 1:R
            p = (r - 1) * B + b
            for g in (_column_start(offsets, p) + 1):Int(offsets[p])
                tot += exp(m_logD[g] - mx)
            end
        end

        # 3) inverse CDF across the R segments
        target = rand_vals[b] * tot
        cumul  = zero(T)
        found  = false
        p_sel  = 0
        k_sel  = 0
        for r in 1:R
            p = (r - 1) * B + b
            start = _column_start(offsets, p)
            for g in (start + 1):Int(offsets[p])
                w = exp(m_logD[g] - mx)
                w > zero(T) || continue                    # skip singular (−Inf) moves
                p_sel = p
                k_sel = g - start                          # last positive = rounding fallback
                cumul += w
                if cumul >= target
                    found = true
                    break                                  # exits g-loop
                end
            end
            found && break                                 # exits r-loop
        end
        addrs_m[p_sel] = addrs_m_all[k_sel, p_sel]         # replace only the chosen replica
    end                                                    # else: stuck walker, tuple unchanged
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
    get_ctmc_weights!(weights, log_distro, offsets, log_psi) -> weights

This function calculates the normalised CTMC holding-time weights of the batch,

```math
w_b = \\frac{|\\psi(n_b)|}{\\sum_m |\\text{exp(log_distro)}(m_b)|}
```

where the sum runs over the valid off-diagonals `m` of parent `b`, and `log_distro` holds
`log_psi_m`, the same as used in [`ctmc_state_proposal!`](@ref).

# Variables
* `weights`: (B,) device vector, receives the normalised weights (`Σ_b w_b = 1`).
* `distro`: log amplitudes of all valid off-diagonals, packed in stream order
    (length `last(offsets)`), same as in [`ctmc_state_proposal!`](@ref).
* `offsets`: device vector of length `B`, cumulative number of valid off-diagonals per
    parent. Parent `b` owns stream positions `_column_start(offsets, b) + 1 : offsets[b]`.
* `log_psi`: (B,) log amplitudes of the current samples, see [`log_psi!`](@ref).

## Note
A parent without off-diagonals gets weight `0`.
"""

"""
    get_ctmc_weights!(rep, weights, m_logD, offsets, n_logD) -> weights

CTMC weights per walker, w_b ∝ 1 / Γ_tot(X_b), with
Γ_tot(X_b) = Σ_{X'} |D(X')| / |D(X_b)| summed over all R replica segments.
Normalized to Σ w_b = 1. `weights` (B,) first holds log w_b, then the weights.
"""
function get_ctmc_weights!(ansatz, weights, m_logD, offsets, n_logD)
    R, B = ansatz.R, ansatz.B
    backend = KernelAbstractions.get_backend(weights)
    _ctmc_logweights_kernel!(backend)(weights, m_logD, offsets, n_logD, B, R; ndrange = B)

    lmax = maximum(weights)                     # largest log weight
    isfinite(lmax) || error("CTMC: a walker has no possible move (Γ_tot = 0) " *
                            "or all walkers are singular; check truncation mask / replicas")
    weights .= exp.(weights .- lmax)            # max weight = 1
    weights ./= sum(weights)
    return weights
end

@kernel function _ctmc_logweights_kernel!(weights, @Const(m_logD), @Const(offsets),
                                          @Const(n_logD), B, R)
    b = @index(Global, Linear)
    T = eltype(m_logD)

    mx = T(-Inf)
    for r in 1:R
        p = (r - 1) * B + b
        for g in (_column_start(offsets, p) + 1):Int(offsets[p])
            mx = max(mx, m_logD[g])
        end
    end

    if mx > T(-Inf)
        tot = zero(T)
        for r in 1:R
            p = (r - 1) * B + b
            for g in (_column_start(offsets, p) + 1):Int(offsets[p])
                tot += exp(m_logD[g] - mx)
            end
        end
        weights[b] = n_logD[b] - (mx + log(tot))
    else
        weights[b] = T(Inf)         # stuck (tot = 0) → caught by isfinite
    end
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

