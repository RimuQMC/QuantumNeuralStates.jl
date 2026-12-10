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
    _sgn(s, i)

Return the sign of entry `i` for the ground state (one amplitude per column).

* `s::AbstractArray`: per-entry signs, returns `s[i]`.
* `s::Number`: a single sign for all entries (e.g. real, positive ansatz without
  sign output), returned unchanged.

Single-index counterpart of [`_sign_at`](@ref).
"""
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
    grad_mask::BAB                  # (B,)    gradient mask (⊇ clipped after the step)
    median_cpu::Vector{Float32}     # (B,)    host scratch for the E_loc median
    weights::BAF                    # (B,)    sampler weights
    weights_grad::BAF               # (B,)    weights for the gradient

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
    grad_mask = KernelAbstractions.zeros(backend, Bool, B)      
    median_cpu = Vector{Float32}(undef, B)
    weights = KernelAbstractions.zeros(backend, T, B)
    weights_grad = KernelAbstractions.zeros(backend, T, B)  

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
                ratio_buf, E_locs, accepted, clipped, grad_mask, median_cpu,    
                weights, weights_grad, start, 1, E_mean, variance)          
end

Base.show(io::IO, ::MIME"text/plain", ::VMCBuffer) = print(io, "VMCBuffer")

"""
    offdiag_ratios!(rep, ratio_buf, n_logψ, n_sign, m_logψ, m_sign, offsets, total) -> ρ

Amplitude ratios of every off-diagonal, in stream order `(total,)`.

Without replicas (`rep::Nothing`), the true ratio:

```math
\\rho_g = \\frac{\\psi(x'_g)}{\\psi(x_p)} .
```

With replicas, the unnormalized ratio for spawn ``x'_g`` of replica ``r`` of walker ``b``:

```math
\\tilde\\rho_g = \\sum_j (\\operatorname{adj}\\hat\\Psi_b)_{rj}\\,\\hat u_j
             = \\det\\hat\\Psi_b \\; \\frac{D(X_{r\\leftarrow x'_g})}{D(X_b)},
\\qquad
\\hat u_j = \\operatorname{sign}\\psi_j(x'_g)\\; e^{\\ell_j(x'_g) - \\beta_p - \\gamma_{jb}} ,
```

where the spawn uses the shifts ``\\beta_p``, ``\\gamma_{jb}`` of its parent.

``\\tilde\\rho`` is the true ratio times the per-walker constant ``\\det\\hat\\Psi_b``, so it
is never divided by the determinant and stays finite at nodes. Proposal probabilities
and the (multiplicative) meanfield factor are unaffected; the local energy multiplies
by ``1/\\det\\hat\\Psi_b``, the CTMC weights by ``|\\det\\hat\\Psi_b|``. Invalid walkers
have ``\\operatorname{adj} = 0``, so all their ratios are 0 and they are dead.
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
    _kernel_ratio_replicas!(backend)(ρ, rep.Ψn_adj, rep.logβ, rep.logγ, m_logψ, m_sign, 
                                     offsets, rep.B; ndrange = rep.R * rep.B)
    return view(ρ, 1:total)
end

"""
    _kernel_ratio_single!(ρ, n_logψ, n_sign, m_logψ, m_sign, offsets)

Ground state (no replicas), one thread per parent `p`. Writes the true ratio of every
off-diagonal of `p`,

    ρ_g = sign ψ(x'_g) · sign ψ(x_p) · exp(log|ψ(x'_g)| − log|ψ(x_p)|),

into stream positions `_column_start(offsets, p) + 1 : offsets[p]`.
"""
@kernel function _kernel_ratio_single!(ρ, @Const(n_logψ), n_sign, @Const(m_logψ), m_sign,
                                       @Const(offsets))
    p = @index(Global, Linear)
    T = eltype(ρ)
    for g in (_column_start(offsets, p) + 1):Int(offsets[p])
        ρ[g] = _sgn(m_sign, g) * _sgn(n_sign, p) *
               exp(clamp(m_logψ[g] - n_logψ[p], T(-80), T(60)))
    end
end

"""
    _kernel_ratio_replicas!(ρ, adj, logβ, logγ, m_logψ, m_sign, offsets, B)

With replicas, one thread per parent `p = (r-1)·B + b`. Writes the unnormalized ratio
of every spawn `x'_g` of `p`, ρ̃_g = Σ_j adj(Â_b)[r, j] · û_j, with the new column
û_j = sign ψ_j(x'_g) · exp(log|ψ_j(x'_g)| − β_p − γ_{j,b}) scaled by the parent's
shifts. ρ̃_g = det Â_b · ρ_g; see [`offdiag_ratios!`](@ref).
"""
@kernel function _kernel_ratio_replicas!(ρ, @Const(adj), @Const(logβ), @Const(logγ),
                                         @Const(m_logψ), m_sign, @Const(offsets), B)
    p = @index(Global, Linear)
    J = size(adj, 2)                           # adj is (R, J, B)
    T = eltype(ρ)
    r = (p - 1) ÷ B + 1
    b = (p - 1) % B + 1
    β = logβ[p]                         
    for g in (_column_start(offsets, p) + 1):Int(offsets[p])
        total = zero(T)
        for j in 1:J
            total += adj[r, j, b] * _sign_at(m_sign, j, g) *
                     exp(clamp(m_logψ[j, g] - β - logγ[j, b], T(-80), T(60)))
        end
        ρ[g] = total
    end
end

"""
    ctmc_state_proposal!(ansatz, addrs_m, addrs_n, addrs_m_all, offsets, ρ, rand_vals)

Per walker b: choose one move over all R replica segments with probability
|ρ_g| / Σ_g |ρ_g| (inverse CDF), and write the full new tuple into `addrs_m` (R·B).
Unchosen replicas are copies of `addrs_n`. Without replicas (R = 1) this is the
ordinary CTMC proposal ∝ |ψ(x')/ψ(x)|. The work is done by
[`_ctmc_proposal_kernel!`](@ref), one thread per walker.

# Variables
* `addrs_m`: (R·B,) receives the proposed tuple of every walker.
* `addrs_n`: (R·B,) current addresses.
* `addrs_m_all`: (K, R·B) off-diagonal addresses; column p belongs to parent p.
* `offsets`: (R·B,) cumulative number of valid off-diagonals per parent.
* `ρ`: (total,) amplitude ratios (unnormalized ρ̃ with replicas; the proposal is
  invariant to the per-walker factor), see [`offdiag_ratios!`](@ref).
* `rand_vals`: (B,) overwritten with uniforms (E_locs can be reused).

## Note
* A dead walker (Σ|ρ| = 0: no possible move, rank ≤ J−2 or invalid) escapes with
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

"""
    _ctmc_proposal_kernel!(addrs_m, addrs_n, addrs_m_all, offsets, ρ, rand_vals, B, R)

Kernel of [`ctmc_state_proposal!`](@ref), one thread per walker `b`. Copies the
current tuple into `addrs_m`, sums the move rates over all R replica segments
([`_move_rate`](@ref): |ρ_g|, zero for collisions with other replicas or non-finite
values), and selects one move by inverse CDF with `rand_vals[b]`; only the chosen
replica is replaced. If the total rate is zero (dead walker), the move is instead
drawn uniformly over all connections of all replicas.
"""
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
        start = _column_start(offsets, p)                                          
        for g in (start + 1):Int(offsets[p])
            tot += _move_rate(ρ, g, g - start, p, b, r, addrs_n, addrs_m_all, B, R) 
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
                w = _move_rate(ρ, g, g - start, p, b, r, addrs_n, addrs_m_all, B, R)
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
    else                                                # escape branch for dead walkers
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
    metropolis_state_proposal!(ansatz, addrs_m, addrs_n, addrs_m_all, offsets, rand_vals)

Per walker `b`: propose one connection uniformly among the valid off-diagonals of all
R replicas, ``q(X'|X) = 1/N(X)``, and write the full proposed tuple into `addrs_m`
(R·B); unchosen replicas are copies of `addrs_n`. A walker without any connection
keeps its tuple (rejected later by a zero count ratio). The work is done by
[`_metropolis_proposal_kernel!`](@ref), one thread per walker.

# Variables
* `addrs_m`: (R·B,) receives the proposed tuple of every walker.
* `addrs_n`: (R·B,) current addresses.
* `addrs_m_all`: (K, R·B) off-diagonal addresses; column `p` belongs to parent `p`.
* `offsets`: (R·B,) cumulative number of valid off-diagonals per parent.
* `rand_vals`: (B,) overwritten with uniforms in `[0, 1)`.
"""
function metropolis_state_proposal!(ansatz, addrs_m, addrs_n, addrs_m_all, offsets, rand_vals)
    R, B = ansatz.R, ansatz.B
    Random.rand!(rand_vals)
    backend = KernelAbstractions.get_backend(rand_vals)
    _metropolis_proposal_kernel!(backend)(addrs_m, addrs_n, addrs_m_all, offsets, rand_vals, B, R;
                                          ndrange = B)
    return addrs_m
end

"""
    _metropolis_proposal_kernel!(addrs_m, addrs_n, addrs_m_all, offsets, rand_vals, B, R)

Kernel of [`metropolis_state_proposal!`](@ref), one thread per walker `b`. Copies the
current tuple, counts all valid connections of the R replicas and replaces the replica
that owns the uniformly drawn connection `t = ⌊rand_vals[b] · N⌋ + 1`.
"""
@kernel function _metropolis_proposal_kernel!(addrs_m, @Const(addrs_n), @Const(addrs_m_all),
                                              @Const(offsets), @Const(rand_vals), B, R)
    b = @index(Global, Linear)
    n_tot = 0
    for r in 1:R
        p = (r - 1) * B + b
        addrs_m[p] = addrs_n[p]
        n_tot += Int(offsets[p]) - _column_start(offsets, p)
    end
    if n_tot > 0
        t = min(n_tot, floor(Int, rand_vals[b] * n_tot) + 1)
        for r in 1:R
            p = (r - 1) * B + b
            n_p = Int(offsets[p]) - _column_start(offsets, p)
            if t <= n_p
                addrs_m[p] = addrs_m_all[t, p]
                break
            end
            t -= n_p
        end
    end
end

# index of the parent column whose address differs between proposal and current tuple
# (0 if the walker did not propose a move)
@inline function _moved_parent(addrs_m, addrs_n, b, B, R)
    for r in 1:R
        p = (r - 1) * B + b
        addrs_m[p] == addrs_n[p] || return p
    end
    return 0
end

"""
    metropolis_count_ratio!(ratio, ansatz, addrs_m, addrs_n, offsets, hamiltonian, mask)

Write the Hastings factor ``N(X)/N(X')`` into `ratio[b]`, with
``N(X) = \\sum_r N(x_r)`` the number of valid connections of all replicas and
``N(X') = N(X) - N(x_r) + N(x')`` for the moved replica `r`. Walkers without a proposed
move get `0` (always rejected). The work is done by
[`_metropolis_count_ratio_kernel!`](@ref), one thread per walker.
"""
function metropolis_count_ratio!(ratio, ansatz, addrs_m, addrs_n, offsets, hamiltonian, mask)
    R, B = ansatz.R, ansatz.B
    backend = KernelAbstractions.get_backend(ratio)
    _metropolis_count_ratio_kernel!(backend)(ratio, addrs_m, addrs_n, offsets, hamiltonian, mask,
                                             B, R; ndrange = B)
    return ratio
end

"""
    _metropolis_count_ratio_kernel!(ratio, addrs_m, addrs_n, offsets, hamiltonian, mask, B, R)

Kernel of [`metropolis_count_ratio!`](@ref), one thread per walker `b`. ``N(X)`` comes
from `offsets`; ``N(x')`` of the moved replica is counted by iterating the off-diagonals
of `hamiltonian * x'` (non-zero, not truncated).
"""
@kernel function _metropolis_count_ratio_kernel!(ratio, @Const(addrs_m), @Const(addrs_n),
                                                 @Const(offsets), hamiltonian, mask, B, R)
    b = @index(Global, Linear)
    T = eltype(ratio)
    Nn = 0
    for r in 1:R
        p = (r - 1) * B + b
        Nn += Int(offsets[p]) - _column_start(offsets, p)
    end
    p = _moved_parent(addrs_m, addrs_n, b, B, R)
    if p == 0
        ratio[b] = zero(T)
    else
        N_old = Int(offsets[p]) - _column_start(offsets, p)     # N(x_r)
        N_new = 0                                               # N(x')
        for (a2, v) in offdiagonals(hamiltonian * addrs_m[p])
            if !iszero(v) && !_skip_truncated(a2, mask)
                N_new += 1
            end
        end
        Nm = Nn - N_old + N_new
        ratio[b] = (Nn > 0 && Nm > 0) ? T(Nn) / T(Nm) : zero(T)
    end
end

"""
    metropolis_amplitude_ratio!(ratio, ansatz, addrs_n, addrs_m, n_logψ, m_logψ, m_sign)

Write the squared amplitude ratio of the proposed move into `ratio[b]`,

```math
\\left|\\frac{D(X')}{D(X)}\\right|^2 \\left(\\frac{G(x')}{G(x_r)}\\right)^2 ,
```

with ``D = \\psi`` without replicas ([`_metropolis_ratio_single!`](@ref)) and
``D = \\det\\Psi`` with replicas ([`_metropolis_ratio_replicas!`](@ref)), and ``G`` the
mean-field factor (1 if absent). With replicas, [`build_adj!`](@ref) must have run on the
current walkers. Walkers without a proposed move get 0.
"""
metropolis_amplitude_ratio!(ratio, ansatz, addrs_n, addrs_m, n_logψ, m_logψ, m_sign) =
    _metropolis_amplitude_ratio!(ansatz.replicas, ratio, ansatz, addrs_n, addrs_m,
                                 n_logψ, m_logψ, m_sign)

_mf_args(ansatz) = ansatz.meanfield === nothing ? (nothing, nothing) :
                   (ansatz.meanfield.func, ansatz.meanfield.params)

function _metropolis_amplitude_ratio!(::Nothing, ratio, ansatz, addrs_n, addrs_m,
                                      n_logψ, m_logψ, m_sign)
    mf_func, params = _mf_args(ansatz)
    backend = KernelAbstractions.get_backend(ratio)
    _metropolis_ratio_single!(backend)(ratio, addrs_n, addrs_m, n_logψ, m_logψ, mf_func, params;
                                       ndrange = ansatz.B)
    return ratio
end

function _metropolis_amplitude_ratio!(rep::Replicas, ratio, ansatz, addrs_n, addrs_m,
                                      n_logψ, m_logψ, m_sign)
    mf_func, params = _mf_args(ansatz)
    backend = KernelAbstractions.get_backend(ratio)
    _metropolis_ratio_replicas!(backend)(ratio, rep.Ψn_adj, rep.logdet, rep.sgndet, rep.logβ,
                                         rep.logγ, addrs_n, addrs_m, m_logψ, m_sign,
                                         mf_func, params, rep.B, rep.R; ndrange = rep.B)
    return ratio
end

"""
    _metropolis_ratio_single!(ratio, addrs_n, addrs_m, n_logψ, m_logψ, mf_func, params)

Ground-state kernel of [`metropolis_amplitude_ratio!`](@ref), one thread per walker `b`:
``|\\psi(x')/\\psi(x)|^2 (G(x')/G(x))^2``, with the exponent clamped to `[-80, 80]`.
"""
@kernel function _metropolis_ratio_single!(ratio, @Const(addrs_n), @Const(addrs_m),
                                           @Const(n_logψ), @Const(m_logψ), mf_func, params)
    b = @index(Global, Linear)
    T = eltype(ratio)
    if addrs_m[b] == addrs_n[b]                     # no move proposed
        ratio[b] = zero(T)
    else
        f = _mf_factor(_mf_log(mf_func, params, addrs_m[b], T),
                       _mf_log(mf_func, params, addrs_n[b], T), T)
        ratio[b] = exp(clamp(2 * (m_logψ[b] - n_logψ[b]), T(-80), T(80))) * f * f
    end
end

"""
    _metropolis_ratio_replicas!(ratio, adj, logdet, sgndet, logβ, logγ, addrs_n, addrs_m,
                                m_logψ, m_sign, mf_func, params, B, R)

Replica kernel of [`metropolis_amplitude_ratio!`](@ref), one thread per walker `b`. For the
moved replica `r` (parent `p`), the new column ``\\hat u`` is scaled with the parent's shifts
and

```math
\\frac{D(X')}{D(X)} = \\frac{1}{\\det\\hat\\Psi_b}\\sum_j(\\operatorname{adj}\\hat\\Psi_b)_{rj}\\,\\hat u_j ,
\\qquad
\\hat u_j = \\operatorname{sign}\\psi_j(x')\\,e^{\\ell_j(x') - \\beta_p - \\gamma_{jb}} .
```

A collision with another replica gives 0. Invalid walkers (`sgndet = 0`) get `Inf`, so
they always accept and cannot get stuck.
"""
@kernel function _metropolis_ratio_replicas!(ratio, @Const(adj), @Const(logdet), @Const(sgndet),
                                             @Const(logβ), @Const(logγ), @Const(addrs_n),
                                             @Const(addrs_m), @Const(m_logψ), m_sign,
                                             mf_func, params, B, R)
    b = @index(Global, Linear)
    T = eltype(ratio)
    J = size(adj, 2)
    ratio[b] = zero(T)
    p = _moved_parent(addrs_m, addrs_n, b, B, R)
    if p != 0
        if sgndet[b] == zero(T)                     # invalid walker: escape
            ratio[b] = T(Inf)
        else
            r = (p - 1) ÷ B + 1
            a = addrs_m[p]
            collide = false
            for r2 in 1:R
                r2 == r && continue
                a == addrs_n[(r2 - 1) * B + b] && (collide = true)
            end
            if !collide
                β = logβ[p]
                ρ̃ = zero(T)
                for j in 1:J
                    ρ̃ += adj[r, j, b] * _sign_at(m_sign, j, p) *
                         exp(clamp(m_logψ[j, p] - β - logγ[j, b], T(-80), T(60)))
                end
                f = _mf_factor(_mf_log(mf_func, params, a, T),
                               _mf_log(mf_func, params, addrs_n[p], T), T)
                ratio[b] = abs2(ρ̃ * _inv_det(logdet, sgndet, b, T) * f)
            end
        end
    end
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

```math
w_b \\propto \\frac{|\\det\\hat\\Psi_b|}{\\tilde\\Gamma_b},
\\qquad
\\tilde\\Gamma_b = \\sum_g |\\tilde\\rho_g| ,
```

summed over all R segments of walker ``b`` (collisions excluded). This equals
``1/\\Gamma_b`` with the true ratios, but the determinant is only multiplied, never
divided: at a node ``w_b \\to 0`` smoothly instead of the walker becoming dead.
Without replicas ``|\\det| = 1`` and this is the usual ``1/\\Gamma_b``.

The unnormalized weights are computed by [`_ctmc_rates_kernel!`](@ref), one thread
per walker. Walkers with ``\\tilde\\Gamma_b = 0``, NaN or Inf (dead) are added to
`mask`; all masked walkers get weight 0 ([`mask_weights!`](@ref)), and the weights are
normalized to ``\\sum_b w_b = 1``.
"""
function get_ctmc_weights!(ansatz, weights, ρ, offsets, addrs, addrs_m_all, mask)
    R, B = ansatz.R, ansatz.B
    logdet, _ = _det_args(ansatz.replicas)                                  
    backend = KernelAbstractions.get_backend(weights)
    _ctmc_rates_kernel!(backend)(weights, mask, ρ, offsets, addrs, addrs_m_all, logdet, B, R;
                                 ndrange = B)                                  

    mask_weights!(weights, mask)                    # masked → 0, then normalized
    isfinite(sum(weights)) || error("CTMC: no usable walker (all masked, dead or w = 0)")
    return weights
end

"""
    _ctmc_rates_kernel!(w, mask, ρ, offsets, addrs_n, addrs_m_all, logdet, B, R)

Kernel of [`get_ctmc_weights!`](@ref), one thread per walker `b`. Sums the move rates
over all R replica segments of the walker,

```math
\\tilde\\Gamma_b = \\sum_{r=1}^{R} \\sum_{g \\in p(r,b)} \\mathrm{rate}_g ,
\\qquad p(r,b) = (r-1)B + b ,
```

with ``\\mathrm{rate}_g`` from [`_move_rate`](@ref) (``|\\tilde\\rho_g|``, zero for
collisions and non-finite values), and writes the unnormalized weight

```math
w_b = \\frac{|\\det\\hat\\Psi_b|}{\\tilde\\Gamma_b}
```

using [`_abs_det`](@ref) (``= 1`` without replicas). If ``\\tilde\\Gamma_b`` is zero
or non-finite, the walker is dead: ``w_b = 0`` and `mask[b] = true`.
"""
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
        w[b] = _abs_det(logdet, b, T) / tot         # |det Â_b| / Γ̃_b (1/Γ without replicas)
    else                                            # dead → masked, escapes in the proposal
        w[b] = zero(T)
        mask[b] = true
    end
end

"""
    grad_weights!(weights_grad, weights, grad_mask) -> weights_grad         

Weights for the gradient: the energy weights with the gradient mask applied on
top, renormalized to Σ = 1. Used with and without replicas.
"""
function grad_weights!(weights_grad, weights, grad_mask)
    weights_grad .= ifelse.(grad_mask, zero(eltype(weights_grad)), weights)
    s = sum(weights_grad)
    (isfinite(s) && s > 0) || error("CTMC: no usable walker for the gradient")
    weights_grad ./= s
    return weights_grad
end

"""
    _move_rate(ρ, g, k, p, b, r, addrs_n, addrs_m_all, B, R) -> rate

CTMC rate of move `g`, the `k`-th off-diagonal of parent `p = (r-1)·B + b`
(replica `r` of walker `b`), used by [`_ctmc_proposal_kernel!`](@ref) and
[`_ctmc_rates_kernel!`](@ref):

```math
\\mathrm{rate}_g =
\\begin{cases}
0 & \\text{if } \\tilde\\rho_g \\text{ is non-finite,} \\\\
0 & \\text{if } x'_g = x_{b,r'} \\text{ for some replica } r' \\neq r \\text{ (collision),} \\\\
|\\tilde\\rho_g| & \\text{otherwise.}
\\end{cases}
```

A collision makes two columns of ``\\Psi_b`` equal, so the exact value is
``D(X') = 0``; in floating point ``\\tilde\\rho_g`` would only be zero up to round-off,
hence it is set to 0 explicitly. Non-finite values never enter ``\\Gamma`` or the CDF.
For ``R = 1`` (ground state) the collision loop is empty and the rate is ``|\\rho_g|``.
"""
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

