# using KernelAbstractions
# using Statistics

"""
    calculate_local_energy!(ansatz, vmc_buf, ρ; eclamp=true)

This function calculates local energies in VMC from the amplitude ratios `ρ` of all
off-diagonals (see [`offdiag_ratios!`](@ref)). Without replicas the amplitude is the
wave-function `ψ` itself. With replicas it is `D(X) = det Ψ(X)` of the tuple
`X = (x_1, …, x_R)`, and the local energy is that of the total Hamiltonian
`H_tot = Σ_r H_r`, which acts on one replica at a time:

```math
E_{loc}(X) = \\sum_r \\Big[ H_{x_r x_r} + \\sum_{x'} H_{x_r x'}\\, \\rho_{x'} \\Big],
\\qquad
\\rho_{x'} = \\frac{D(X_{r \\leftarrow x'})}{D(X)} .
```

For replica `r`, all other replicas are fixed and only `x_r` is replaced by its
neighbours `x'`. Its expectation value is `E_0 + … + E_{J-1}` (the trace of the local
energy matrix). Without replicas (`R = 1`) this is the usual
`E_loc(n) = H_nn + Σ_m H_nm ψ(m)/ψ(n)`.

It utilise `vmc_buf` for all necessary intermediate variables for allocation-free
calculations.

All intermediate quantities live in `vmc_buf`, so the calculation is allocation-free.

# Arguments
* `ansatz`: wave-function ansatz, see [`NeuralAnsatz`](@ref).
* `vmc_buf`: buffer for VMC calculations, see [`VMCBuffer`](@ref).
* `ρ`: (total,) amplitude ratios of the off-diagonals, in stream order.

# Keyword Arguments
* `eclamp::Bool=true`: clip outlying local energies with
  [`elocs_clamping!`](@ref) after they are computed.

# Returns
`nothing`; the result is written to `vmc_buf.E_locs`.

## Note
Clipping counters node-like instabilities, where ``\\psi(n) \\approx 0`` makes
the ratio blow up. These occur not only at true nodes of the wave function but also
with a not-yet-trained neural network, whose output can resemble a node.
"""

"""
    calculate_local_energy!(ansatz, vmc_buf, ρ; eclamp=true)

(… your original description …)

◆ CHANGED: with replicas `ρ` holds the unnormalized ratios ρ̃ = det Â_b · ρ
(see [`offdiag_ratios!`](@ref)), so

    E_loc(X_b) = Σ_r H_{x_r x_r} + (1 / det Â_b) · Σ_r Σ_{x'} H_{x_r x'} ρ̃_{x'} .

Without replicas the factor is 1. Near a node 1/det is large and E_loc becomes an
outlier (clipped by [`elocs_clamping!`](@ref)); its CTMC weight ∝ |det| is small
anyway. Invalid walkers (sgndet = 0) get only the diagonal part.
"""

function calculate_local_energy!(ansatz, vmc_buf::VMCBuffer, ρ; eclamp::Bool=true)
    R, B = ansatz.R, ansatz.B

    ham_diag = vmc_buf.ham_diag                     # (R·B,)
    ham_offdiag = vmc_buf.ham_offdiag_buf.data      # (K, R·B)
    offsets = vmc_buf.offsets                       # (R·B,) cumulative
    E_locs = vmc_buf.E_locs                         # (B,)
    median_cpu = vmc_buf.median_cpu                 # (B,) copy of E_locs
    logdet, sgndet = _det_args(ansatz.replicas)     # ◆ NEW

    backend = KernelAbstractions.get_backend(E_locs)
    _local_energy_kernel!(backend)(E_locs, ham_diag, offsets, ham_offdiag, ρ,
                                   logdet, sgndet, B, R; ndrange = B)        # ◆ CHANGED

    eclamp && elocs_clamping!(E_locs, median_cpu, vmc_buf.clipped)
    return nothing
end

@kernel function _local_energy_kernel!(E_locs, @Const(ham_diag), @Const(offsets),
                                       @Const(ham_offdiag), @Const(ρ),
                                       logdet, sgndet, B, R)                 # ◆ CHANGED
    b = @index(Global, Linear)                      # walker
    T = eltype(E_locs)

    @inbounds begin
        diag_sum = zero(T)                          # ◆ CHANGED: diagonal / off-diagonal split
        off_sum = zero(T)
        for r in 1:R
            p = (r - 1) * B + b                     # replica r of walker b
            diag_sum += ham_diag[p]                 # H_{x_r x_r}
            start = _column_start(offsets, p)
            for g in (start + 1):Int(offsets[p])
                k = g - start
                off_sum += ham_offdiag[k, p] * ρ[g] # H_{x_r x'} · ρ̃_{x'}
            end
        end
        E_locs[b] = diag_sum + off_sum * _inv_det(logdet, sgndet, b, T)   # ◆ NEW: · 1/det
    end
    return nothing
end

"""
    elocs_clamping!(E_locs, median_cpu, mask; q = 0.99, n_q = 10) -> E_locs

Detect outliers of the local energies outside the window
`median ± n_q · Q_q(|E_loc − median|)`, where `Q_q` is the `q`-quantile of the
distances from the median. Outliers are marked in `mask` (true = outlier) and their
values are clamped to the window. Together with [`mask_weights!`](@ref), which sets
their weights to zero, they are removed from energies, variance, energy matrix and the
minSR step.

# Arguments
* `E_locs`: (B,) device vector of local energies, outliers clamped in place.
* `median_cpu`: (B,) host buffer; its contents are overwritten and reordered.
* `mask`: (B,) device Bool vector, receives the outlier mask.

# Keyword Arguments
* `q`: quantile that defines the spread (default `0.99`; use `0.95` for small batches).
* `n_q`: window width in units of that spread (default `10`).

# Note
`median!` and `quantile!` are not GPU-supported and run on the CPU copy, which is
faster than the GPU for arrays of this size. The mask is built on the device from the
unclamped values, since `median_cpu` is reordered.
"""
function elocs_clamping!(E_locs, median_cpu, mask; q::Float32 = 0.99f0, n_q::Float32 = 10f0)
    # P11 (1): non-finite local energies are ALWAYS masked, whatever happens below
    mask .= .!isfinite.(E_locs)

    # P11 (2): median / quantile over the finite values only.
    # Copy to the host, then move the finite values to the front of the buffer.
    copyto!(median_cpu, E_locs)
    n_finite = 0
    for i in eachindex(median_cpu)
        v = median_cpu[i]
        if isfinite(v)
            n_finite += 1
            median_cpu[n_finite] = v
        end
    end
    if n_finite == 0
        @warn "elocs_clamping!: all local energies are non-finite"
        return E_locs                         # all masked → get_ctmc_weights! stops the run
    end
    finite_vals = view(median_cpu, 1:n_finite)

    med = median!(finite_vals)
    finite_vals .= abs.(finite_vals .- med)   # distances from the median
    dq = Float32(quantile!(finite_vals, q))

    if isfinite(dq) && dq > 0f0
        width = n_q * dq
        mask .= mask .| (abs.(E_locs .- med) .> width)    # outliers, from the unclamped values
        E_locs .= clamp.(E_locs, med - width, med + width)
    else
        @warn "elocs_clamping!: q-quantile spread = $dq degenerate — skipping clipping " *
              "(non-finite values are still masked)"
    end

    # P11 (3): a masked NaN must not stay NaN: weight 0 times NaN is still NaN
    E_locs .= ifelse.(isfinite.(E_locs), E_locs, med)

    # n_clipped = Int(sum(mask))
    # if n_clipped > 5
    #     @warn "elocs_clamping!: removed $n_clipped / $(length(E_locs)) samples (weight 0)"
    # end
    return E_locs
end

"""
    energy_matrix!(ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights) -> E_mat

Weighted Monte Carlo estimate of the J×J energy matrix,

    Ē[k, i] = Σ_b w_b Σ_r Ψ_b^{-1}[r, k] (HΨ)_b[i, r]   →   (S⁻¹H)[k, i].

◆ CHANGED: with the stored quantities (Ψ̃ = column-shifted, Â = D Ψ̃, D = diag(e^{−γ})):

    Ψ̃_b^{-1}[r, k] = adj(Â_b)[r, k] · e^{−γ_{k,b}} / det Â_b
    E_b[k, i]      = sign(det) · e^{−log|det| − γ_k} · Σ_r adj[r, k] (HΨ̃)_b[i, r]

β cancels within each column; γ and det are undone exactly, so every walker is in the
same (α-gauged) basis and the average is valid. Walkers in `vmc_buf.clipped` contribute
0; a walker whose factors overflow is set to 0 as well (extreme node cases, weight ≈ 0).
No-op without replicas.
"""
energy_matrix!(ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights) =
    energy_matrix!(ansatz.replicas, ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights)

energy_matrix!(::Nothing, ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights) = nothing

function energy_matrix!(rep::Replicas, ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights)
    J, B = rep.J, rep.B
    mf = ansatz.meanfield
    mf_func, params = mf === nothing ? (nothing, nothing) : (mf.func, mf.params)
    E_walker = rep.Ψn                                       # (J, J, B) scratch
    backend = KernelAbstractions.get_backend(E_walker)
    _kernel_energy_matrix!(backend)(E_walker, rep.Ψn_adj, rep.logdet, rep.sgndet,   # ◆ CHANGED
                                    rep.logβ, rep.logγ, vmc_buf.clipped,             # ◆ NEW
                                    n_logψ, n_sign, m_logψ, m_sign, vmc_buf.ham_diag,
                                    vmc_buf.ham_offdiag_buf.data, vmc_buf.offsets,
                                    addrs_n, vmc_buf.addrs_offdiag_buf.data,
                                    mf_func, params, B; ndrange = B)
    mul!(reshape(rep.E_mat, J * J), reshape(E_walker, J * J, B), weights)   # Ē = Σ_b w_b E_L(X_b)
    return rep.E_mat
end

@kernel function _kernel_energy_matrix!(E_walker, @Const(adj), @Const(logdet), @Const(sgndet),  # ◆ CHANGED
                                        @Const(logβ), @Const(logγ), @Const(mask_E),             # ◆ NEW
                                        @Const(n_logψ), n_sign, @Const(m_logψ), m_sign,
                                        @Const(ham_diag), @Const(ham_offdiag),
                                        @Const(offsets), @Const(addrs_n), @Const(addrs_offdiag),
                                        mf_func, params, B)
    b = @index(Global, Linear)                              # walker
    J = size(adj, 2)                                        # adj is (R, J, B)
    T = eltype(E_walker)

    for i in 1:J, k in 1:J                                  # own slice, zero first
        E_walker[k, i, b] = zero(T)
    end

    if !mask_E[b]                                           # ◆ CHANGED: was !singular[b]
        # Σ_r adj[r, k] (HΨ̃)[i, r]   (bounded, no det yet)
        for r in 1:J
            p = (r - 1) * B + b                             # replica r of walker b
            β = logβ[p]                                     # ◆ NEW
            start = _column_start(offsets, p)
            v_p = _mf_log(mf_func, params, addrs_n[p], T)   # log G(x_r), once per column
            for i in 1:J
                # (HΨ̃)_b[i, r] = H_{x_r x_r} ψ̃_i(x_r) + Σ_g H_{x_r x'_g} G(x'_g)/G(x_r) ψ̃_i(x'_g)
                total = ham_diag[p] * _sign_at(n_sign, i, p) *
                        exp(max(n_logψ[i, p] - β, T(-80)))                        # ◆ CHANGED: − β
                for g in (start + 1):Int(offsets[p])
                    k_row = g - start
                    v_g = _mf_log(mf_func, params, addrs_offdiag[k_row, p], T)
                    total += ham_offdiag[k_row, p] * _mf_factor(v_g, v_p, T) *
                             _sign_at(m_sign, i, g) * exp(clamp(m_logψ[i, g] - β, T(-80), T(60)))  # ◆ CHANGED
                end
                for k in 1:J
                    E_walker[k, i, b] += adj[r, k, b] * total               # ◆ CHANGED: adj
                end
            end
        end

        # ◆ NEW: row k × sign(det) · e^{−log|det| − γ_k}
        ok = true
        for k in 1:J
            f = sgndet[b] * exp(min(-logdet[b] - logγ[k, b], T(80)))
            for i in 1:J
                v = E_walker[k, i, b] * f
                isfinite(v) || (ok = false)
                E_walker[k, i, b] = v
            end
        end
        if !ok
            for i in 1:J, k in 1:J
                E_walker[k, i, b] = zero(T)
            end
        end
    end
end

"""
    diagonalize_energies!(ansatz) -> energies

Diagonalize the energy matrix Ē ≈ S⁻¹H (copied to the host, J×J). Returns the
individual energies E_0 ≤ E_1 ≤ … (real parts) and stores the matching
eigenvectors in `rep.U` on the device, so that φ_i = Σ_j U[j, i] ψ_j.
Returns `nothing` without replicas.
"""
diagonalize_energies!(ansatz) = diagonalize_energies!(ansatz.replicas)

diagonalize_energies!(::Nothing) = nothing

function diagonalize_energies!(rep::Replicas; imag_tol=1e-4)
    F = eigen!(Array(rep.E_mat))                            # J×J on the host (small allocation)
    vals = F.values

    # P14: real non-symmetric Ē can give a complex pair for close/degenerate eigenvalues;
    # the real parts of those eigenvectors are then not eigenvectors → U unreliable
    if eltype(vals) <: Complex
        im_max = maximum(v -> abs(imag(v)), vals)
        scale  = max(one(im_max), maximum(v -> abs(real(v)), vals))
        if im_max > imag_tol * scale
            @warn "diagonalize_energies!: complex eigenvalues (max |Im| = $im_max); " *
                  "energies ≈ real parts, but U is unreliable (near-degenerate states / noise)"
        end
    end

    perm = sortperm(real.(vals))
    copyto!(rep.U, real.(F.vectors[:, perm]))               # sorted eigenvectors → device
    return real.(F.values[perm])
end

