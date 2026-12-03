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
function calculate_local_energy!(ansatz, vmc_buf::VMCBuffer, ρ; eclamp::Bool=true)
    R, B = ansatz.R, ansatz.B

    ham_diag = vmc_buf.ham_diag                     # (R·B,)
    ham_offdiag = vmc_buf.ham_offdiag_buf.data      # (K, R·B)
    offsets = vmc_buf.offsets                       # (R·B,) cumulative
    E_locs = vmc_buf.E_locs                         # (B,)
    median_cpu = vmc_buf.median_cpu                 # (B,) copy of E_locs

    backend = KernelAbstractions.get_backend(E_locs)
    _local_energy_kernel!(backend)(E_locs, ham_diag, offsets, ham_offdiag, ρ, B, R;
                                   ndrange = B)

    eclamp && elocs_clamping!(E_locs, median_cpu, vmc_buf.clipped)
    return nothing
end

@kernel function _local_energy_kernel!(E_locs, @Const(ham_diag), @Const(offsets),
                                       @Const(ham_offdiag), @Const(ρ), B, R)
    b = @index(Global, Linear)                      # walker
    T = eltype(E_locs)

    @inbounds begin
        total = zero(T)
        for r in 1:R
            p = (r - 1) * B + b                     # replica r of walker b
            total += ham_diag[p]                    # H_{x_r x_r}
            start = _column_start(offsets, p)
            for g in (start + 1):Int(offsets[p])
                k = g - start                       # row of ham_offdiag in column p
                total += ham_offdiag[k, p] * ρ[g]   # H_{x_r x'} · D(X_{r←x'}) / D(X)
            end
        end
        E_locs[b] = total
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
# function elocs_clamping!(E_locs, median_cpu, mask; q::Float32 = 0.99f0, n_q::Float32 = 10f0)
#     # P11 (1): non-finite local energies are ALWAYS masked, whatever happens below
#     mask .= .!isfinite.(E_locs)
#
#     copyto!(median_cpu, E_locs)
#     med = median!(median_cpu)
#     if !isfinite(med)
#         @warn "elocs_clamping!: median = $med non-finite — skipping clipping"
#         return E_locs
#     end
#     median_cpu .= abs.(median_cpu .- med)       # reuse buffer: |E − med| - distance from median
#     dq = Float32(quantile!(median_cpu, q))      # 99th percentile, in place
#     if !(isfinite(dq) && dq > 0f0)
#         @warn "elocs_clamping!: q-quantile spread = $dq degenerate/non-finite — skipping clipping"
#         fill!(mask, false)
#         return E_locs
#     end
#     width = n_q * dq
#     mask .= abs.(E_locs .- med) .> width        # outlier mask from the unclamped values
#     n_clipped = count(>(width), median_cpu)     # same count, on the host copy
#     if n_clipped > 0
#         E_locs .= clamp.(E_locs, med - width, med + width)
#     end
#     if n_clipped > 5                            # only warn if unusually many
#         @warn "elocs_clamping!: removed $n_clipped / $(length(median_cpu)) samples (weight 0) " *
#               "beyond ±$(width) (= $(n_q) × q$(q) spread)"
#     end
#     return E_locs
# end

"""
    energy_matrix!(ansatz, vmc_buf, n_logψ, n_sign, m_logψ, m_sign, weights) -> E_mat

Weighted Monte Carlo estimate of the J×J energy matrix in the basis of the network states,

    Ē[k, i] = Σ_b w_b Σ_r Ψ_b^{-1}[r, k] (HΨ)_b[i, r]   →   (S⁻¹H)[k, i],
    (HΨ)_b[i, r] = H_{x_r x_r} ψ_i(x_r) + Σ_{x'} H_{x_r x'} ψ_i(x'),

whose trace equals the weighted mean of the (unclamped) local energies and whose
eigenvalues are the individual energies. Per-walker matrices are written into `rep.Ψn`
(scratch after the inversion), the result into `rep.E_mat`. No-op without replicas.
Needs [`build_Ψ_inv!`](@ref) and normalized `weights`.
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
    _kernel_energy_matrix!(backend)(E_walker, rep.Ψn_inv, rep.singular, n_logψ, n_sign,
                                    m_logψ, m_sign, vmc_buf.ham_diag,
                                    vmc_buf.ham_offdiag_buf.data, vmc_buf.offsets,
                                    addrs_n, vmc_buf.addrs_offdiag_buf.data,
                                    mf_func, params, B; ndrange = B)
    mul!(reshape(rep.E_mat, J * J), reshape(E_walker, J * J, B), weights)   # Ē = Σ_b w_b E_L(X_b)
    return rep.E_mat
end

@kernel function _kernel_energy_matrix!(E_walker, @Const(Ψn_inv), @Const(singular),
                                        @Const(n_logψ), n_sign, @Const(m_logψ), m_sign,
                                        @Const(ham_diag), @Const(ham_offdiag),
                                        @Const(offsets), @Const(addrs_n), @Const(addrs_offdiag),
                                        mf_func, params, B)
    b = @index(Global, Linear)                              # walker
    J = size(Ψn_inv, 2)                                     # Ψn_inv is (R, J, B)
    T = eltype(E_walker)

    for i in 1:J, k in 1:J                                  # own slice, zero first
        E_walker[k, i, b] = zero(T)
    end

    if !singular[b]                                         # singular: stays 0 (weight is 0)
        for r in 1:J
            p = (r - 1) * B + b                             # replica r of walker b
            start = _column_start(offsets, p)
            v_p = _mf_log(mf_func, params, addrs_n[p], T)   # log G(x_r), once per column
            for i in 1:J
                # (HΨ)_b[i, r] = H_{x_r x_r} ψ_i(x_r) + Σ_g H_{x_r x'_g} G(x'_g)/G(x_r) ψ_i(x'_g)
                total = ham_diag[p] * _sign_at(n_sign, i, p) *
                        exp(clamp(n_logψ[i, p], T(-80), T(80)))
                for g in (start + 1):Int(offsets[p])
                    k_row = g - start
                    v_g = _mf_log(mf_func, params, addrs_offdiag[k_row, p], T)
                    total += ham_offdiag[k_row, p] * _mf_factor(v_g, v_p, T) *
                             _sign_at(m_sign, i, g) * exp(clamp(m_logψ[i, g], T(-80), T(80)))
                end
                for k in 1:J                                # E_L[k, i] += Ψ⁻¹[r, k] (HΨ)[i, r]
                    E_walker[k, i, b] += Ψn_inv[r, k, b] * total
                end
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

