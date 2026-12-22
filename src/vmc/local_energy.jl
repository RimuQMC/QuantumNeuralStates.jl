# using KernelAbstractions
# using Statistics

"""
    calculate_local_energy!(ansatz, vmc_buf, ρ; eclamp=true)

Calculate the local energies of all walkers from the amplitude ratios `ρ` of all
off-diagonals (see [`offdiag_ratios!`](@ref)). Without replicas the amplitude is the
wave function `ψ` itself. With replicas it is `D(X) = det Ψ(X)` of the tuple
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

With replicas, `ρ` holds the unnormalized ratios ``\\tilde\\rho = \\det\\hat\\Psi_b\\,\\rho``,
so the off-diagonal part is divided by the determinant once per walker:

```math
E_{loc}(X_b) = \\sum_r H_{x_r x_r}
  + \\frac{1}{\\det\\hat\\Psi_b} \\sum_r \\sum_{x'} H_{x_r x'}\\, \\tilde\\rho_{x'} .
```

The work is done by [`_local_energy_kernel!`](@ref), one thread per walker. All
intermediate quantities live in `vmc_buf`, so the calculation is allocation-free.

# Arguments
* `ansatz`: wave-function ansatz, see [`NeuralAnsatz`](@ref).
* `vmc_buf`: buffer for VMC calculations, see [`VMCBuffer`](@ref).
* `ρ`: (total,) amplitude ratios of the off-diagonals, in stream order
  (unnormalized ``\\tilde\\rho`` with replicas).

# Keyword Arguments
* `eclamp::Bool=true`: clip outlying local energies with
  [`elocs_clamping!`](@ref) after they are computed; outliers are marked in
  `vmc_buf.clipped`.

# Returns
`nothing`; the result is written to `vmc_buf.E_locs`.

## Note
Clipping counters node-like instabilities, where ``\\psi(n) \\approx 0`` (or
``\\det\\hat\\Psi_b \\approx 0``) makes the ratio blow up. These occur not only at true
nodes of the wave function but also with a not-yet-trained neural network, whose output
can resemble a node. Such walkers have a small CTMC weight anyway. Invalid walkers
(`sgndet = 0`) get only the diagonal part.
"""
function calculate_local_energy!(ansatz, vmc_buf::VMCBuffer, ρ; eclamp::Bool=true)
    R, B = ansatz.R, ansatz.B

    ham_diag = vmc_buf.ham_diag                     # (R·B,)
    ham_offdiag = vmc_buf.ham_offdiag_buf.data      # (K, R·B)
    offsets = vmc_buf.offsets                       # (R·B,) cumulative
    E_locs = vmc_buf.E_locs                         # (B,)
    median_cpu = vmc_buf.median_cpu                 # (B,) copy of E_locs
    logdet, sgndet = _det_args(ansatz.replicas)     # (B,)

    backend = KernelAbstractions.get_backend(E_locs)
    _local_energy_kernel!(backend)(E_locs, ham_diag, offsets, ham_offdiag, ρ,
                                   logdet, sgndet, B, R; ndrange = B)

    eclamp && elocs_clamping!(E_locs, median_cpu, vmc_buf.clipped)
    return nothing
end

"""
    _local_energy_kernel!(E_locs, ham_diag, offsets, ham_offdiag, ρ, logdet, sgndet, B, R)

Kernel of [`calculate_local_energy!`](@ref), one thread per walker `b`. Sums the
diagonal elements and the off-diagonal terms `H_{x_r x'} · ρ_{x'}` over all R replica
segments (parents `p = (r-1)·B + b`) and writes

```math
E_{loc}(X_b) = \\sum_r H_{x_r x_r}
  + \\frac{1}{\\det\\hat\\Psi_b} \\sum_r \\sum_{x'} H_{x_r x'}\\, \\tilde\\rho_{x'}
```

to `E_locs[b]`, with ``1/\\det\\hat\\Psi_b`` from [`_inv_det`](@ref) (``= 1`` without
replicas, ``0`` for invalid walkers).
"""
@kernel function _local_energy_kernel!(E_locs, @Const(ham_diag), @Const(offsets),
                                       @Const(ham_offdiag), @Const(ρ),
                                       logdet, sgndet, B, R)                
    b = @index(Global, Linear)                      # walker
    T = eltype(E_locs)

    @inbounds begin
        diag_sum = zero(T)                          # diagonal contribution
        off_sum = zero(T)                           # offdiagonal contribution
        for r in 1:R
            p = (r - 1) * B + b                     # replica r of walker b
            diag_sum += ham_diag[p]                 # H_{x_r x_r}
            start = _column_start(offsets, p)
            for g in (start + 1):Int(offsets[p])
                k = g - start
                off_sum += ham_offdiag[k, p] * ρ[g] # H_{x_r x'} · ρ̃_{x'}
            end
        end
        E_locs[b] = diag_sum + off_sum * _inv_det(logdet, sgndet, b, T)   # 1/det multiply
    end
    return nothing
end

"""
    elocs_clamping!(E_locs, median_cpu, mask; q = 0.99, n_q = 10) -> E_locs

Detect outliers of the local energies outside the window
`median ± n_q · Q_q(|E_loc − median|)`, where `Q_q` is the `q`-quantile of the
distances from the median. Outliers are marked in `mask` (true = outlier) and their
values are clamped to the window. Non-finite local energies are always marked and
replaced by the median, so that a zero weight cannot meet a NaN. Together with
[`mask_weights!`](@ref), which sets their weights to zero, masked walkers are removed
from energies, variance, energy matrix and the minSR step.

`mask` is overwritten (not combined with previous contents), so this must be the
first writer of the energy mask in a sampling step.

# Arguments
* `E_locs`: (B,) device vector of local energies, outliers clamped in place.
* `median_cpu`: (B,) host buffer; its contents are overwritten and reordered.
* `mask`: (B,) device Bool vector, receives the outlier mask.

# Keyword Arguments
* `q`: quantile that defines the spread (default `0.99`; use `0.95` for small batches).
* `n_q`: window width in units of that spread (default `10`).

# Note
`median!` and `quantile!` are not GPU-supported and run on the CPU copy, which is
faster than the GPU for arrays of this size. Median and quantile are taken over the
finite values only. The mask is built on the device from the unclamped values, since
`median_cpu` is reordered.
"""
function elocs_clamping!(E_locs, median_cpu, mask; q::Float32 = 0.99f0, n_q::Float32 = 10f0)
    mask .= .!isfinite.(E_locs)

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

    # masked non-finite values are set to the median: weight 0 times NaN is still NaN
    E_locs .= ifelse.(isfinite.(E_locs), E_locs, med)

    return E_locs
end

"""
    energy_matrix!(ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights) -> E_mat

Weighted Monte Carlo estimate of the J×J energy matrix,

```math
\\bar E[k,i] = \\sum_b w_b \\sum_r \\Psi_b^{-1}[r,k]\\,(H\\Psi)_b[i,r]
\\;\\longrightarrow\\; (S^{-1}H)[k,i],
```

whose eigenvalues are the individual energies (see [`diagonalize_energies!`](@ref)).
With the stored adjugate and determinant of the equilibrated matrix ``\\hat\\Psi_b``,
each walker contributes

```math
E_b[k,i] = \\frac{e^{-\\gamma_{kb}}}{\\det\\hat\\Psi_b}
\\sum_r (\\operatorname{adj}\\hat\\Psi_b)_{rk}\\,(H\\tilde\\Psi_b)_{ir},
```

where ``\\tilde\\Psi_b`` carries only the column shifts ``\\beta``. ``\\beta`` cancels within
each column; ``\\gamma`` and the determinant are undone exactly, so every walker is in the
same (α-gauged) basis and the average is valid.

Per-walker matrices are computed by [`_kernel_energy_matrix!`](@ref) (one thread per
walker) into the scratch `rep.Ψn` and averaged with `weights` into `rep.E_mat`. Walkers
in `vmc_buf.clipped` contribute 0. Needs [`build_adj!`](@ref) and normalized `weights`.
No-op without replicas.
"""
energy_matrix!(ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights) =
    energy_matrix!(ansatz.replicas, ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights)

energy_matrix!(::Nothing, ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights) = nothing

function energy_matrix!(rep::Replicas, ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights)
    J, B = rep.J, rep.B
    mf = ansatz.meanfield
    mf_func, params = mf === nothing ? (nothing, nothing) : (mf.func, mf.params)
    E_walker = rep.Ψn                                       # (J, R=J, B) scratch
    backend = KernelAbstractions.get_backend(E_walker)
    _kernel_energy_matrix!(backend)(E_walker, rep.Ψn_adj, rep.logdet, rep.sgndet,
                                    rep.logβ, rep.logγ, vmc_buf.clipped,        
                                    n_logψ, n_sign, m_logψ, m_sign, vmc_buf.ham_diag,
                                    vmc_buf.ham_offdiag_buf.data, vmc_buf.offsets,
                                    addrs_n, vmc_buf.addrs_offdiag_buf.data,
                                    mf_func, params, B; ndrange = B)
    mul!(reshape(rep.E_mat, J * J), reshape(E_walker, J * J, B), weights)   # Ē = Σ_b w_b E_L(X_b)
    return rep.E_mat
end

"""
    _kernel_energy_matrix!(E_walker, adj, logdet, sgndet, logβ, logγ, mask_E,
                           n_logψ, n_sign, m_logψ, m_sign, ham_diag, ham_offdiag,
                           offsets, addrs_n, addrs_offdiag, mf_func, params, B)

Kernel of [`energy_matrix!`](@ref), one thread per walker `b`. For every replica `r`
(parent `p = (r-1)·B + b`) and state `i`, builds the column-shifted

```math
(H\\tilde\\Psi_b)_{ir} = H_{x_rx_r}\\,\\tilde\\psi_i(x_r)
  + \\sum_g H_{x_rx'_g}\\,\\frac{G(x'_g)}{G(x_r)}\\,\\tilde\\psi_i(x'_g),
\\qquad \\tilde\\psi_i(x) = \\operatorname{sign}\\psi_i(x)\\,e^{\\ell_i(x)-\\beta_p},
```

(spawns use the parent's ``\\beta_p``, ``G`` is the mean-field factor) and contracts it with
the adjugate, ``S[k,i] = \\sum_r (\\operatorname{adj}\\hat\\Psi_b)_{rk}(H\\tilde\\Psi_b)_{ir}``.
Each row ``k`` is then multiplied by
``\\operatorname{sign}(\\det\\hat\\Psi_b)\\,e^{-\\log|\\det\\hat\\Psi_b| - \\gamma_{kb}}``.

Masked walkers (`mask_E[b]`) and walkers with a non-finite result get a zero matrix,
so no NaN can enter the weighted average.
"""
@kernel function _kernel_energy_matrix!(E_walker, @Const(adj), @Const(logdet), @Const(sgndet),
                                        @Const(logβ), @Const(logγ), @Const(mask_E),         
                                        @Const(n_logψ), n_sign, @Const(m_logψ), m_sign,
                                        @Const(ham_diag), @Const(ham_offdiag),
                                        @Const(offsets), @Const(addrs_n), @Const(addrs_offdiag),
                                        mf_func, params, B)
    b = @index(Global, Linear)                              # walker
    J = size(adj, 2)                                        # adj is (R=J, J, B)
    T = eltype(E_walker)

    for i in 1:J, k in 1:J                                  # own slice, zero first
        E_walker[k, i, b] = zero(T)
    end

    if !mask_E[b]                                       
        # Σ_r adj[r, k] (HΨ̃)[i, r]   (bounded, no det yet)
        for r in 1:J
            p = (r - 1) * B + b                             # replica r of walker b
            β = logβ[p]                                 
            start = _column_start(offsets, p)
            v_p = _mf_log(mf_func, params, addrs_n[p], T)   # log G(x_r), once per column
            for i in 1:J
                # (HΨ̃)_b[i, r] = H_{x_r x_r} ψ̃_i(x_r) + Σ_g H_{x_r x'_g} G(x'_g)/G(x_r) ψ̃_i(x'_g)
                total = ham_diag[p] * _sign_at(n_sign, i, p) *
                        exp(max(n_logψ[i, p] - β, T(-80)))  
                for g in (start + 1):Int(offsets[p])
                    k_row = g - start
                    v_g = _mf_log(mf_func, params, addrs_offdiag[k_row, p], T)
                    total += ham_offdiag[k_row, p] * _mf_factor(v_g, v_p, T) *
                             _sign_at(m_sign, i, g) * exp(clamp(m_logψ[i, g] - β, T(-80), T(60)))
                end
                for k in 1:J
                    E_walker[k, i, b] += adj[r, k, b] * total       
                end
            end
        end

        # row k × sign(det) · e^{−log|det| − γ_k}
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
    diagonalize_energies!(ansatz; imag_tol = 1e-4, warn = false) -> energies

Diagonalize the energy matrix ``\\bar E \\approx S^{-1}H`` currently stored in
`rep.E_mat` (copied to the host, J×J). Returns the individual energies
``E_0 \\le E_1 \\le \\dots`` (real parts) and stores the matching eigenvectors in `rep.U`
on the device, so that

```math
\\varphi_i = \\sum_j U[j,i]\\,\\psi_j ,
```

with ``\\psi_j`` in the α-gauged basis (`logψ_centering`); `U` is only meaningful
together with that centering. Returns `nothing` without replicas.

It is used in two ways:

1. **Every sampling step:** diagonalizes the single-step ``\\bar E`` to report the
   eigenenergies (single-step estimates, used for the per-block output and blocking).
2. **In [`final_elocs_statistics!`](@ref):** ``\\bar E`` is averaged over all final
   measurements and diagonalized once. The resulting `U` is the transformation that is
   saved with [`save_master`](@ref). The matrix is averaged rather than `U` itself,
   because eigenvectors have an arbitrary sign per step and near-degenerate states can
   swap order.

For close or degenerate eigenvalues the real, non-symmetric ``\\bar E`` can give complex
pairs. The energies are then approximated by the real parts, but `U` is unreliable.
With `warn = true`, a warning (including all eigenvalues) is issued if
``\\max|\\mathrm{Im}| > `` `imag_tol` ``\\cdot`` scale.

# Note
At the beginning of training complex pairs appear naturally (the NN is still learning
the raw structure from a random init), so the per-step calls use the default
`warn = false`. Use `warn = true` for the final, averaged diagonalization in
[`final_elocs_statistics!`](@ref): there it should not be triggered.
"""
diagonalize_energies!(ansatz; kwargs...) = diagonalize_energies!(ansatz.replicas; kwargs...)

diagonalize_energies!(::Nothing; kwargs...) = nothing

function diagonalize_energies!(rep::Replicas; imag_tol = 1e-4, warn::Bool = false)
    F = eigen!(Array(rep.E_mat))                # J×J on the host (small allocation)
    vals = F.values

    # real non-symmetric Ē can give a complex pair for close/degenerate eigenvalues;
    # the real parts of those eigenvectors are then not eigenvectors → U unreliable
    if warn && eltype(vals) <: Complex
        im_max = maximum(v -> abs(imag(v)), vals)
        scale  = max(one(im_max), maximum(v -> abs(real(v)), vals))
        if im_max > imag_tol * scale
            @warn "diagonalize_energies!: complex eigenvalues (max |Im| = $im_max); " *
                  "energies ≈ real parts, but U is unreliable (near-degenerate states / noise)" vals
        end
    end

    perm = sortperm(real.(vals))
    copyto!(rep.U, real.(F.vectors[:, perm]))   # sorted eigenvectors → device
    return real.(F.values[perm])
end

