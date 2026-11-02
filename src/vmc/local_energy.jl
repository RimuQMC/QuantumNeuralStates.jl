# using KernelAbstractions
# using Statistics

@inline _sgn(s::Number, i) = s
@inline _sgn(s::AbstractArray, i) = s[i]

"""
    calculate_local_energy!(ansatz, vmc_buf, n_logD, n_signD, m_logD, m_signD)

This function calculates local energies in VMC. Without replicas, `D` is the
wave-function `ψ` itself. With replicas, `D(X) = det[ψ_j(x_r)]` is the determinant
of the tuple `X = (x_1, …, x_R)` and the local energy is that of the total
Hamiltonian `H_tot = Σ_r H_r`:

```math
E_{loc}(X) = \\sum_r \\Big[ H_{x_r x_r} + \\sum_{m} H_{x_r m} \\frac{D(X_{r \\to m})}{D(X)} \\Big].
```

Its expectation value is `E_0 + … + E_{J-1}` (the trace of the matrix local
energy). Without replicas (`R = 1`) this is the usual
`E_loc(n) = H_nn + Σ_m H_nm ψ(m)/ψ(n)`.

It utilise `vmc_buf` for all necessary intermediate variables for allocation-free
calculations. The ratio is clamped to `Float32` precision for `exp()`.

# Variables
* `ansatz`: ansatz for wave-function, see [`NeuralAnsatz`](@ref).
* `vmc_buf`: buffer for VMC calculations, see [`VMCBuffer`](@ref).
* `n_logD`: (B,) `log|D|` of the current walkers.
* `n_signD`: (B,) or number, sign of `D` of the current walkers.
* `m_logD`: (total,) `log|D|` of the off-diagonals, in stream order.
* `m_signD`: (total,) or number, sign of `D` of the off-diagonals.

## Note
The local energies are clamped [`elocs_clamping!`](@ref) at the end to counter node-like 
instabilities. Those can occur not only in nodes themselves but also in not pre-trained 
neural network which can looks like a node. 
"""
function calculate_local_energy!(ansatz, vmc_buf::VMCBuffer, n_logD, n_signD, m_logD, m_signD)
    R, B = ansatz.R, ansatz.B

    ham_diag = vmc_buf.ham_diag                     # (R·B,)
    ham_offdiag = vmc_buf.ham_offdiag_buf.data      # (K, R·B)
    offsets = vmc_buf.offsets                       # (R·B,) cumulative
    E_locs = vmc_buf.E_locs                         # (B,)
    median_cpu = vmc_buf.median_cpu                 # (B,) copy of E_locs

    backend = KernelAbstractions.get_backend(E_locs)
    _local_energy_kernel!(backend)(E_locs, ham_diag, offsets, ham_offdiag, m_logD, m_signD,
                                   n_logD, n_signD, B, R; ndrange = B)

    elocs_clamping!(E_locs, median_cpu)
end

@kernel function _local_energy_kernel!(E_locs, @Const(ham_diag), @Const(offsets),
                                       @Const(ham_offdiag), @Const(m_logD), m_signD,
                                       @Const(n_logD), n_signD, B, R)
    b = @index(Global, Linear)                      # walker
    T = eltype(E_locs)
    lo, hi = T(-40), T(40)

    @inbounds begin
        total = zero(T)
        for r in 1:R
            p = (r - 1) * B + b                     # replica r of walker b
            total += ham_diag[p]                    # H_{x_r x_r}
            start = _column_start(offsets, p)
            for g in (start + 1):Int(offsets[p])
                k = g - start                       # row of ham_offdiag in column p
                s = _sgn(m_signD, g) * _sgn(n_signD, b)
                s == zero(T) && continue            # singular move or walker: term is exactly 0
                total += ham_offdiag[k, p] * exp(clamp(m_logD[g] - n_logD[b], lo, hi)) * s
            end
        end
        E_locs[b] = total
    end
end

"""
    elocs_clamping!(E_locs, median_cpu) -> E_locs

Clamp outliers of the local energies in place to the window
`median ± n_q · Q_q(|E_loc − median|)`, where `Q_q` is the `q`-quantile of the
distances from the median.

# Arguments
* `E_locs`: (B,) device vector of local energies, overwritten with clipped values.
* `median_cpu`: (B,) host buffer; its contents are overwritten and reordered.

# Keyword Arguments
* `q`: quantile that defines the spread (default `0.99`; use `0.95` for small batches).
* `n_q`: window width in units of that spread (default `10`).

# Note
`median!` and `quantile!` are not GPU-supported and run on the CPU copy, which is
faster than the GPU for arrays of this size.
"""
function elocs_clamping!(E_locs, median_cpu; q::Float32 = 0.99f0, n_q::Float32 = 10f0)
    copyto!(median_cpu, E_locs)
    med = median!(median_cpu)
    median_cpu .= abs.(median_cpu .- med)       # reuse buffer: |E − med| - distance from median
    dq = Float32(quantile!(median_cpu, q))      # 99th percentile, in place
    if !(isfinite(dq) && dq > 0f0)
        @warn "elocs_clamping!: q-quantile spread = $dq degenerate/non-finite — skipping clipping"
        return E_locs
    end
    width = n_q * dq
    n_clipped = count(>(width), median_cpu)
    if n_clipped > 0
        E_locs .= clamp.(E_locs, med - width, med + width)     # always clip
    end
    if n_clipped > 5                                            # only warn if unusually many
        @warn "elocs_clamping!: clipped $n_clipped / $(length(median_cpu)) samples " *
              "beyond ±$(width) (= $(n_q) × q$(q) spread)"
    end
    return E_locs
end
