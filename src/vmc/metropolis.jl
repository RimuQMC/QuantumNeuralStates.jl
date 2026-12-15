
"""
    metropolis_sample!(vmc_buf, jacobian_buf, hamiltonian, addrs_n, ansatz;
                       eclamp=true, κ_max=1000f0)
        -> new_addrs, E_locs, weights, weights_grad, grads_n, acc

Perform one step of the Metropolis–Hastings (MCMC) sampler for VMC, with or without
replicas.

For each walker `b` with tuple ``X = (x_1, …, x_R)`` (``R = 1`` for the ground state),
one connection ``x'`` with ``H_{x_r x'} \\neq 0`` is proposed uniformly among the
connections of all replicas ([`metropolis_state_proposal!`](@ref)); only replica `r`
changes, ``X' = X_{r\\leftarrow x'}``. The proposal is accepted with probability

```math
A(X'|X) = \\min\\left(1,\\
  \\left|\\frac{D(X')}{D(X)}\\right|^2 \\left(\\frac{G(x')}{G(x_r)}\\right)^2
  \\frac{N(X)}{N(X')}\\right),
\\qquad N(X) = \\sum_r N(x_r),
```

with ``D = \\psi`` for the ground state, ``D = \\det\\Psi`` with replicas, ``G`` the
mean-field factor and ``N`` the number of valid connections (Hastings correction for the
uniform proposal, [`metropolis_count_ratio!`](@ref)). The amplitude ratio is computed by
[`metropolis_amplitude_ratio!`](@ref); with replicas it uses the stored adjugate and
determinant of the current walker (see [`build_adj!`](@ref)). Rejected proposals keep
the walker in place, so the chain is aperiodic without a lazy step.

# Arguments
* `vmc_buf`: [`VMCBuffer`](@ref) holding intermediate variables for allocation-free
  calculations.
* `jacobian_buf`: [`JacobianBuffer`](@ref) used to compute the per-sample Jacobians.
* `hamiltonian`: Hamiltonian defined in Rimu.
* `addrs_n`: current walker addresses, length `R·B`. Updated in place.
* `ansatz`: wave-function ansatz, see [`NeuralAnsatz`](@ref).

# Keywords
* `eclamp::Bool=true`: clip outlying local energies ([`elocs_clamping!`](@ref)).
* `κ_max=100f0`: threshold for the gradient seed, see [`apply_replica_seed!`](@ref).

# Masks and weights
* `weights` / `vmc_buf.clipped`: uniform `1/B`, masked walkers set to 0 → energy,
  variance, energy matrix.
* `weights_grad` / `vmc_buf.grad_mask`: gradient, **must be used in the optimiser**.

# Returns
* `new_addrs`: next walker positions (the same array as `addrs_n`).
* `E_locs`: `(B,)` local energies of the configurations *before* the move.
* `weights`: `(B,)` energy weights.
* `weights_grad`: `(B,)` gradient weights.
* `grads_n`: `(p, B)` per-sample gradients ``\\partial_\\theta\\log|D(X_b)|``, or
  `nothing` if `vmc_buf.start` is `false`.
* `acc`: acceptance rate over the batch, in `[0, 1]`.

## Note
When `vmc_buf.start` is `false` (e.g. during thermalization), only the walkers are
advanced; `E_locs`, `weights` and `weights_grad` are **not** computed and their contents
are meaningless.
"""
function metropolis_sample!(vmc_buf, jacobian_buf, hamiltonian, addrs_n, ansatz;
                            eclamp::Bool = true, κ_max = 1000f0)
    rep = ansatz.replicas
    B = ansatz.B

    # --- STEP 0: buffers -------------------------------------------------------------
    addrs_m           = vmc_buf.addrs_m
    ham_diag          = vmc_buf.ham_diag
    ham_offdiag_buf   = vmc_buf.ham_offdiag_buf
    addrs_offdiag_buf = vmc_buf.addrs_offdiag_buf
    offsets           = vmc_buf.offsets
    accepted          = vmc_buf.accepted
    E_locs            = vmc_buf.E_locs
    vals_offdiag_buf  = vmc_buf.vals_offdiag_buf
    weights           = vmc_buf.weights
    weights_grad      = vmc_buf.weights_grad
    clipped           = vmc_buf.clipped
    grad_mask         = vmc_buf.grad_mask

    # --- STEP 1: collect off-diagonals of every parent ------------------------------
    mask = ansatz.truncation === nothing ? nothing : ansatz.truncation.mask
    collect_offdiagonals!(addrs_offdiag_buf, ham_offdiag_buf, ham_diag, offsets,
                          hamiltonian, addrs_n, mask)
    total_offdiag = isempty(offsets) ? 0 : Int(@allowscalar offsets[end])
    total_offdiag == 0 && error("no valid off-diagonals for any walker: the sampler cannot move " *
                                "(check the truncation mask)")

    # --- STEP 2: proposal (one replica per walker) and Hastings count ratio ----------
    metropolis_state_proposal!(ansatz, addrs_m, addrs_n, addrs_offdiag_buf.data,
                               offsets, E_locs)                       # E_locs: random scratch
    metropolis_count_ratio!(E_locs, ansatz, addrs_m, addrs_n, offsets,
                            hamiltonian, mask)                        # E_locs ← N(X)/N(X')

    # --- STEP 3: NN on off-diagonals (local energy only) ----------------------------
    if vmc_buf.start
        vals_offdiag = multi_compute_logψ!(ansatz, addrs_offdiag_buf, vals_offdiag_buf, offsets)
        vals_offdiag_valid = view(vals_offdiag, :, 1:total_offdiag)
        offdiag_logψ, offdiag_sign = log_psi!(ansatz, vals_offdiag_valid)
    end

    # --- STEP 4: NN on current configurations, adj/det -------------------------------
    vals_n = compute_logψ(ansatz, addrs_n)
    copyto!(ansatz.model.z_last, vals_n)        # keep raw outputs intact for acceptance
    n_logψ, n_sign = log_psi!(ansatz, ansatz.model.z_last)

    fill!(grad_mask, false)                     # build_adj! writes into it
    build_adj!(rep, n_logψ, n_sign, grad_mask)  # no-op without replicas

    # --- STEP 5: gradients (n is the last forward pass so far) -----------------------
    if !vmc_buf.start
        grads_n = nothing
    else
        n_bad = Int(sum(grad_mask))
        init_gradient_seed!(ansatz, jacobian_buf.δ_init)
        apply_replica_seed!(ansatz, jacobian_buf.δ_init, n_logψ, n_sign, grad_mask;
                            κ_max = κ_max)                          # -> grad_mask
        n_cond = Int(sum(grad_mask)) - n_bad

        J_all = back_jacobian!(ansatz, jacobian_buf)                # (p, R·B)
        grads_n = reduce_replicas!(rep, J_all)                      # (p, B)

        neuron_statistics(ansatz; idx = vmc_buf.block_idx)
        jacobian_statistics(ansatz, J_all; idx = vmc_buf.block_idx)
    end

    # --- STEP 6: NN on proposals (after backprop) ------------------------------------
    vals_m = compute_logψ(ansatz, addrs_m)
    m_logψ, m_sign = log_psi!(ansatz, vals_m)

    # --- STEP 7: acceptance ----------------------------------------------------------
    # weights: scratch for A = |D'/D|² (G'/G)² · N(X)/N(X'); weights recomputed in STEP 8
    metropolis_amplitude_ratio!(weights, ansatz, addrs_n, addrs_m, n_logψ, m_logψ, m_sign)
    weights .*= E_locs                          # × count ratio
    Random.rand!(E_locs)                        # reuse buffer
    accepted .= E_locs .< weights               # (B,) one decision per walker
    acc = sum(accepted) / B

    # --- STEP 8: local energy, weights, energy matrix (old configurations) ----------
    if vmc_buf.start
        ρ = offdiag_ratios!(rep, vmc_buf.ratio_buf, n_logψ, n_sign, offdiag_logψ, offdiag_sign,
                            offsets, total_offdiag)
        if ansatz.meanfield !== nothing
            ansatz.meanfield(ρ, addrs_n, addrs_offdiag_buf.data, offsets)  # multiplies in-place
        end

        fill!(clipped, false)
        calculate_local_energy!(ansatz, vmc_buf, ρ; eclamp = eclamp)      # E_L outliers → clipped
        n_eloc = Int(sum(clipped))
        if rep !== nothing
            clipped .|= iszero.(rep.sgndet)     # invalid walkers: no energy contribution
        end

        fill!(weights, 1f0 / B)
        mask_weights!(weights, clipped)
        isfinite(sum(weights)) || error("Metropolis: no usable walker (all masked)")
        n_E = Int(sum(clipped))

        grad_mask .|= clipped
        grad_weights!(weights_grad, weights, grad_mask)
        n_G = Int(sum(grad_mask))

        if n_E > 10 || n_G > 10
            @warn "energy-masked $n_E / $B (E_L $n_eloc, invalid $(n_E - n_eloc)); " *
                  "gradient-masked $n_G / $B (" *
                  (rep === nothing ? "" : "invalid $n_bad, ") *
                  "seed > $κ_max: $n_cond)"
        end

        energy_matrix!(ansatz, vmc_buf, addrs_n, n_logψ, n_sign, offdiag_logψ, offdiag_sign, weights)
    end

    # --- STEP 9: move accepted walkers (addrs_n is old until here) -------------------
    update_addresses!(ansatz, addrs_n, addrs_m, accepted)

    return addrs_n, E_locs, weights, weights_grad, grads_n, acc
end
