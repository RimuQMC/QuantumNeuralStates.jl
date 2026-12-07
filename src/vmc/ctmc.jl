# using KernelAbstractions

"""
    ctmc_sample!(vmc_buf, jacobian_buf, hamiltonian, addrs_n, ansatz;
                eclamp=true, κ_max = 100f0)
                    -> new_addrs, E_locs, weights, grads_n, acc

Perform one step of the lazy Continuous-Time Monte Carlo (CTMC) sampler for VMC.

For each walker `n` in the batch, new configurations are proposed only among its
off-diagonal connections ``m`` with ``H_{nm} \\neq 0`` (optionally restricted by the
truncation mask of `ansatz`). The target `m` is selected according to jump rates
built from the wave-function amplitudes `log|ψ(m)|`.

In CTMC, a walker always jumps to the proposed state. To compensate, each sample
carries a *residence time*: the `weight` describing how long the walker effectively
stays on configuration `n` before jumping. See [`get_ctmc_weights!`](@ref).

# Lazy chain
A pure jump chain can be periodic. For example, with particle-number or bipartite
structure it can alternate between two sublattices forever, which breaks ergodicity
of the Markov chain. To make the chain aperiodic, the sampler is *lazy*: each walker
moves to its proposed state with probability `0.75` and stays at `n` with
probability `0.25`. The stationary distribution is unchanged.

# Arguments
* `vmc_buf`: [`VMCBuffer`](@ref) holding intermediate variables for allocation-free
  calculations.
* `jacobian_buf`: [`JacobianBuffer`](@ref) used to compute the per-sample Jacobians.
* `hamiltonian`: Hamiltonian defined in Rimu.
* `addrs_n`: current walker addresses (length = batch size `B`). Updated in place.
* `ansatz`: wave-function ansatz, see [`NeuralAnsatz`](@ref).

◆ NEW: masks and weights
* `weights` (returned) / `vmc_buf.clipped`: energy, variance, energy matrix.
* `vmc_buf.weights_grad` / `vmc_buf.grad_mask`: gradient, **must be used in minSR**.

# Keywords
* `eclamp::Bool=true`: clip outlying local energies ([`elocs_clamping!`](@ref)).
* `κ_max=100f0`: conditioning threshold of the gradient seed.                   ◆ NEW

# Returns
* `new_addrs`: `(B,)` next walker positions (the same array as `addrs_n`).
* `E_locs`: `(B,)` local energies of the configurations `n`.
* `weights`: (B,) CTMC weights for energy, variance and energy matrix.
* `weights_grad`: (B,) gradient weights (gradient mask applied).
* `grads_n`: `(p, B)` per-sample gradients of `log ψ(n)`, or `nothing` if `vmc_buf.start`
  is `false`.
* `acc`: fraction of walkers that moved, in `[0, 1]`.

All arrays live on the same device (CPU/GPU) as the inputs.

## Note
When `vmc_buf.start` is `false` (e.g. during burn-in), only the walkers are advanced.
In that case `E_locs` and `weights` are **not** computed, and their contents are
meaningless.
"""
function ctmc_sample!(vmc_buf, jacobian_buf, hamiltonian, addrs_n, ansatz;
                      eclamp::Bool = true, κ_max = 100f0)                       # ◆ CHANGED
    rep = ansatz.replicas
    B = ansatz.B                                                               # ◆ NEW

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
    clipped           = vmc_buf.clipped                                        # ◆ NEW
    grad_mask         = vmc_buf.grad_mask                                      # ◆ NEW

    fill!(grad_mask, false)                     # ◆ NEW: filled from STEP 4 on

    # --- STEP 1: collect off-diagonals of every parent ------------------------------
    mask = ansatz.truncation === nothing ? nothing : ansatz.truncation.mask
    collect_offdiagonals!(addrs_offdiag_buf, ham_offdiag_buf, ham_diag, offsets,
                          hamiltonian, addrs_n, mask)
    total_offdiag = isempty(offsets) ? 0 : Int(@allowscalar offsets[end])
    total_offdiag == 0 && error("no valid off-diagonals for any walker: the sampler cannot move " *
                                "(check the truncation mask)")

    # --- STEP 2: NN on off-diagonals → per-state log|ψ|, sign ------------------------
    vals_offdiag = multi_compute_logψ!(ansatz, addrs_offdiag_buf, vals_offdiag_buf, offsets)
    vals_offdiag_valid = view(vals_offdiag, :, 1:total_offdiag)
    m_logψ, m_sign = log_psi!(ansatz, vals_offdiag_valid)

    # --- STEP 3: NN on current configurations (LAST forward pass before backprop) ----
    vals_n = compute_logψ(ansatz, addrs_n)
    copyto!(ansatz.model.z_last, vals_n)        # keep raw outputs intact for backprop
    n_logψ, n_sign = log_psi!(ansatz, ansatz.model.z_last)

    # --- STEP 4: adj/det of the equilibrated walker matrices, ratios -----------------
    build_adj!(rep, n_logψ, n_sign, grad_mask)                        # ◆ CHANGED (was build_Ψ_inv!)
    ρ = offdiag_ratios!(rep, vmc_buf.ratio_buf, n_logψ, n_sign, m_logψ, m_sign,
                        offsets, total_offdiag)                        # ◆ CHANGED: ρ̃ with replicas
    if ansatz.meanfield !== nothing
        ansatz.meanfield(ρ, addrs_n, addrs_offdiag_buf.data, offsets)  # multiplicative → fine with ρ̃
    end

    # --- STEP 5: propose moves (dead walkers escape) ----------------------------------
    ctmc_state_proposal!(ansatz, addrs_m, addrs_n, addrs_offdiag_buf.data, offsets, ρ, E_locs)

    Random.rand!(E_locs)
    accepted .= E_locs .< 0.75f0                          # (B,) one decision per walker

    # --- STEP 6: local energy, weights, gradients ------------------------------------
    if !vmc_buf.start
        grads_n = nothing
    else
        fill!(clipped, false)

        # energy mask: E_L outliers / non-finite
        calculate_local_energy!(ansatz, vmc_buf, ρ; eclamp = eclamp)
        n_eloc = Int(sum(clipped))

        # ◆ CHANGED: gradient mask = invalid (from build_adj!) + ill-conditioned / non-finite seeds
        n_bad = Int(sum(grad_mask))
        init_gradient_seed!(ansatz, jacobian_buf.δ_init)
        apply_replica_seed!(ansatz, jacobian_buf.δ_init, n_logψ, n_sign, grad_mask;
                            κ_max = κ_max)                             # ◆ CHANGED: grad_mask, not clipped
        n_cond = Int(sum(grad_mask)) - n_bad

        # energy weights |det| / Γ̃: dead walkers → clipped
        get_ctmc_weights!(ansatz, weights, ρ, offsets, addrs_n, addrs_offdiag_buf.data, clipped)
        n_E = Int(sum(clipped))

        # ◆ NEW: gradient weights from grad_mask ∪ clipped
        grad_mask .|= clipped
        grad_weights!(weights_grad, weights, grad_mask)
        n_G = Int(sum(grad_mask))

        # ◆ CHANGED: separate diagnostics
        if n_E > 10 || n_G > 10
            @warn "energy-masked $n_E / $B (E_L $n_eloc, dead $(n_E - n_eloc)); " *
                  "gradient-masked $n_G / $B (invalid $n_bad, κ > $κ_max: $n_cond)"
        end

        energy_matrix!(ansatz, vmc_buf, addrs_n, n_logψ, n_sign, m_logψ, m_sign, weights)

        J_all = back_jacobian!(ansatz, jacobian_buf)                   # (p, R·B)
        grads_n = reduce_replicas!(rep, J_all)                         # (p, B)

        neuron_statistics(ansatz; idx = vmc_buf.block_idx)
        jacobian_statistics(ansatz, J_all; idx = vmc_buf.block_idx)
    end

    # --- STEP 7: move accepted walkers (addrs_n is old until here) -------------------
    update_addresses!(ansatz, addrs_n, addrs_m, accepted)
    acc = sum(accepted) / length(accepted)

    return addrs_n, E_locs, weights, weights_grad, grads_n, acc
end
