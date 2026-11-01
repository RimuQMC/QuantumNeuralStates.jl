# using KernelAbstractions

"""
    ctmc_sample!(vmc_buf, jacobian_buf, hamiltonian, addrs_n, ansatz)
        -> new_addrs, E_locs, weights, grads_n, acc

VMC sampler using Continous Time Monte Carlo algorithm (CTMC). New addresses are proposed
from offdiagonal. This algorithm always accept some new proposed state and
introduce so called `residence time`, which represent `weights` of how long the walker 
effectively stays on a configuration before jumping. Also see [`get_ctmc_weights!`](@ref).

# Variables

* `vmc_buf`: [`VMCBuffer`](@ref) intermediate variables for allocation-free calculations.
* `jacobian_buf`: [`JacobianBuffer`](@ref) used during calculation of pre-sample jacobians.
* `hamiltonian`: hamiltonian defined in Rimu.
* `addrs_n`: current sample addresses (of batch size).
* `ansatz`: ansatz for wave-function evaluation. See [`NeuralAnsatz`](@ref).
"""
function ctmc_sample!(vmc_buf, jacobian_buf, hamiltonian, addrs_n, ansatz)
    B = length(addrs_n) # batch 

    # --- STEP 0: all needed variables from buffer ---------------------------------
    addrs_m = vmc_buf.addrs_m       
    ham_diag = vmc_buf.ham_diag     
    ham_offdiag_buf = vmc_buf.ham_offdiag_buf
    addrs_offdiag_buf = vmc_buf.addrs_offdiag_buf
    offsets = vmc_buf.offsets
    accepted = vmc_buf.accepted
    E_locs = vmc_buf.E_locs                     
    vals_offdiag_buf = vmc_buf.vals_offdiag_buf
    weights = vmc_buf.weights               

    # --- STEP 1: collect all offdiagonals -----------------------------------------
    mask = ansatz.truncation === nothing ? nothing : ansatz.truncation.mask
    collect_offdiagonals!(addrs_offdiag_buf, ham_offdiag_buf, ham_diag, offsets, 
                          hamiltonian, addrs_n, mask)
    total_offdiag = isempty(offsets) ? 0 : Int(@allowscalar offsets[end])
    total_offdiag == 0 && error("no valid off-diagonals for any walker: the sampler cannot move " *
                                "(check the truncation mask)")

    # --- STEP 2: NN forward on offdiagonals ---------------------------------------
    vals_offdiag = multi_compute_logψ!(ansatz, addrs_offdiag_buf, vals_offdiag_buf, offsets)
    vals_offdiag_valid = view(vals_offdiag, :, 1:total_offdiag)

    # --- STEP 3: Propose new addresses --------------------------------------------
    m_logψ, m_sign = log_psi!(ansatz, vals_offdiag_valid)
    if ansatz.meanfield !== nothing 
        ansatz.meanfield(addrs_offdiag_buf.data, offsets, m_logψ)    # MF on offdiags before proposal
    end

    ctmc_state_proposal!(addrs_m, addrs_offdiag_buf.data, offsets, m_logψ, E_locs) # E_locs buffer reuse

    # --- STEP 4: NN on starting addresses -----------------------------------------
    vals_n = compute_logψ(ansatz, addrs_n)

    Random.rand!(E_locs)
    accepted .= E_locs .< 0.75f0     # move with prob 0.75 → stay with prob 0.25

    # --- STEP 5: E_loc, gradient, and weights calculations ------------------------
    if !vmc_buf.start
        grads_n = nothing
    else
        grads_n = back_jacobian!(ansatz, jacobian_buf)  # (p, B)
        neuron_statistics(ansatz; idx=vmc_buf.block_idx)
        jacobian_statistics(ansatz, jacobian_buf.J; idx=vmc_buf.block_idx)

        n_logψ, n_sign = log_psi!(ansatz, vals_n)
        if ansatz.meanfield !== nothing 
            ansatz.meanfield(addrs_n, n_logψ)    # MF on original addresses
        end
        n_logD, n_signD = walker_amplitudes!(ansatz.replicas, n_logψ, n_sign)   # (B,)
    end

    if vmc_buf.start
        calculate_local_energy!(ansatz, vmc_buf, n_logψ, n_sign, m_logψ, m_sign) # saved in E_locs
        get_ctmc_weights!(weights, m_logψ, offsets, n_logψ) # saved in weights
    end

    # --- STEP 6: new sampled addresses --------------------------------------------
    addrs_n .= ifelse.(accepted, addrs_m, addrs_n)
    new_addrs = addrs_n # reference for addrs_n 
    acc = sum(accepted) / B

    # --- RETURNS ------------------------------------------------------------------
    # new_addrs: (B,) next walker positions -> CPU/GPU
    # E_locs:    (B,) local energies        -> CPU/GPU
    # weights:   (B,) sampler weights       -> CPU/GPU
    # grads_n:   (p,B) gradients            -> CPU/GPU
    # acc:       acceptance over batch input (in %)
    return new_addrs, E_locs, weights, grads_n, acc
end
function ctmc_sample!(vmc_buf, jacobian_buf, hamiltonian, addrs_n, ansatz)
    rep = ansatz.replicas
    P = length(addrs_n)                       # parents: B (no replicas) or R*B

    # --- STEP 0: buffers -------------------------------------------------------------
    addrs_m           = vmc_buf.addrs_m
    ham_diag          = vmc_buf.ham_diag          # (P,)
    ham_offdiag_buf   = vmc_buf.ham_offdiag_buf
    addrs_offdiag_buf = vmc_buf.addrs_offdiag_buf
    offsets           = vmc_buf.offsets           # (P,)
    accepted          = vmc_buf.accepted
    E_locs            = vmc_buf.E_locs
    vals_offdiag_buf  = vmc_buf.vals_offdiag_buf
    weights           = vmc_buf.weights
    n_vals_buf        = vmc_buf.n_vals_buf        # NEW: (n_out, P) working copy of vals_n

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
    if ansatz.meanfield !== nothing
        ansatz.meanfield(addrs_offdiag_buf.data, offsets, m_logψ)
    end

    # --- STEP 3: NN on current configurations (LAST forward pass before backprop) ----
    vals_n = compute_logψ(ansatz, addrs_n)
    vmc_buf.start && init_gradient_seed!(ansatz, jacobian_buf.δ_init)   # reads raw z
    copyto!(ansatz.model.z_last, vals_n)        # keep raw outputs intact for backprop
    n_logψ, n_sign = log_psi!(ansatz, ansatz.model.z_last)
    if ansatz.meanfield !== nothing
        ansatz.meanfield(addrs_n, n_logψ)
    end

    # --- STEP 4: walker amplitudes (ψ without replicas, determinants with) -----------
    n_logD, n_signD = walker_amplitudes!(rep, n_logψ, n_sign)                        # (B,)
    m_logD, m_signD = walker_amplitudes!(rep, n_logψ, n_sign, m_logψ, m_sign,
                                         offsets, total_offdiag)                     # (total,)

    # --- STEP 5: propose moves -------------------------------------------------------
    ctmc_state_proposal!(rep, addrs_m, addrs_offdiag_buf.data, offsets,
                         m_logD, n_logD, E_locs)          # TODO: rates from m_logD − n_logD
    Random.rand!(E_locs)
    accepted .= E_locs .< 0.75f0                          # (B,) one decision per walker

    # --- STEP 6: local energy, weights, gradients ------------------------------------
    if !vmc_buf.start
        grads_n = nothing
    else
        calculate_local_energy!(rep, vmc_buf, n_logD, n_signD, m_logD, m_signD)   # TODO → E_locs (B,)
        get_ctmc_weights!(rep, weights, m_logD, offsets, n_logD)                  # TODO → weights (B,)

        apply_replica_seed!(rep, jacobian_buf.δ_init, n_logψ, n_sign)             # TODO: NES weights
        J_all   = backprop_jacobian!(ansatz, jacobian_buf)                        # (p, P)
        grads_n = reduce_replicas!(rep, vmc_buf, J_all)                           # TODO → (p, B)

        neuron_statistics(ansatz; idx = vmc_buf.block_idx)
        jacobian_statistics(ansatz, J_all; idx = vmc_buf.block_idx)
    end

    # --- STEP 7: move accepted walkers -----------------------------------------------
    update_addresses!(rep, addrs_n, addrs_m, accepted)    # TODO: replace one replica per walker
    acc = sum(accepted) / length(accepted)

    return addrs_n, E_locs, weights, grads_n, acc
end
