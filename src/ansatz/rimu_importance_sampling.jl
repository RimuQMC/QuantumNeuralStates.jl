
# -------------------------------------------------------------------
# --  DISPATCHES FOR RIMU IMPORTANCE SAMPLING -----------------------
# -------------------------------------------------------------------
"""
NeuralAnsatz can be used for Imporance Sampling (IS) in Rimu's FCIQMC.

Because of batched nature of Neural Network it calculates the IS ratio 
(ψ_target/ψ_source) in two stages. Both steps are using `result_dict` 
dictionary based result buffer saved inside [`NeuralAnsatz`](@ref).

First stage:
    It applies `*1/ψ_source` factor after spawning from `source::PDVec`. 
    Because all input configurations are known in `source` already, but
    spawning `targets` are still unknown.
    This is done in [`deposit!`] function. 
Second stage:
    After spawning (and summing all same `target` configurations) we can
    apply `*ψ_target` factor as all `targets` are already known here.
    This is done in [`_ansatz_modify_new!`] function.
"""

# Modified Hamiltonian is not modified here but I need this definition for
# my custom <:AnsatzSampling
function Rimu.Hamiltonians.modify_offdiagonal(
    h::Gutzwiller.AnsatzSampling{A,<:Any,<:Any,<:NeuralAnsatz,<:Any}, src, dst, value
    ) where {A}  
    return dst => value
end

"""
    _ansatz_first_modify!(source, ansatz)

This function computes first Importance Sampling iteration. It evaluates 
input vector of addresses `source` and computes ansatz values.

The result is hold in dictionary `ansatz.result_dict`.

# Variables
* `source`: `Rimu.PDVec` or `Rimu.DVec` type holding addresses.
* `ansatz`: [`NeuralAnsatz`](@ref).

"""
function _ansatz_first_modify!(source, ansatz)
    # 1st iteration only
    if ansatz.first_iter == true
        addrs_device = ansatz.addrs_device
        vals_device = ansatz.vals_device
        off_device = ansatz.off_device

        # --- 1. collect source addresses on CPU ---
        empty!(ansatz.addrs_buffer)
        empty!(ansatz.result_buffer)
        empty!(ansatz.result_dict)
        for key in keys(source)
            push!(ansatz.addrs_buffer, key)
        end
        n = length(ansatz.addrs_buffer)

        # --- 2. CPU → device: layout (n, 1), one column with n entries ---
        addrs_dev = ensure_capacity!(addrs_device, n)
        copyto!(addrs_dev, 1, ansatz.addrs_buffer, 1, n)
        fill!(off_device, n)        # offsets = [n]

        # --- 3. NN forward on all source addresses ---
        vals = multi_compute_logψ!(ansatz, addrs_device, vals_device, off_device)

        # --- 4. log ψ (centering, sign) + mean field ---
        logψ, signψ = log_psi!(ansatz, view(vals, :, 1:n))
        if ansatz.meanfield !== nothing
            ansatz.meanfield(addrs_dev, off_device, logψ)
        end

        # --- 5. ψ wave-function value ---
        ψ = psi!(ansatz, logψ, signψ)   # (n,) device view

        # --- 6. device → CPU ---
        resize!(ansatz.result_buffer, n)
        copyto!(ansatz.result_buffer, ψ)

        # --- 7. dictionary: ψ of the source addresses ---
        sizehint!(ansatz.result_dict, n)
        for (k, v) in zip(ansatz.addrs_buffer, ansatz.result_buffer)
            ansatz.result_dict[k] = v
        end

        ansatz.first_iter = false
    end
    return nothing
end

"""
    _ansatz_modify_new!(working_memory, ansatz, adj)

This function applies the second stage of the Importance Sampling ratio `*ψ_target`.
It edits walker values in `target` which are saved in first column of `working_memory`
(see Rimu documentation).

# Variables
* `working_memory`: Rimu type of structure.
* `ansatz`: [`NeuralAnsatz`](@ref).
* `adj`: Boolean variable which control if Adjoint version of hamiltonian was applied.
    If so, the Importance Sampling ratio should be inversed.
"""
function _ansatz_modify_new!(working_memory, ansatz, adj)

    addrs_device = ansatz.addrs_device
    vals_device = ansatz.vals_device
    off_device = ansatz.off_device

    # --- 1. collect spawned addresses on CPU (first column of working memory) ---
    empty!(ansatz.addrs_buffer)
    empty!(ansatz.result_buffer)
    empty!(ansatz.result_dict)
    f = Rimu.DictVectors.first_column(working_memory)
    for seg in f.segments
        for key in keys(seg)
            push!(ansatz.addrs_buffer, key)
        end
    end
    n = length(ansatz.addrs_buffer)

    # --- 2. CPU → device: layout (n, 1), one column with n entries ---
    addrs_dev = ensure_capacity!(addrs_device, n)
    copyto!(addrs_dev, 1, ansatz.addrs_buffer, 1, n)
    fill!(off_device, n)        # offsets = [n]

    # --- 3. NN forward on all source addresses ---
    vals = multi_compute_logψ!(ansatz, addrs_device, vals_device, off_device)

    # --- 4. log ψ (centering, sign) + mean field ---
    logψ, signψ = log_psi!(ansatz, view(vals, :, 1:n))
    if ansatz.meanfield !== nothing
        ansatz.meanfield(addrs_dev, off_device, logψ)
    end

    # --- 5. ψ wave-function value ---
    ψ = psi!(ansatz, logψ, signψ)   # (n,) device view

    # --- 6. device → CPU ---
    resize!(ansatz.result_buffer, n)
    copyto!(ansatz.result_buffer, ψ)

    # --- 7. dictionary: ψ of new addresses = source values in the next iteration ---
    sizehint!(ansatz.result_dict, n) 
    for (k, v) in zip(ansatz.addrs_buffer, ansatz.result_buffer)
        ansatz.result_dict[k] = v
    end

    # --- 8. complete the importance-sampling ratio ---
    epsilon = eps(eltype(ansatz.result_buffer))
    for seg in f.segments
        for key in keys(seg)
            ψ_dst = ansatz.result_dict[key]  
            seg_val = seg[key].value 
            if !adj
                seg[key] = Rimu.DictVectors.NonInitiatorValue(seg_val * ψ_dst)
            else
                if abs(ψ_dst) < epsilon
                    println("Epsilon triggered ψ_dst!")
                    seg[key] = Rimu.DictVectors.NonInitiatorValue(seg_val / copysign(epsilon, ψ_dst))
                else
                    seg[key] = Rimu.DictVectors.NonInitiatorValue(seg_val / ψ_dst)
                end
            end
        end
    end
    return nothing
end

"""
    Rimu.Interfaces.apply_operator!(compression, working_memory, target, source, ham, boost)

This is custom dispatch function for calling the [`NeuralAnsatz`](@ref) Importance Sampling (IS)
method in Rimu. It applies IS ratio in two steps for batch approach. Firstly, it applies
`*1/ψ_source` factor in spawning step. After spawning step all new `target` addresses are known. 
Secondly, it applies `*ψ_target` factor for `target` and thus compliting the IS ratio.
"""
function Rimu.Interfaces.apply_operator!( 
    compression::Rimu.CompressionStrategy,
    working_memory::Rimu.DictVectors.PDWorkingMemory, target::PDVec, source::PDVec,
    ham::Rimu.Hamiltonians.ScaledOrShiftedHamiltonian{<:Any,<:Any,<:Any,
         <:Gutzwiller.AnsatzSampling{Adj,<:Any,<:Any,<:NeuralAnsatz,<:Any}}, boost=1,
) where Adj
    # 1th iteration - first forward run of NN on source
    if ham.hamiltonian.ansatz.first_iter == true
        _ansatz_first_modify!(source, ham.hamiltonian.ansatz)
    end

    # here ansatz modify walker values after spawning (* 1/ψ_source)
    stat_names, stats = Rimu.DictVectors.perform_spawns!(working_memory, source, ham, boost)
    Rimu.DictVectors.collect_local!(working_memory)
    sync_stat_names, sync_stats = Rimu.DictVectors.synchronize_remote!(working_memory)

    # modify new walkers values with (* ψ_target) -> completing guiding ratio
    _ansatz_modify_new!(working_memory, ham.hamiltonian.ansatz, Adj)

    target, comp_stat_names, comp_stats = Rimu.DictVectors.move_and_compress!(compression, target, working_memory)

    stat_names = (stat_names..., comp_stat_names..., sync_stat_names...)
    stats = (stats..., comp_stats..., sync_stats...)

    return stat_names, stats, working_memory, target
end

"""
    apply_operator_physical!(working_memory, target, source, ham; boost=1)

First half of the importance-sampled step for the spectral Gram–Schmidt scheme: spawn
with `1/ψ_src` (see `deposit!`), collect, and move into `target` without compression.
`target` then holds the new vector in the physical basis; `× ψ_dst` and compression are
applied later in `advance!`.
"""
function apply_operator_physical!(working_memory, target::PDVec, source::PDVec, ham; boost=1)
    ansatz = ham.hamiltonian.ansatz
    ansatz.first_iter && _ansatz_first_modify!(source, ansatz)

    stat_names, stats = Rimu.DictVectors.perform_spawns!(working_memory, source, ham, boost)
    Rimu.DictVectors.collect_local!(working_memory)
    sync_stat_names, sync_stats = Rimu.DictVectors.synchronize_remote!(working_memory)
    target, comp_stat_names, comp_stats =
        Rimu.DictVectors.move_and_compress!(NoCompression(), target, working_memory)

    stat_names = (stat_names..., sync_stat_names...)
    stats = (stats..., sync_stats...)
    return stat_names, stats, working_memory, target
end

"""
    Rimu.DictVectors.deposit!(c, k, val, parent) -> deposit!(c, k, val, p_addr => p_value)

This is custom dispatch function for calling the NeuralAnsatz Importance Sampling
methods in Rimu. This affects first stage of applying IS ratio `*1/ψ_source`.
"""
function Rimu.DictVectors.deposit!(
        c, k, val, parent::Pair{<:Rimu.Interfaces.AbstractOperatorColumn{<:Any,<:Any,  
            <:Rimu.Hamiltonians.ScaledOrShiftedHamiltonian{<:Any,<:Any,<:Any,
                    <:Gutzwiller.AnsatzSampling{Adj,<:Any,<:Any,<:NeuralAnsatz,<:Any}}}}
) where Adj

    ansatz = first(parent).hamiltonian.hamiltonian.ansatz
    addr = starting_address(first(parent))
    epsilon = eps(eltype(ansatz.result_buffer))

    ψ_src = ansatz.result_dict[addr]
    if !Adj 
        if abs(ψ_src) < epsilon
            println("Epsilon triggered ψ_src!")
            val = val / copysign(epsilon, ψ_src)
        else
            val = val / ψ_src
        end
    else
        val = val * ψ_src
    end

    return deposit!(c, k, val, addr => last(parent))
end

# function advance!(algorithm, report, state::Rimu.ReplicaState, replica::Rimu.SpectralState{N, <:NTuple{N, ::SingleState{H<:Rimu.Hamiltonians.ScaledOrShiftedHamiltonian{<:Any,<:Any,<:Any,
#                     <:Gutzwiller.AnsatzSampling{Adj,<:Any,<:Any,<:NeuralAnsatz,<:Any}},<:Any,<:Any,<:Any,<:Any,<:Any,<:Any}}, GramSchmidt_mid{N}}) where {N}
#     for i in 1:N
#         s_state = replica[i]
#         @unpack reporting_strategy = state
#         @unpack hamiltonian, v, pv, wm, id, shift_parameters = s_state
#         @unpack shift, pnorm, time_step = shift_parameters
#         @unpack shift_strategy, time_step_strategy = algorithm
#         step = state.step[]
#
#         ### PROPAGATOR ACTS
#         ### FROM HERE
#         transition_op = I + time_step * (shift*I - hamiltonian)
#
#         # Step - spawn to working memory (wm) and collect in result in target (pv)
#         step_stat_names, step_stat_values, wm, pv = apply_operator_physical!(wm, pv, v, transition_op)
#
#         # pv was mutated and now contains the new vector.
#         v, pv = (pv, v)
#
#         @pack! s_state = v, pv, wm
#     end
#
#     proceed = true
#     if state.step[] % replica.spectral_strategy.orthogonalization_interval == 0
#         for i in 1:N
#             for j in 1:i-1
#                 u = replica[i].v
#                 v = replica[j].v
#                 add!(u, v, -dot(u, v) / norm(v)^2)
#             end
#         end
#     end
#
#     for i in 1:N
#         s_state = replica[i]
#         @unpack reporting_strategy = state
#         @unpack hamiltonian, v, pv, wm, id, shift_parameters = s_state
#         @unpack shift, pnorm, time_step = shift_parameters
#         @unpack shift_strategy, time_step_strategy = algorithm
#         step = state.step[]
#
#         # modify new walkers values with (* ψ_target) -> completing guiding ratio
#         _ansatz_modify_new!(v, ham.hamiltonian.ansatz, Adj)
#
#         # result vector compressed to v
#         stat_names, init = Rimu.DictVectors.step_stats(compression)
#         stats = Rimu.DictVectors.Folds.mapreduce(Rimu.DictVectors.add, v.segments; init) do seg
#             Rimu.DictVectors.compress!(compression, seg)
#         end
#
#         # Stats:
#         tnorm, len = walkernumber_and_length(v)
#
#         # Updates
#         time_step = update_time_step(time_step_strategy, time_step, tnorm)
#
#         shift_stats, proceed = update_shift_parameters!(
#             shift_strategy, shift_parameters, tnorm, v, pv, step, report
#         )
#
#         @pack! s_state = v, pv, wm
#         ### TO HERE
#
#         if step % reporting_interval(state.reporting_strategy) == 0
#             # Note: post_step_stats must be called after packing the values.
#             post_step_stats = post_step_action(state.post_step_strategy, s_state, step)
#
#             # Reporting
#             if !(time_step_strategy isa ConstantTimeStep) # report time_step unless it is constant
#                 report!(reporting_strategy, step, report, (; time_step), id)
#             end
#
#             report!(reporting_strategy, step, report, (; len), id)
#             report!(reporting_strategy, step, report, shift_stats, id) # shift, norm, shift_mode
#
#             report!(reporting_strategy, step, report, step_stat_names, step_stat_values, id)
#             report_annihilations!(
#                 reporting_strategy,
#                 step,
#                 report,
#                 v,
#                 step_stat_names,
#                 step_stat_values,
#                 pnorm,
#                 tnorm,
#                 id
#             )
#             report!(reporting_strategy, step, report, post_step_stats, id)
#         end
#
#         if len == 0
#             @error "Population in state $(s_state.id) is dead. Aborting."
#             return false
#         end
#         if len > state.max_length[]
#             @error "`max_length` reached in state $(s_state.id). Aborting."
#             return false
#         end
#     end
#     return proceed
# end
