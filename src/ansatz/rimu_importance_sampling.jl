# using StaticArrays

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

function _fill_result_dict!(dict::Dict{A, SVector{J,T}}, addrs, buf, S) where {A, J, T}
    sizehint!(dict, length(addrs))
    for (k, addr) in enumerate(addrs)
        off = (k - 1) * S * J
        dict[addr] = SVector{J,T}(ntuple(j -> buf[off + (j - 1) * S + 1], Val(J)))
    end
    return dict
end

# """
#     _fill_result_dict!(dict, addrs, buf, S; δ = 0.1, η = 1e-6) -> dict
#
# Fill `dict[addr]` with the J guide values of each address from the flat buffer
# `buf` (rows 1:S:S·J per address), floored once so that both stages read the same value:
#
#     |G̃_j| = max(|φ_j|, δ · g, η),   g = sqrt(Σ_j φ_j²)   (sign of φ_j kept)
# """
# function _fill_result_dict!(dict::Dict{A, SVector{J,T}}, addrs, buf, S;
#                             δ = T(0.1), η = T(1e-6)) where {A, J, T}
#     sizehint!(dict, length(addrs))
#     n_η = 0                                    # addresses at the global floor
#     max_nph = 0                                # largest phonon number among them
#     for (k, addr) in enumerate(addrs)
#         off = (k - 1) * S * J
#         φ = SVector{J,T}(ntuple(j -> buf[off + (j - 1) * S + 1], Val(J)))
#         g = sqrt(sum(abs2, φ))                 # envelope at this address
#         fl = max(δ * g, η)
#         if δ * g < η
#             n_η += 1
#             max_nph = max(max_nph, num_particles(addr))
#         end
#         dict[addr] = map(x -> abs(x) < fl ? copysign(fl, x) : x, φ)
#     end
#     n_η > 0 && @info "guide: $n_η / $(length(addrs)) addresses at global floor η " *
#                      "(max phonons $max_nph)" maxlog = 50
#     return dict
# end

# same rule in deposit! (stage 1) and here (stage 2)
@inline function _floor_guide(ψ, ε)
    if abs(ψ) < ε
        println("Epsilon triggered!")
        return copysign(ε, ψ)
    end
    return ψ
end

"""
    _collect_addresses!(ansatz, vecs) -> n

Collect the addresses of one vector or of several vectors (e.g. the J replica vectors)
into `ansatz.addrs_buffer`, removing duplicates. Returns the number of unique addresses.
"""
function _collect_addresses!(ansatz, vecs)
    buf = ansatz.addrs_buffer
    empty!(buf)
    for v in vecs
        for key in keys(v)
            push!(buf, key)
        end
    end
    unique!(buf)
    return length(buf)
end

# a single PDVec / DVec
_collect_addresses!(ansatz, v::Rimu.AbstractDVec) = _collect_addresses!(ansatz, (v,))

"""
    _kernel_mix_states!(ψ, U, vJ)

One thread per address k. Replaces ψ[:, k] in place by the eigen-combinations
φ_i = Σ_j U[j, i] ψ_j. The J old values are read into registers first.
"""
@kernel function _kernel_mix_states!(ψ, @Const(U), vJ)
    k = @index(Global)
    T = eltype(ψ)
    J = size(U, 1)
    old = ntuple(j -> @inbounds(ψ[j, k]), vJ)     # ψ_j(x_k), registers
    for i in 1:J
        acc = zero(T)
        for j in 1:J
            acc += @inbounds(U[j, i]) * old[j]
        end
        @inbounds ψ[i, k] = acc
    end
end

# ground state: nothing to mix
_mix_states!(::Nothing, ψ) = ψ

function _mix_states!(rep::Replicas, ψ)
    backend = KernelAbstractions.get_backend(ψ)
    _kernel_mix_states!(backend)(ψ, rep.U, Val(rep.J); ndrange = size(ψ, 2))
    return ψ
end


"""
    _gs_coefficient(u, v, ansatz, j) -> a

Projection coefficient of the physical vector `u` on the physical vector `v` (state j),
weighted with G_j² so that addresses with tiny guides (inflated c = f/G) do not dominate:

    a = Σ_k G_j(k)² u(k) v(k) / Σ_k G_j(k)² v(k)²

Any positive weight leaves the shift energies unchanged.
"""
function _gs_coefficient(u, v, ansatz, j)
    num = 0.0
    den = 0.0
    for seg in v.segments
        for (k, vk) in pairs(seg)
            w = ansatz.result_dict[k][j]^2
            num += w * u[k] * vk
            den += w * vk^2
        end
    end
    return den > 0 ? num / den : 0.0
end


"""
    _normalize_states!(ansatz) -> s

Scale column i of `rep.U` by 1/s_i, with s_i = max |φ_i| over the addresses of the
last evaluation, so that every eigen-combination φ_i has a largest value of 1.
A constant per state does not change the state (eigenvector normalization is free).
Call once, after the first evaluation; keep fixed for the whole run.
"""
function _normalize_states!(ansatz)
    rep = ansatz.replicas
    rep === nothing && return nothing
    S = ansatz.ansatz_type.num_outputs
    J = rep.J
    buf = ansatz.result_buffer               # unfloored φ, rows 1:S:S·J per address
    n = length(buf) ÷ (S * J)

    s = zeros(eltype(buf), J)
    for k in 1:n, i in 1:J
        s[i] = max(s[i], abs(buf[(k - 1) * S * J + (i - 1) * S + 1]))
    end

    U = Array(rep.U)                         # small J×J round trip to the host
    for i in 1:J
        s[i] > 0 && (U[:, i] ./= s[i])
    end
    copyto!(rep.U, U)

    @info "normalized eigen-combinations by s = $s"
    return s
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
function _ansatz_modify!(ansatz; δ = 0.1, η = 1e-6)
    addrs_device = ansatz.addrs_device
    vals_device = ansatz.vals_device
    off_device = ansatz.off_device
    S = ansatz.ansatz_type.num_outputs     # outputs per state
    J = ansatz.R                           # number of states
    n = length(ansatz.addrs_buffer)

    empty!(ansatz.result_buffer)
    empty!(ansatz.result_dict)

    # --- 2. CPU → device: layout (n, 1), one column with n entries ---
    addrs_dev = ensure_capacity!(addrs_device, n)
    copyto!(addrs_dev, 1, ansatz.addrs_buffer, 1, n)
    fill!(off_device, n)        # offsets = [n]

    # --- 3. NN forward on all source addresses ---
    vals = multi_compute_logψ!(ansatz, addrs_device, vals_device, off_device)

    # --- 4. log ψ (centering, sign) + mean field ---
    logψ, signψ = log_psi!(ansatz, view(vals, :, 1:n))
    # println("logψ before MF: ", Array(logψ)[:, 1:min(5, n)])
    if ansatz.meanfield !== nothing
        ansatz.meanfield(addrs_dev, off_device, logψ)
    end
    # println("logψ after MF: ", Array(logψ)[:, 1:min(5, n)])

    # --- 5. ψ wave-function value ---
    ψ = psi!(ansatz, logψ, signψ)   # (n,) device view
    # println("ψ: ", Array(ψ)[:, 1:min(5, n)])

    # --- 5b. eigen-combinations φ = Uᵀψ (no-op without replicas) ---
    _mix_states!(ansatz.replicas, ψ)
    # println("ϕ: ", Array(ψ)[:, 1:min(5, n)])
    # sleep(0.5)

    # --- 6. device → CPU ---
    resize!(ansatz.result_buffer, S*J*n)
    copyto!(ansatz.result_buffer, 1, vals, 1, S*J*n)

    # --- 7. dictionary: ψ of the source addresses ---
    _fill_result_dict!(ansatz.result_dict, ansatz.addrs_buffer, ansatz.result_buffer, S)
    # TH = eltype(ansatz.result_buffer)
    # _fill_result_dict!(ansatz.result_dict, ansatz.addrs_buffer, ansatz.result_buffer, S;
    #                    δ = TH(δ), η = TH(η))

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
    f = Rimu.DictVectors.first_column(working_memory)

    # --- collect spawned addresses and evaluate the guide ---
    buf = ansatz.addrs_buffer
    empty!(buf)
    for seg in f.segments
        for key in keys(seg)
            push!(buf, key)
        end
    end
    _ansatz_modify!(ansatz)

    # --- complete the importance-sampling ratio (× ψ_dst, or ÷ for adjoint) ---
    epsilon = eps(eltype(ansatz.result_buffer))
    i = ansatz.spectral_state_id
    for seg in f.segments
        for key in keys(seg)
            ψ_dst = ansatz.result_dict[key][i]
            seg_val = seg[key].value 
            if !adj
                seg[key] = Rimu.DictVectors.NonInitiatorValue(seg_val * _floor_guide(ψ_dst, epsilon))
            else
                seg[key] = Rimu.DictVectors.NonInitiatorValue(seg_val / _floor_guide(ψ_dst, epsilon))
            end
        end
    end
    return nothing
end

"""
    _ansatz_modify_new_spectral!(target, ansatz, i, adj)

Second stage of the importance-sampling ratio for state `i`: multiply (or divide, if
`adj`) every walker of `target` by the guide ψ_i at its address. Values of existing
keys are updated in place, so iterating over the segments is safe.
"""
function _ansatz_modify_new_spectral!(target, ansatz, i, adj)
    epsilon = eps(eltype(ansatz.result_buffer))
    for seg in target.segments
        for (k, val) in pairs(seg)
            ψ_dst = ansatz.result_dict[k][i]
            if !adj
                seg[k] = val * _floor_guide(ψ_dst, epsilon)
            else
                seg[k] = val / _floor_guide(ψ_dst, epsilon)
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
    ansatz = ham.hamiltonian.ansatz
    if ansatz.first_iter
        println("OLD DISPATCH")
        _collect_addresses!(ansatz, source)
        _ansatz_modify!(ansatz)
        ansatz.first_iter = false
    end

    # here ansatz modify walker values after spawning (* 1/ψ_source)
    stat_names, stats = Rimu.DictVectors.perform_spawns!(working_memory, source, ham, boost)
    Rimu.DictVectors.collect_local!(working_memory)
    sync_stat_names, sync_stats = Rimu.DictVectors.synchronize_remote!(working_memory)

    # modify new walkers values with (* ψ_target) -> completing guiding ratio
    _ansatz_modify_new!(working_memory, ansatz, Adj)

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

    spawn_stat_names, spawn_stats = Rimu.DictVectors.perform_spawns!(working_memory, source, ham, boost)
    Rimu.DictVectors.collect_local!(working_memory)
    sync_stat_names, sync_stats = Rimu.DictVectors.synchronize_remote!(working_memory)
    target, _, _ = Rimu.DictVectors.move_and_compress!(NoCompression(), target, working_memory)

    return spawn_stat_names, spawn_stats, sync_stat_names, sync_stats, working_memory, target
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

    ψ_src = ansatz.result_dict[addr][ansatz.spectral_state_id]
    if !Adj 
        val = val / _floor_guide(ψ_src, epsilon)
    else
        val = val * _floor_guide(ψ_src, epsilon)
    end

    return deposit!(c, k, val, addr => last(parent))
end

function Rimu.advance!(algorithm, report, state::Rimu.ReplicaState,
        replica::Rimu.SpectralState{N, <:NTuple{N, <:Rimu.SingleState{
            <:Gutzwiller.AnsatzSampling{Adj,<:Any,<:Any,<:NeuralAnsatz,<:Any}}},
                                    Rimu.GramSchmidt{N}}) where {N, Adj}
    
    # N == 1 && return Rimu.advance!(algorithm, report, state, replica[1])


    proceed = true

    ansatz = replica[1].hamiltonian.ansatz

    if ansatz.first_iter
        println("REPLICAS DISPATCH")
        _collect_addresses!(ansatz, ntuple(i -> replica[i].v, N))
        _ansatz_modify!(ansatz)                 # first evaluation

        _normalize_states!(ansatz)              # scale columns of U so that max |φ_i| = 1
        _ansatz_modify!(ansatz)                 # re-evaluate with the normalized U

        ansatz.first_iter = false
    end

    # spawning and * 1/ψ_src - removing IS values
    step_stats = map(1:N) do i
        s_state = replica[i]
        @unpack hamiltonian, v, pv, wm, id, shift_parameters = s_state
        @unpack shift, pnorm, time_step = shift_parameters
        step = state.step[]
        ansatz.spectral_state_id = i

        transition_op = I + time_step * (shift*I - hamiltonian)

        # Step - spawn to working memory (wm) and collect in result in target (pv)
        spawn_names, spawn_vals, sync_names, sync_vals, wm, pv =
        apply_operator_physical!(wm, pv, v, transition_op)

        # pv was mutated and now contains the new vector.
        v, pv = (pv, v)

        @pack! s_state = v, pv, wm

        (spawn_names, spawn_vals, sync_names, sync_vals) # return for third loop
    end

    # --- global: guide values on all addresses of all J vectors (after G-S) ---
    _collect_addresses!(ansatz, ntuple(i -> replica[i].v, N))
    _ansatz_modify!(ansatz)

    if state.step[] % replica.spectral_strategy.orthogonalization_interval == 0
        for i in 1:N
            for j in 1:i-1
                u = replica[i].v
                v = replica[j].v
                # Rimu.add!(u, v, -dot(u, v) / norm(v)^2)

                a = _gs_coefficient(u, v, ansatz, j)
                Rimu.add!(u, v, -a)
            end
        end
    end

    for i in 1:N
        s_state = replica[i]
        spawn_names, spawn_vals, sync_names, sync_vals = step_stats[i]
        @unpack reporting_strategy = state
        @unpack hamiltonian, v, pv, wm, id, shift_parameters = s_state
        @unpack shift, pnorm, time_step = shift_parameters
        @unpack shift_strategy, time_step_strategy = algorithm
        step = state.step[]

        # modify new walkers values with (* ψ_target) -> completing guiding ratio
        _ansatz_modify_new_spectral!(v, ansatz, i, Adj)

        # result vector - v - compressed in-place
        compression = Rimu.CompressionStrategy(Rimu.StochasticStyle(v))
        comp_stat_names, init = Rimu.DictVectors.step_stats(compression)
        comp_stats = Rimu.DictVectors.Folds.mapreduce(Rimu.DictVectors.add, v.segments; init) do seg
            Rimu.DictVectors.compress!(compression, seg)
        end

        step_stat_names = (spawn_names..., comp_stat_names..., sync_names...)
        step_stat_values = (spawn_vals..., comp_stats..., sync_vals...)

        # Stats:
        tnorm, len = Rimu.walkernumber_and_length(v)

        # Updates
        time_step = Rimu.update_time_step(time_step_strategy, time_step, tnorm)

        shift_stats, p = Rimu.update_shift_parameters!(
            shift_strategy, shift_parameters, tnorm, v, pv, step, report
        )

        proceed &= p

        if step % Rimu.reporting_interval(state.reporting_strategy) == 0
            # Note: post_step_stats must be called after packing the values.
            post_step_stats = Rimu.post_step_action(state.post_step_strategy, s_state, step)

            # Reporting
            if !(time_step_strategy isa Rimu.ConstantTimeStep) # report time_step unless it is constant
                Rimu.report!(reporting_strategy, step, report, (; time_step), id)
            end

            Rimu.report!(reporting_strategy, step, report, (; len), id)
            Rimu.report!(reporting_strategy, step, report, shift_stats, id) # shift, norm, shift_mode

            Rimu.report!(reporting_strategy, step, report, step_stat_names, step_stat_values, id)
            Rimu.report_annihilations!(
                reporting_strategy,
                step,
                report,
                v,
                step_stat_names,
                step_stat_values,
                pnorm,
                tnorm,
                id
            )
            Rimu.report!(reporting_strategy, step, report, post_step_stats, id)
        end
        # println("State: ", s_state.id, ", with a norm: ", len)

        if len == 0
            @error "Population in state $(s_state.id) is dead. Aborting."
            proceed = false
        end
        if len > state.max_length[]
            @error "`max_length` reached in state $(s_state.id). Aborting."
            proceed = false
        end
    end
    # println()
    return proceed
end
