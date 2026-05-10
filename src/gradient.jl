#=
    gradient.jl

Memory-efficient backpropagation for expectation-value losses.

This file keeps the thesis Chapter 3.5 structure but upgrades the local
derivatives from numerical finite differences to analytic derivative matrices
defined in `gates.jl`. The backward pass still stores only a constant number
of state-sized buffers.

Public API preserved:
* `LossExpectationRealSV(op, ψ)`
* `LossExpectationRealDM(op, ρ)`
* `gradient(loss, circ)`
=#
using LinearAlgebra
using .Gates: ParamOp, instantiate, local_derivative

struct LossExpectationRealSV
    op::QubitsOperator
    ψ::StateVector
end

struct LossExpectationRealDM
    op::QubitsOperator
    ρ::DensityMatrix
end

(L::LossExpectationRealSV)(circ::QCircuit) = real(expectation(L.op, apply(circ, L.ψ)))
(L::LossExpectationRealDM)(circ::QCircuit) = real(expectation(L.op, apply(circ, L.ρ)))

function _apply_operator_on_state(op::QubitsOperator, ψ::StateVector)
    op2 = copy(op)
    simplify!(op2)
    T = promote_type(eltype(ψ), numeric_eltype(op2))
    acc = zeros(T, length(ψ))
    tmp = Vector{T}(undef, length(ψ))
    n = nqubits(ψ)
    for term in op2
        copyto!(tmp, ψ.data)
        Oloc = Matrix{T}.(oplist(term)) |> _kron_many
        _apply_local_matrix!(tmp, n, positions(term), Oloc)
        @inbounds @simd for i in eachindex(acc)
            acc[i] += coeff(term) * tmp[i]
        end
    end
    return StateVector{T}(acc)
end

function _identity_vec_dm(n::Int, ::Type{T}) where {T}
    d = 1 << n
    v = zeros(T, d * d)
    @inbounds for k in 1:d
        v[1 + (k - 1) * (d + 1)] = one(T)
    end
    return v
end

function _apply_operator_on_dmvec(op::QubitsOperator, n::Int, vρ::AbstractVector)
    op2 = copy(op)
    simplify!(op2)
    T = promote_type(eltype(vρ), numeric_eltype(op2))
    acc = zeros(T, length(vρ))
    tmp = Vector{T}(undef, length(vρ))
    nlogical = 2n
    for term in op2
        copyto!(tmp, vρ)
        Oloc = Matrix{T}.(oplist(term)) |> _kron_many
        _apply_local_matrix!(tmp, nlogical, positions(term), Oloc)
        @inbounds @simd for i in eachindex(acc)
            acc[i] += coeff(term) * tmp[i]
        end
    end
    return acc
end

function _materialize_sv_layers(circ::QCircuit)
    layers = Vector{Any}(undef, length(circ))
    for (i, op) in enumerate(circ.operations)
        if op isa QuantumMap
            throw(ArgumentError("state-vector gradient does not support QuantumMap at layer $i"))
        elseif op isa ParamOp
            gate = instantiate(op)
            layers[i] = (; kind=:gate, pos=gate.positions, U=gate.data, paramop=op)
        else
            layers[i] = (; kind=:gate, pos=op.positions, U=op.data, paramop=nothing)
        end
    end
    return layers
end

function _materialize_dm_layers(circ::QCircuit)
    layers = Vector{Any}(undef, length(circ))
    for (i, op) in enumerate(circ.operations)
        if op isa ParamOp
            gate = instantiate(op)
            layers[i] = (; kind=:gate, pos=gate.positions, U=gate.data, paramop=op)
        elseif op isa QuantumGate
            layers[i] = (; kind=:gate, pos=op.positions, U=op.data, paramop=nothing)
        else
            layers[i] = (; kind=:map, map=op)
        end
    end
    return layers
end

function _gradient_expectation_sv(op::QubitsOperator, circ::QCircuit, ψ0::StateVector)
    layers = _materialize_sv_layers(circ)
    n = nqubits(ψ0)

    Φ = copy(ψ0)
    for L in layers
        _apply_local_matrix!(Φ.data, n, L.pos, L.U)
    end

    Ψ = _apply_operator_on_state(op, Φ)
    rollback_state = copy(Φ)
    tmp = similar(rollback_state.data)

    grads = Vector{Float64}(undef, length(active_parameters(circ)))
    gidx = length(grads)

    for j in length(layers):-1:1
        L = layers[j]
        _apply_local_matrix!(rollback_state.data, n, L.pos, adjoint(L.U))

        if L.paramop !== nothing
            for k in reverse(findall(L.paramop.mask))
                copyto!(tmp, rollback_state.data)
                dU = local_derivative(L.paramop, k)
                _apply_local_matrix!(tmp, n, L.pos, dU)
                grads[gidx] = 2 * real(dot(Ψ.data, tmp))
                gidx -= 1
            end
        end

        _apply_local_matrix!(Ψ.data, n, L.pos, adjoint(L.U))
    end

    return grads
end

function _gate_superop_derivative_action!(out::AbstractVector{T}, src::AbstractVector{T}, n::Int, pos::Vector{Int}, U::AbstractMatrix, dU::AbstractMatrix) where {T<:Number}
    tmp1 = copy(src)
    tmp2 = copy(src)

    _apply_local_matrix!(tmp1, 2n, pos, Matrix{T}(U))
    _apply_local_matrix!(tmp1, 2n, n .+ pos, Matrix{T}(conj(dU)))

    _apply_local_matrix!(tmp2, 2n, pos, Matrix{T}(dU))
    _apply_local_matrix!(tmp2, 2n, n .+ pos, Matrix{T}(conj(U)))

    @inbounds @simd for i in eachindex(out)
        out[i] = tmp1[i] + tmp2[i]
    end
    return out
end

function _gradient_expectation_dm(op::QubitsOperator, circ::QCircuit, ρ0::DensityMatrix)
    layers = _materialize_dm_layers(circ)
    n = nqubits(ρ0)

    vΦ = copy(ρ0.data)
    for L in layers
        if L.kind === :gate
            _apply_density_gate_unitary!(vΦ, n, L.pos, L.U)
        else
            _apply_density_map!(vΦ, n, L.map)
        end
    end

    T = eltype(ρ0)
    vΨ = _apply_operator_on_dmvec(op, n, _identity_vec_dm(n, T))

    grads = Vector{Float64}(undef, length(active_parameters(circ)))
    gidx = length(grads)
    tmp = similar(vΦ)

    for j in length(layers):-1:1
        L = layers[j]
        if L.kind === :gate
            _apply_density_gate_inverse!(vΦ, n, L.pos, L.U)

            if L.paramop !== nothing
                for k in reverse(findall(L.paramop.mask))
                    dU = local_derivative(L.paramop, k)
                    _gate_superop_derivative_action!(tmp, vΦ, n, L.pos, L.U, dU)
                    grads[gidx] = real(dot(vΨ, tmp))
                    gidx -= 1
                end
            end

            _apply_density_gate_adjoint!(vΨ, n, L.pos, L.U)
        else
            pos2 = vcat(L.map.positions, n .+ L.map.positions)
            _apply_local_matrix!(vΦ, 2n, pos2, Matrix{eltype(vΦ)}(superoperator_pinv(L.map)))
            _apply_local_matrix!(vΨ, 2n, pos2, Matrix{eltype(vΨ)}(adjoint(superoperator(L.map))))
        end
    end

    return grads
end

function gradient(loss::LossExpectationRealSV, circ::QCircuit)
    isempty(active_parameters(circ)) && return Float64[]
    return _gradient_expectation_sv(loss.op, circ, loss.ψ)
end

function gradient(loss::LossExpectationRealDM, circ::QCircuit)
    isempty(active_parameters(circ)) && return Float64[]
    return _gradient_expectation_dm(loss.op, circ, loss.ρ)
end

function gradient(loss::Function, circ::QCircuit)
    if loss isa LossExpectationRealSV
        return gradient(loss, circ)
    elseif loss isa LossExpectationRealDM
        return gradient(loss, circ)
    else
        throw(ArgumentError("NewMyJuliVQC.gradient currently supports the original expectation-loss wrappers LossExpectationRealSV and LossExpectationRealDM."))
    end
end
