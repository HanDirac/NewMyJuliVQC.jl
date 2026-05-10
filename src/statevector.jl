#=
    statevector.jl

Pure-state storage for NewMyJuliVQC.

This file preserves the thesis Chapter 3.1 constraint that an n-qubit pure
state is stored as a length-2^n one-dimensional array in Julia's native
column-major order, which is equivalent to an n-index tensor with the
smaller/earlier logical indices varying faster.
=#
using LinearAlgebra

struct StateVector{T<:Number}
    data::Vector{T}
    function StateVector{T}(data::Vector{T}) where {T<:Number}
        L = length(data)
        ispow2(L) || throw(ArgumentError("StateVector length must be a power of 2; got $L"))
        new{T}(data)
    end
end

Base.length(ψ::StateVector) = length(ψ.data)
Base.size(ψ::StateVector) = (length(ψ.data),)
Base.eltype(::Type{StateVector{T}}) where {T} = T
Base.eltype(ψ::StateVector{T}) where {T} = T
Base.IndexStyle(::Type{<:StateVector}) = IndexLinear()
Base.getindex(ψ::StateVector, i::Int) = ψ.data[i]
Base.setindex!(ψ::StateVector, v, i::Int) = (ψ.data[i] = v)
Base.copy(ψ::StateVector{T}) where {T} = StateVector{T}(copy(ψ.data))

function nqubits(ψ::StateVector)
    return trailing_zeros(length(ψ))
end

function StateVector{T}(n::Integer) where {T<:Number}
    n ≥ 0 || throw(ArgumentError("number of qubits must be nonnegative"))
    data = zeros(T, 1 << n)
    data[1] = one(T)
    return StateVector{T}(data)
end

StateVector(n::Integer) = StateVector{ComplexF64}(n)
StateVector(::Type{T}, n::Integer) where {T<:Number} = StateVector{T}(n)

function StateVector(data::AbstractVector{T}; normalize::Bool=false) where {T<:Number}
    v = Vector{T}(data)
    ispow2(length(v)) || throw(ArgumentError("StateVector data length must be a power of 2"))
    if normalize
        nrm = norm(v)
        iszero(nrm) || (v ./= nrm)
    end
    return StateVector{T}(v)
end

StateVector(::Type{T}, data::AbstractVector) where {T<:Number} =
    StateVector(Vector{T}(data))

function normalize!(ψ::StateVector)
    nrm = norm(ψ.data)
    iszero(nrm) || (ψ.data ./= nrm)
    return ψ
end
