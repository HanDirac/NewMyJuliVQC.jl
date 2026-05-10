#=
    quantumgate.jl

Concrete representation of a quantum gate.

`QuantumGate(positions, data)` directly implements the thesis Chapter 3.2
design: the gate is explicitly stored as `(positions, data)` where `data`
is a `2^m × 2^m` column-major matrix and the local basis ordering follows the
user-provided `positions` tuple/vector order.
=#
using LinearAlgebra

struct QuantumGate{T<:Number} <: QuantumPrimitive
    positions::Vector{Int}
    data::Matrix{T}
    function QuantumGate{T}(
        positions::AbstractVector{<:Integer},
        data::AbstractMatrix{T};
        validate::Bool=false,
        atol::Real=1e-10,
        rtol::Real=0,
    ) where {T<:Number}
        pos = collect(Int, positions)
        isempty(pos) && throw(ArgumentError("gate positions must be non-empty"))
        any(p -> p < 1, pos) && throw(ArgumentError("qubit indices are 1-based and must be ≥ 1"))
        length(unique(pos)) == length(pos) || throw(ArgumentError("gate positions must be distinct"))

        size(data, 1) == size(data, 2) || throw(ArgumentError("gate matrix must be square"))
        d = size(data, 1)
        ispow2(d) || throw(ArgumentError("gate matrix dimension must be a power of 2"))
        d == (1 << length(pos)) || throw(ArgumentError("gate matrix size does not match gate arity"))

        M = Matrix{T}(data)
        if validate
            I_d = Matrix{T}(I, d, d)
            isapprox(M' * M, I_d; atol=atol, rtol=rtol) || throw(ArgumentError("gate matrix failed the unitarity check"))
        end
        new{T}(pos, M)
    end
end

QuantumGate(
    positions::AbstractVector{<:Integer},
    data::AbstractMatrix{T};
    kwargs...,
) where {T<:Number} = QuantumGate{T}(positions, data; kwargs...)

QuantumGate(
    positions::NTuple{N,<:Integer},
    data::AbstractMatrix{T};
    kwargs...,
) where {N,T<:Number} = QuantumGate{T}(collect(positions), data; kwargs...)

QuantumGate(::Type{T}, positions, data; kwargs...) where {T<:Number} =
    QuantumGate{T}(collect(Int, positions), Matrix{T}(data); kwargs...)

positions(g::QuantumGate) = g.positions
ordered_positions(g::QuantumGate) = g.positions
mat(g::QuantumGate) = g.data
ordered_mat(g::QuantumGate) = g.data
matrix(g::QuantumGate) = g.data
qubits(g::QuantumGate) = g.positions
nqubits(g::QuantumGate) = length(g.positions)

Base.copy(g::QuantumGate{T}) where {T} =
    QuantumGate{T}(copy(g.positions), copy(g.data); validate=false)
