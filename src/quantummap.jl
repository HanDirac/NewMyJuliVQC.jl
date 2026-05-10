#=
    quantummap.jl

Quantum-channel representation for NewMyJuliVQC.

The struct stores Kraus operators directly, following the Chapter 3.2 thesis
design. To reduce repeated overhead in mixed-state simulation and noisy
backpropagation, this rewrite also caches the vectorized local superoperator
and its Moore-Penrose pseudoinverse.
=#
using LinearAlgebra

mutable struct QuantumMap{T<:Number} <: QuantumPrimitive
    positions::Vector{Int}
    kraus::Vector{Matrix{T}}
    superop_cache::Union{Nothing,Matrix{T}}
    pinv_cache::Union{Nothing,Matrix{T}}
    function QuantumMap(
        positions,
        kraus;
        elty::Type = ComplexF64,
        check_tp::Bool = true,
        atol::Real = 1e-10,
        rtol::Real = 0,
    )
        pos = collect(Int, positions)
        isempty(pos) && throw(ArgumentError("channel positions must be non-empty"))
        any(p -> p < 1, pos) && throw(ArgumentError("qubit indices are 1-based and must be ≥ 1"))
        length(unique(pos)) == length(pos) || throw(ArgumentError("channel positions must be distinct"))

        m = length(pos)
        d = 1 << m
        Ks = [Matrix{elty}(K) for K in kraus]
        isempty(Ks) && throw(ArgumentError("Kraus list must be non-empty"))
        for (i, K) in enumerate(Ks)
            size(K, 1) == size(K, 2) || throw(ArgumentError("Kraus operator #$i is not square"))
            size(K, 1) == d || throw(ArgumentError("Kraus operator #$i has the wrong local dimension"))
        end

        if check_tp
            acc = zeros(elty, d, d)
            for K in Ks
                acc .+= K' * K
            end
            isapprox(acc, Matrix{elty}(I, d, d); atol=atol, rtol=rtol) ||
                throw(ArgumentError("Kraus operators do not satisfy the trace-preserving condition"))
        end

        new{elty}(pos, Ks, nothing, nothing)
    end
end

QuantumMap(pos::Integer, kraus; kwargs...) = QuantumMap((Int(pos),), kraus; kwargs...)
QuantumMap(pos::NTuple{N,<:Integer}, kraus; kwargs...) where {N} = QuantumMap(collect(pos), kraus; kwargs...)

positions(M::QuantumMap) = M.positions
ordered_positions(M::QuantumMap) = M.positions
qubits(M::QuantumMap) = M.positions
kraus(M::QuantumMap) = M.kraus
nqubits(M::QuantumMap) = length(M.positions)
mat(::QuantumMap) = throw(MethodError(mat, (QuantumMap,)))

function invalidate!(M::QuantumMap)
    M.superop_cache = nothing
    M.pinv_cache = nothing
    return M
end

function superoperator(M::QuantumMap{T}) where {T<:Number}
    if M.superop_cache === nothing
        d = size(M.kraus[1], 1)
        S = zeros(T, d*d, d*d)
        for K in M.kraus
            S .+= kron(conj(K), K)
        end
        M.superop_cache = S
    end
    return M.superop_cache::Matrix{T}
end

function superoperator_pinv(M::QuantumMap{T}) where {T<:Number}
    if M.pinv_cache === nothing
        M.pinv_cache = pinv(superoperator(M))
    end
    return M.pinv_cache::Matrix{T}
end

Base.copy(M::QuantumMap{T}) where {T<:Number} =
    QuantumMap(copy(M.positions), [copy(K) for K in M.kraus]; elty=T, check_tp=false)
