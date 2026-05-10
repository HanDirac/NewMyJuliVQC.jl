#=
    densitymatrix.jl

Mixed-state storage for NewMyJuliVQC.

This file preserves the Chapter 3.1 constraint that an n-qubit mixed state is
stored as a length-2^(2n) one-dimensional array in column-major order. The
storage is simultaneously interpretable as:

* a `2^n × 2^n` density matrix in column-major layout;
* a rank-`2n` tensor whose first `n` logical indices correspond to the ket
  side and whose last `n` logical indices correspond to the bra side.
=#
using LinearAlgebra

struct DensityMatrix{T<:Number}
    data::Vector{T}
    function DensityMatrix{T}(data::Vector{T}) where {T<:Number}
        L = length(data)
        ispow2(L) || throw(ArgumentError("DensityMatrix length must be a power of 2; got $L"))
        n2 = trailing_zeros(L)
        iseven(n2) || throw(ArgumentError("DensityMatrix length must be 2^(2n); got $L"))
        new{T}(data)
    end
end

Base.length(ρ::DensityMatrix) = length(ρ.data)
Base.size(ρ::DensityMatrix) = (length(ρ.data),)
Base.eltype(::Type{DensityMatrix{T}}) where {T} = T
Base.eltype(ρ::DensityMatrix{T}) where {T} = T
Base.IndexStyle(::Type{<:DensityMatrix}) = IndexLinear()
Base.getindex(ρ::DensityMatrix, i::Int) = ρ.data[i]
Base.setindex!(ρ::DensityMatrix, v, i::Int) = (ρ.data[i] = v)
Base.copy(ρ::DensityMatrix{T}) where {T} = DensityMatrix{T}(copy(ρ.data))

function nqubits(ρ::DensityMatrix)
    return trailing_zeros(length(ρ)) >>> 1
end

function matview(ρ::DensityMatrix)
    d = 1 << nqubits(ρ)
    return reshape(ρ.data, d, d)
end

function DensityMatrix{T}(n::Integer) where {T<:Number}
    n ≥ 0 || throw(ArgumentError("number of qubits must be nonnegative"))
    d = 1 << n
    M = zeros(T, d, d)
    M[1, 1] = one(T)
    return DensityMatrix{T}(vec(M))
end

DensityMatrix(n::Integer) = DensityMatrix{ComplexF64}(n)
DensityMatrix(::Type{T}, n::Integer) where {T<:Number} = DensityMatrix{T}(n)

function DensityMatrix(
    data::AbstractVector{T};
    validate::Bool=false,
    normalize_trace::Bool=false,
) where {T<:Number}
    v = Vector{T}(data)
    ispow2(length(v)) || throw(ArgumentError("DensityMatrix vector length must be a power of 2"))
    n2 = trailing_zeros(length(v))
    iseven(n2) || throw(ArgumentError("DensityMatrix vector length must be 2^(2n)"))
    if validate || normalize_trace
        d = 1 << (n2 >>> 1)
        M = reshape(v, d, d)
        if normalize_trace
            trρ = tr(M)
            iszero(trρ) || (M ./= trρ)
        end
        if validate
            isapprox(M, M'; atol=1e-10, rtol=0) || throw(ArgumentError("density matrix is not Hermitian"))
            vals = eigvals(Hermitian(M))
            minimum(real.(vals)) ≥ -1e-12 || throw(ArgumentError("density matrix is not positive semidefinite"))
            isapprox(real(tr(M)), 1.0; atol=1e-10, rtol=0) || throw(ArgumentError("density matrix trace is not approximately 1"))
        end
        v = vec(M)
    end
    return DensityMatrix{T}(v)
end

function DensityMatrix(
    data::AbstractMatrix{T};
    validate::Bool=false,
    normalize_trace::Bool=false,
) where {T<:Number}
    size(data, 1) == size(data, 2) || throw(ArgumentError("density matrix must be square"))
    d = size(data, 1)
    ispow2(d) || throw(ArgumentError("density matrix dimension must be a power of 2"))
    M = Matrix{T}(data)
    if normalize_trace
        trρ = tr(M)
        iszero(trρ) || (M ./= trρ)
    end
    if validate
        isapprox(M, M'; atol=1e-10, rtol=0) || throw(ArgumentError("density matrix is not Hermitian"))
        vals = eigvals(Hermitian(M))
        minimum(real.(vals)) ≥ -1e-12 || throw(ArgumentError("density matrix is not positive semidefinite"))
        isapprox(real(tr(M)), 1.0; atol=1e-10, rtol=0) || throw(ArgumentError("density matrix trace is not approximately 1"))
    end
    return DensityMatrix{T}(vec(M))
end

DensityMatrix(::Type{T}, data::AbstractVector) where {T<:Number} =
    DensityMatrix(Vector{T}(data))

DensityMatrix(::Type{T}, data::AbstractMatrix) where {T<:Number} =
    DensityMatrix(Matrix{T}(data))
