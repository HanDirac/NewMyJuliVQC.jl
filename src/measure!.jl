#=
    measure!.jl

Computational-basis measurement with in-place collapse.

The implementation intentionally follows the thesis Chapter 3.3 measure!
philosophy: do not build projectors explicitly; instead exploit the LSB
indexing convention and block/stride traversal over the native data layout.
=#
using Random
using LinearAlgebra

function measure!(ψ::StateVector{T}, i::Integer; rng=Random.GLOBAL_RNG) where {T<:Number}
    n = nqubits(ψ)
    1 ≤ i ≤ n || throw(ArgumentError("qubit index $i out of range 1:$n"))
    data = ψ.data
    N = length(data)

    stride = 1 << (i - 1)
    block = stride << 1
    p1 = 0.0

    @inbounds for base = 0:block:(N - 1)
        for k = 0:(stride - 1)
            amp = data[base + stride + k + 1]
            p1 += real(amp * conj(amp))
        end
    end

    p0 = max(0.0, 1.0 - p1)
    b = rand(rng) < p1 ? 1 : 0
    pb = b == 1 ? p1 : p0
    if iszero(pb)
        b = 1 - b
        pb = 1.0
    end

    invnorm = inv(sqrt(pb))
    if b == 1
        @inbounds for base = 0:block:(N - 1)
            for k = 0:(stride - 1)
                data[base + k + 1] = zero(T)
                data[base + stride + k + 1] *= invnorm
            end
        end
    else
        @inbounds for base = 0:block:(N - 1)
            for k = 0:(stride - 1)
                data[base + k + 1] *= invnorm
                data[base + stride + k + 1] = zero(T)
            end
        end
    end
    return (b, pb)
end

function measure!(ρ::DensityMatrix{T}, i::Integer; rng=Random.GLOBAL_RNG) where {T<:Number}
    n = nqubits(ρ)
    1 ≤ i ≤ n || throw(ArgumentError("qubit index $i out of range 1:$n"))
    d = 1 << n
    M = reshape(ρ.data, d, d)

    stride = 1 << (i - 1)
    block = stride << 1

    p1 = 0.0
    @inbounds for base = 0:block:(d - 1)
        for k = 0:(stride - 1)
            idx = base + stride + k + 1
            p1 += real(M[idx, idx])
        end
    end

    p0 = max(0.0, 1.0 - p1)
    b = rand(rng) < p1 ? 1 : 0
    pb = b == 1 ? p1 : p0
    if iszero(pb)
        b = 1 - b
        pb = 1.0
    end

    invp = inv(pb)
    if b == 1
        @inbounds for rbase = 0:block:(d - 1), cbase = 0:block:(d - 1)
            for k = 0:(stride - 1), l = 0:(stride - 1)
                M[rbase + k + 1, cbase + l + 1] = zero(T)
                M[rbase + k + 1, cbase + stride + l + 1] = zero(T)
                M[rbase + stride + k + 1, cbase + l + 1] = zero(T)
                M[rbase + stride + k + 1, cbase + stride + l + 1] *= invp
            end
        end
    else
        @inbounds for rbase = 0:block:(d - 1), cbase = 0:block:(d - 1)
            for k = 0:(stride - 1), l = 0:(stride - 1)
                M[rbase + k + 1, cbase + l + 1] *= invp
                M[rbase + k + 1, cbase + stride + l + 1] = zero(T)
                M[rbase + stride + k + 1, cbase + l + 1] = zero(T)
                M[rbase + stride + k + 1, cbase + stride + l + 1] = zero(T)
            end
        end
    end
    return (b, pb)
end
