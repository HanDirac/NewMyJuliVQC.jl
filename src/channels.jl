"""
    channels.jl

Built-in single-qubit noise channels.

The chapter-3 public API is preserved: channels are still thin named wrappers
over the generic `QuantumMap(positions, kraus)` abstraction, and they do not
introduce trainable parameters.
"""
module Channels

using LinearAlgebra
using ..NewMyJuliVQC: QuantumMap

function AmplitudeDamping(pos::Integer; γ, elty::Type=ComplexF64, check_tp::Bool=true)
    0 ≤ γ ≤ 1 || throw(ArgumentError("γ must be in [0,1]"))
    T = elty
    K0 = T[1 0; 0 sqrt(T(1) - T(γ))]
    K1 = T[0 sqrt(T(γ)); 0 0]
    return QuantumMap(pos, (K0, K1); elty=T, check_tp=check_tp)
end

function PhaseDamping(pos::Integer; γ, elty::Type=ComplexF64, check_tp::Bool=true)
    0 ≤ γ ≤ 1 || throw(ArgumentError("γ must be in [0,1]"))
    T = elty
    K0 = T[1 0; 0 sqrt(T(1) - T(γ))]
    K1 = T[0 0; 0 sqrt(T(γ))]
    return QuantumMap(pos, (K0, K1); elty=T, check_tp=check_tp)
end

function Depolarizing(pos::Integer; p, elty::Type=ComplexF64, check_tp::Bool=true)
    0 ≤ p ≤ 1 || throw(ArgumentError("p must be in [0,1]"))
    T = elty
    I2 = Matrix{T}(I, 2, 2)
    X = T[0 1; 1 0]
    Y = T[0 -im; im 0]
    Z = T[1 0; 0 -1]
    a0 = sqrt(T(1) - T(p))
    a  = sqrt(T(p) / T(3))
    return QuantumMap(pos, (a0 .* I2, a .* X, a .* Y, a .* Z); elty=T, check_tp=check_tp)
end

export AmplitudeDamping, PhaseDamping, Depolarizing

end
