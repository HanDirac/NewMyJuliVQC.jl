"""
    gates.jl

Named gate constructors and parameterized-gate machinery for NewMyJuliVQC.

The public API remains source-compatible with MyJuliVQC: non-parameterized
constructors return `QuantumGate`, while parameterized constructors return a
lightweight builder-backed object when `isparas=true` and a plain
`QuantumGate` otherwise.

New in this rewrite: each supported parameterized gate carries an analytic
derivative rule. `gradient.jl` calls these derivative builders directly
instead of approximating local derivatives numerically.
"""
module Gates

using LinearAlgebra
using ..NewMyJuliVQC: QuantumPrimitive, QuantumGate
import ..NewMyJuliVQC: positions, qubits

_I2(::Type{T}) where {T} = Matrix{T}(I, 2, 2)
_phase(::Type{T}, θ) where {T} = exp((-zero(T) + im*one(T)) * T(θ))

mutable struct ParamOp{PT<:Number,MT<:Number,FB,FD} <: QuantumPrimitive
    positions::Vector{Int}
    params::Vector{PT}
    mask::BitVector
    build_local::FB
    deriv_local::FD
    gate_cache::Union{Nothing,QuantumGate{MT}}
    deriv_cache::Vector{Union{Nothing,Matrix{MT}}}
    dirty::Bool
end

function ParamOp(
    positions::AbstractVector{<:Integer},
    params::AbstractVector{PT},
    mask::AbstractVector{Bool},
    build_local::FB,
    deriv_local::FD,
    ::Type{MT},
) where {PT<:Number,MT<:Number,FB,FD}
    pos = collect(Int, positions)
    p = Vector{PT}(params)
    m = BitVector(mask)
    length(m) == length(p) || throw(ArgumentError("parameter mask length mismatch"))
    dcache = Vector{Union{Nothing,Matrix{MT}}}(undef, length(p))
    fill!(dcache, nothing)
    return ParamOp{PT,MT,FB,FD}(pos, p, m, build_local, deriv_local, nothing, dcache, true)
end

positions(op::ParamOp) = op.positions
qubits(op::ParamOp) = op.positions
parameters(op::ParamOp) = op.params
nparameters(op::ParamOp) = length(op.params)

function invalidate!(op::ParamOp)
    op.dirty = true
    op.gate_cache = nothing
    fill!(op.deriv_cache, nothing)
    return op
end

function instantiate(op::ParamOp{PT,MT}) where {PT<:Number,MT<:Number}
    if op.dirty || op.gate_cache === nothing
        U = Matrix{MT}(op.build_local(op.params))
        op.gate_cache = QuantumGate(op.positions, U; validate=false)
        fill!(op.deriv_cache, nothing)
        op.dirty = false
    end
    return op.gate_cache::QuantumGate{MT}
end

mat(op::ParamOp) = matrix(instantiate(op))
matrix(op::ParamOp) = instantiate(op).data

function local_derivative(op::ParamOp{PT,MT}, k::Int) where {PT<:Number,MT<:Number}
    1 ≤ k ≤ length(op.params) || throw(BoundsError(op.params, k))
    D = op.deriv_cache[k]
    if D === nothing
        Dnew = Matrix{MT}(op.deriv_local(op.params, k))
        op.deriv_cache[k] = Dnew
        return Dnew
    end
    return D
end

Base.copy(op::ParamOp{PT,MT}) where {PT<:Number,MT<:Number} =
    ParamOp(copy(op.positions), copy(op.params), copy(op.mask), op.build_local, op.deriv_local, MT)

function _normalized_params(paras)
    paras isa AbstractVector && return collect(paras)
    paras isa Tuple && return collect(paras)
    return [paras]
end

function _normalized_mask(isparas, n::Int)
    if isparas isa Bool
        return BitVector(fill(isparas, n))
    else
        mask = BitVector(isparas)
        length(mask) == n || throw(ArgumentError("isparas length mismatch"))
        return mask
    end
end

function _paramify(::Type{MT}, positions, paras, isparas, build_local, deriv_local) where {MT<:Number}
    p0 = _normalized_params(paras)
    mask = _normalized_mask(isparas, length(p0))
    if any(mask)
        PT = promote_type(map(typeof, p0)...)
        return ParamOp(collect(Int, positions), PT.(p0), mask, build_local, deriv_local, MT)
    else
        return QuantumGate(positions, Matrix{MT}(build_local(p0)); validate=false)
    end
end

function CONTROLGate(ctrl::Int, tgt::Int; U::AbstractMatrix{S}, elty::Type=ComplexF64) where {S}
    T = elty
    M = T[
        1 0 0 0;
        0 U[1,1] 0 U[1,2];
        0 0 1 0;
        0 U[2,1] 0 U[2,2]
    ]
    return QuantumGate((ctrl, tgt), M; validate=false)
end

CONTROLGate(pos::Tuple{Int,Int}; U::AbstractMatrix{S}, elty::Type=ComplexF64) where {S} =
    CONTROLGate(pos[1], pos[2]; U=U, elty=elty)

function CONTROLCONTROLGate(c1::Int, c2::Int, tgt::Int; U::AbstractMatrix{S}, elty::Type=ComplexF64) where {S}
    T = elty
    M = Matrix{T}(I, 8, 8)
    M[4,4] = U[1,1]
    M[8,8] = U[2,2]
    M[4,8] = U[1,2]
    M[8,4] = U[2,1]
    return QuantumGate((c1, c2, tgt), M; validate=false)
end

CONTROLCONTROLGate(pos::Tuple{Int,Int,Int}; U::AbstractMatrix{S}, elty::Type=ComplexF64) where {S} =
    CONTROLCONTROLGate(pos[1], pos[2], pos[3]; U=U, elty=elty)

XGate(n::Int; T::Type=ComplexF64) = QuantumGate((n,), T[0 1; 1 0]; validate=false)
YGate(n::Int; T::Type=ComplexF64) = QuantumGate((n,), T[0 -im; im 0]; validate=false)
ZGate(n::Int; T::Type=ComplexF64) = QuantumGate((n,), T[1 0; 0 -1]; validate=false)
HGate(n::Int; T::Type=ComplexF64) = QuantumGate((n,), (inv(sqrt(T(2)))) * T[1 1; 1 -1]; validate=false)
SGate(n::Int; T::Type=ComplexF64) = QuantumGate((n,), T[1 0; 0 im]; validate=false)
TGate(n::Int; T::Type=ComplexF64) = QuantumGate((n,), T[1 0; 0 _phase(T, π/4)]; validate=false)
sqrtXGate(n::Int; T::Type=ComplexF64) = QuantumGate((n,), (T(1)/2) * T[1+im 1-im; 1-im 1+im]; validate=false)
sqrtYGate(n::Int; T::Type=ComplexF64) = QuantumGate((n,), (T(1)/2) * T[1+im -1-im; 1+im 1+im]; validate=false)

XGate(pos::Tuple{Int}; T::Type=ComplexF64) = XGate(pos[1]; T=T)
YGate(pos::Tuple{Int}; T::Type=ComplexF64) = YGate(pos[1]; T=T)
ZGate(pos::Tuple{Int}; T::Type=ComplexF64) = ZGate(pos[1]; T=T)
HGate(pos::Tuple{Int}; T::Type=ComplexF64) = HGate(pos[1]; T=T)
SGate(pos::Tuple{Int}; T::Type=ComplexF64) = SGate(pos[1]; T=T)
TGate(pos::Tuple{Int}; T::Type=ComplexF64) = TGate(pos[1]; T=T)
sqrtXGate(pos::Tuple{Int}; T::Type=ComplexF64) = sqrtXGate(pos[1]; T=T)
sqrtYGate(pos::Tuple{Int}; T::Type=ComplexF64) = sqrtYGate(pos[1]; T=T)

function _rx_matrix(::Type{T}, θ) where {T}
    c = cos(T(θ)/2)
    s = sin(T(θ)/2)
    return T[c -im*s; -im*s c]
end

function _drx_matrix(::Type{T}, θ) where {T}
    c = cos(T(θ)/2)
    s = sin(T(θ)/2)
    return T[-s/2 -im*c/2; -im*c/2 -s/2]
end

function _ry_matrix(::Type{T}, θ) where {T}
    c = cos(T(θ)/2)
    s = sin(T(θ)/2)
    return T[c -s; s c]
end

function _dry_matrix(::Type{T}, θ) where {T}
    c = cos(T(θ)/2)
    s = sin(T(θ)/2)
    return T[-s/2 -c/2; c/2 -s/2]
end

function _rz_matrix(::Type{T}, θ) where {T}
    return T[_phase(T, -T(θ)/2) 0; 0 _phase(T, T(θ)/2)]
end

function _drz_matrix(::Type{T}, θ) where {T}
    e0 = _phase(T, -T(θ)/2)
    e1 = _phase(T,  T(θ)/2)
    return T[(-im/2) * e0 0; 0 (im/2) * e1]
end

function RxGate(n::Int, θ=0.0; T::Type=ComplexF64, isparas=false)
    build_local = p -> _rx_matrix(T, p[1])
    deriv_local = (p, k) -> (k == 1 ? _drx_matrix(T, p[1]) : zeros(T, 2, 2))
    return _paramify(T, (n,), θ, isparas, build_local, deriv_local)
end

function RyGate(n::Int, θ=0.0; T::Type=ComplexF64, isparas=false)
    build_local = p -> _ry_matrix(T, p[1])
    deriv_local = (p, k) -> (k == 1 ? _dry_matrix(T, p[1]) : zeros(T, 2, 2))
    return _paramify(T, (n,), θ, isparas, build_local, deriv_local)
end

function RzGate(n::Int, θ=0.0; T::Type=ComplexF64, isparas=false)
    build_local = p -> _rz_matrix(T, p[1])
    deriv_local = (p, k) -> (k == 1 ? _drz_matrix(T, p[1]) : zeros(T, 2, 2))
    return _paramify(T, (n,), θ, isparas, build_local, deriv_local)
end

RxGate(pos::Tuple{Int}, θ=0.0; T::Type=ComplexF64, isparas=false) = RxGate(pos[1], θ; T=T, isparas=isparas)
RyGate(pos::Tuple{Int}, θ=0.0; T::Type=ComplexF64, isparas=false) = RyGate(pos[1], θ; T=T, isparas=isparas)
RzGate(pos::Tuple{Int}, θ=0.0; T::Type=ComplexF64, isparas=false) = RzGate(pos[1], θ; T=T, isparas=isparas)

function _controlled_from_target(::Type{T}, U::AbstractMatrix) where {T}
    return T[
        1 0 0 0;
        0 U[1,1] 0 U[1,2];
        0 0 1 0;
        0 U[2,1] 0 U[2,2]
    ]
end

function CRxGate(ctrl::Int, tgt::Int, θ=0.0; T::Type=ComplexF64, isparas=false)
    build_local = p -> _controlled_from_target(T, _rx_matrix(T, p[1]))
    deriv_local = (p, k) -> begin
        if k == 1
            dU = _drx_matrix(T, p[1])
            T[
                0 0 0 0;
                0 dU[1,1] 0 dU[1,2];
                0 0 0 0;
                0 dU[2,1] 0 dU[2,2]
            ]
        else
            zeros(T, 4, 4)
        end
    end
    return _paramify(T, (ctrl, tgt), θ, isparas, build_local, deriv_local)
end

function CRyGate(ctrl::Int, tgt::Int, θ=0.0; T::Type=ComplexF64, isparas=false)
    build_local = p -> _controlled_from_target(T, _ry_matrix(T, p[1]))
    deriv_local = (p, k) -> begin
        if k == 1
            dU = _dry_matrix(T, p[1])
            T[
                0 0 0 0;
                0 dU[1,1] 0 dU[1,2];
                0 0 0 0;
                0 dU[2,1] 0 dU[2,2]
            ]
        else
            zeros(T, 4, 4)
        end
    end
    return _paramify(T, (ctrl, tgt), θ, isparas, build_local, deriv_local)
end

function CRzGate(ctrl::Int, tgt::Int, θ=0.0; T::Type=ComplexF64, isparas=false)
    build_local = p -> _controlled_from_target(T, _rz_matrix(T, p[1]))
    deriv_local = (p, k) -> begin
        if k == 1
            dU = _drz_matrix(T, p[1])
            T[
                0 0 0 0;
                0 dU[1,1] 0 dU[1,2];
                0 0 0 0;
                0 dU[2,1] 0 dU[2,2]
            ]
        else
            zeros(T, 4, 4)
        end
    end
    return _paramify(T, (ctrl, tgt), θ, isparas, build_local, deriv_local)
end

CRxGate(pos::Tuple{Int,Int}, θ=0.0; T::Type=ComplexF64, isparas=false) = CRxGate(pos[1], pos[2], θ; T=T, isparas=isparas)
CRyGate(pos::Tuple{Int,Int}, θ=0.0; T::Type=ComplexF64, isparas=false) = CRyGate(pos[1], pos[2], θ; T=T, isparas=isparas)
CRzGate(pos::Tuple{Int,Int}, θ=0.0; T::Type=ComplexF64, isparas=false) = CRzGate(pos[1], pos[2], θ; T=T, isparas=isparas)

SWAPGate(q1::Int, q2::Int; T::Type=ComplexF64) = QuantumGate((q1, q2), T[1 0 0 0; 0 0 1 0; 0 1 0 0; 0 0 0 1]; validate=false)
iSWAPGate(q1::Int, q2::Int; T::Type=ComplexF64) = QuantumGate((q1, q2), T[1 0 0 0; 0 0 im 0; 0 im 0 0; 0 0 0 1]; validate=false)
CNOTGate(q1::Int, q2::Int; T::Type=ComplexF64) = QuantumGate((q1, q2), T[1 0 0 0; 0 0 0 1; 0 0 1 0; 0 1 0 0]; validate=false)
CZGate(q1::Int, q2::Int; T::Type=ComplexF64) = QuantumGate((q1, q2), T[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 -1]; validate=false)

SWAPGate(pos::Tuple{Int,Int}; T::Type=ComplexF64) = SWAPGate(pos[1], pos[2]; T=T)
iSWAPGate(pos::Tuple{Int,Int}; T::Type=ComplexF64) = iSWAPGate(pos[1], pos[2]; T=T)
CNOTGate(pos::Tuple{Int,Int}; T::Type=ComplexF64) = CNOTGate(pos[1], pos[2]; T=T)
CZGate(pos::Tuple{Int,Int}; T::Type=ComplexF64) = CZGate(pos[1], pos[2]; T=T)

function TOFFOLIGate(c1::Int, c2::Int, tgt::Int; T::Type=ComplexF64)
    M = Matrix{T}(I, 8, 8)
    M[4,4] = 0
    M[8,8] = 0
    M[4,8] = 1
    M[8,4] = 1
    return QuantumGate((c1, c2, tgt), M; validate=false)
end

function FREDKINGate(ctrl::Int, tgt1::Int, tgt2::Int; T::Type=ComplexF64)
    M = T[
        1 0 0 0 0 0 0 0;
        0 1 0 0 0 0 0 0;
        0 0 1 0 0 0 0 0;
        0 0 0 0 0 1 0 0;
        0 0 0 0 1 0 0 0;
        0 0 0 1 0 0 0 0;
        0 0 0 0 0 0 1 0;
        0 0 0 0 0 0 0 1
    ]
    return QuantumGate((ctrl, tgt1, tgt2), M; validate=false)
end

TOFFOLIGate(pos::Tuple{Int,Int,Int}; T::Type=ComplexF64) = TOFFOLIGate(pos[1], pos[2], pos[3]; T=T)
FREDKINGate(pos::Tuple{Int,Int,Int}; T::Type=ComplexF64) = FREDKINGate(pos[1], pos[2], pos[3]; T=T)

function _fsim_matrix(::Type{T}, θ, ϕ) where {T}
    c = cos(T(θ))
    s = sin(T(θ))
    return T[
        1 0 0 0;
        0 c -im*s 0;
        0 -im*s c 0;
        0 0 0 _phase(T, -ϕ)
    ]
end

function _dfsim_dθ(::Type{T}, θ, ϕ) where {T}
    s = sin(T(θ))
    c = cos(T(θ))
    return T[
        0 0 0 0;
        0 -s -im*c 0;
        0 -im*c -s 0;
        0 0 0 0
    ]
end

function _dfsim_dϕ(::Type{T}, θ, ϕ) where {T}
    e = _phase(T, -ϕ)
    return T[
        0 0 0 0;
        0 0 0 0;
        0 0 0 0;
        0 0 0 -im*e
    ]
end

function FSIMGate(q1::Int, q2::Int, θ=0.0, ϕ=0.0; T::Type=ComplexF64, isparas=[false, false])
    build_local = p -> _fsim_matrix(T, p[1], p[2])
    deriv_local = (p, k) -> begin
        if k == 1
            _dfsim_dθ(T, p[1], p[2])
        elseif k == 2
            _dfsim_dϕ(T, p[1], p[2])
        else
            zeros(T, 4, 4)
        end
    end
    return _paramify(T, (q1, q2), (θ, ϕ), isparas, build_local, deriv_local)
end

FSIMGate(pos::Tuple{Int,Int}, θ=0.0, ϕ=0.0; T::Type=ComplexF64, isparas=[false, false]) =
    FSIMGate(pos[1], pos[2], θ, ϕ; T=T, isparas=isparas)

export ParamOp, instantiate, local_derivative, invalidate!
export XGate, YGate, ZGate, HGate, SGate, TGate, sqrtXGate, sqrtYGate
export RxGate, RyGate, RzGate, CRxGate, CRyGate, CRzGate
export SWAPGate, iSWAPGate, CNOTGate, CZGate
export TOFFOLIGate, FREDKINGate, CONTROLGate, CONTROLCONTROLGate
export FSIMGate

end

