#=
    apply.jl

Core state-evolution kernels for NewMyJuliVQC.

Performance strategy:

* preserve the thesis Chapter 3.3 Schrödinger-style tensor-contraction logic;
* cache position-dependent gather/scatter plans;
* avoid forming `kron(conj(U), U)` for density-matrix unitary gates;
* use unrolled small-panel kernels for `2×2`, `4×4`, and `8×8` local matrices;
* route large local multiplies through `mul!`, so an external BLAS backend
  such as `MKL.jl` can accelerate them automatically;
* when `LoopVectorization.jl` is available, the generic panel kernel upgrades
  to a `@turbo` loop without creating a hard dependency.
=#
using LinearAlgebra
using .Gates: ParamOp, instantiate

struct _ApplyPlan
    nlogical::Int
    positions::Vector{Int}
    strides::Vector{Int}
    other_strides::Vector{Int}
    offs::Vector{Int}
    dloc::Int
    drest::Int
    panel::Int
end

const _APPLY_PLAN_CACHE = Dict{Tuple{Int,Tuple{Vararg{Int}}},_ApplyPlan}()
const _APPLY_PLAN_CACHE_LOCK = ReentrantLock()

_plan_key(nlogical::Int, positions::AbstractVector{<:Integer}) =
    (nlogical, Tuple(Int.(positions)))

function _make_apply_plan(nlogical::Int, positions::AbstractVector{<:Integer})
    pos = collect(Int, positions)
    m = length(pos)
    all(1 .<= pos .<= nlogical) || throw(ArgumentError("positions out of range for a $nlogical-logical-qubit vector"))
    strides = [1 << (p - 1) for p in pos]
    other_positions = setdiff(collect(1:nlogical), pos)
    other_strides = [1 << (p - 1) for p in other_positions]
    dloc = 1 << m
    drest = 1 << (nlogical - m)
    offs = Vector{Int}(undef, dloc)
    @inbounds for t in 0:(dloc - 1)
        off = 1
        bits = t
        for k in 1:m
            if (bits & 0x1) == 0x1
                off += strides[k]
            end
            bits >>= 1
        end
        offs[t + 1] = off
    end
    return _ApplyPlan(nlogical, pos, strides, other_strides, offs, dloc, drest, min(8, max(1, drest)))
end

function _get_apply_plan(nlogical::Int, positions::AbstractVector{<:Integer})
    key = _plan_key(nlogical, positions)
    lock(_APPLY_PLAN_CACHE_LOCK)
    try
        return get!(_APPLY_PLAN_CACHE, key) do
            _make_apply_plan(nlogical, positions)
        end
    finally
        unlock(_APPLY_PLAN_CACHE_LOCK)
    end
end

@inline function _scatter_bits(r::Int, other_strides::Vector{Int})
    base = 0
    bits = r
    @inbounds for s in other_strides
        if (bits & 0x1) == 0x1
            base += s
        end
        bits >>= 1
    end
    return base
end

@inline function _fill_panel_bases!(bases::Vector{Int}, start_r::Int, B::Int, other_strides::Vector{Int})
    @inbounds for j in 1:B
        bases[j] = _scatter_bits(start_r + j - 1, other_strides)
    end
    return nothing
end

@inline function _gather_panel!(panel::AbstractMatrix, data::AbstractVector, bases::Vector{Int}, offs::Vector{Int}, dloc::Int, B::Int)
    @inbounds for j in 1:B
        base = bases[j]
        for t in 1:dloc
            panel[t, j] = data[base + offs[t]]
        end
    end
    return nothing
end

@inline function _scatter_panel!(data::AbstractVector, panel::AbstractMatrix, bases::Vector{Int}, offs::Vector{Int}, dloc::Int, B::Int)
    @inbounds for j in 1:B
        base = bases[j]
        for t in 1:dloc
            data[base + offs[t]] = panel[t, j]
        end
    end
    return nothing
end

@generated function _matmul_small_panel!(
    Y::AbstractMatrix{T},
    U::AbstractMatrix{T},
    X::AbstractMatrix{T},
    ::Val{N},
    B::Int,
) where {T,N}
    assigns = Expr[]
    for i in 1:N
        rhs = nothing
        for k in 1:N
            term = :(U[$i, $k] * X[$k, j])
            rhs = rhs === nothing ? term : :($rhs + $term)
        end
        push!(assigns, :(Y[$i, j] = $rhs))
    end
    return quote
        @inbounds for j in 1:B
            $(assigns...)
        end
        return Y
    end
end

if NewMyJuliVQC.has_loopvectorization()
    @eval begin
        function _matmul_panel_generic!(Y::AbstractMatrix{T}, U::AbstractMatrix{T}, X::AbstractMatrix{T}, B::Int) where {T<:Number}
            dloc = size(U, 1)
            @inbounds for j in 1:B
                LoopVectorization.@turbo for i in 1:dloc
                    acc = zero(T)
                    for k in 1:dloc
                        acc += U[i, k] * X[k, j]
                    end
                    Y[i, j] = acc
                end
            end
            return Y
        end
    end
else
    function _matmul_panel_generic!(Y::AbstractMatrix{T}, U::AbstractMatrix{T}, X::AbstractMatrix{T}, B::Int) where {T<:Number}
        dloc = size(U, 1)
        @inbounds for j in 1:B
            for i in 1:dloc
                acc = zero(T)
                @simd for k in 1:dloc
                    acc += U[i, k] * X[k, j]
                end
                Y[i, j] = acc
            end
        end
        return Y
    end
end

function _panelmul!(Y::AbstractMatrix{T}, U::AbstractMatrix{T}, X::AbstractMatrix{T}, B::Int) where {T<:Number}
    dloc = size(U, 1)
    if dloc == 1
        @inbounds for j in 1:B
            Y[1, j] = U[1, 1] * X[1, j]
        end
        return Y
    elseif dloc == 2
        return _matmul_small_panel!(Y, U, X, Val(2), B)
    elseif dloc == 4
        return _matmul_small_panel!(Y, U, X, Val(4), B)
    elseif dloc == 8
        return _matmul_small_panel!(Y, U, X, Val(8), B)
    elseif dloc >= 16
        @views mul!(Y[:, 1:B], U, X[:, 1:B])
        return Y
    else
        return _matmul_panel_generic!(Y, U, X, B)
    end
end

function _apply_local_matrix!(data::Vector{T}, nlogical::Int, positions::AbstractVector{<:Integer}, U::AbstractMatrix) where {T<:Number}
    plan = _get_apply_plan(nlogical, positions)
    size(U, 1) == plan.dloc || throw(ArgumentError("local matrix size does not match the requested positions"))
    size(U, 1) == size(U, 2) || throw(ArgumentError("local matrix must be square"))

    Uloc = Matrix{T}(U)
    X = Matrix{T}(undef, plan.dloc, plan.panel)
    Y = similar(X)
    bases = Vector{Int}(undef, plan.panel)

    r0 = 0
    while r0 < plan.drest
        B = min(plan.panel, plan.drest - r0)
        _fill_panel_bases!(bases, r0, B, plan.other_strides)
        _gather_panel!(X, data, bases, plan.offs, plan.dloc, B)
        _panelmul!(Y, Uloc, X, B)
        _scatter_panel!(data, Y, bases, plan.offs, plan.dloc, B)
        r0 += B
    end
    return data
end

function apply!(circ::QCircuit, ψ::StateVector)
    n = nqubits(ψ)
    for (i, op) in enumerate(circ.operations)
        if op isa QuantumMap
            throw(ArgumentError("apply!(StateVector, ...) only supports noiseless circuits; found QuantumMap at position $i"))
        elseif op isa ParamOp
            gate = instantiate(op)
            _apply_local_matrix!(ψ.data, n, gate.positions, gate.data)
        else
            _apply_local_matrix!(ψ.data, n, op.positions, op.data)
        end
    end
    return ψ
end

function _apply_density_gate_unitary!(data::Vector{T}, n::Int, pos::AbstractVector{<:Integer}, U::AbstractMatrix) where {T<:Number}
    nlogical = 2n
    _apply_local_matrix!(data, nlogical, pos, Matrix{T}(U))
    _apply_local_matrix!(data, nlogical, n .+ collect(Int, pos), Matrix{T}(conj(U)))
    return data
end

function _apply_density_gate_inverse!(data::Vector{T}, n::Int, pos::AbstractVector{<:Integer}, U::AbstractMatrix) where {T<:Number}
    nlogical = 2n
    _apply_local_matrix!(data, nlogical, pos, Matrix{T}(adjoint(U)))
    _apply_local_matrix!(data, nlogical, n .+ collect(Int, pos), Matrix{T}(transpose(U)))
    return data
end

function _apply_density_gate_adjoint!(data::Vector{T}, n::Int, pos::AbstractVector{<:Integer}, U::AbstractMatrix) where {T<:Number}
    return _apply_density_gate_inverse!(data, n, pos, U)
end

function _apply_density_map!(data::Vector{T}, n::Int, M::QuantumMap) where {T<:Number}
    pos2 = vcat(M.positions, n .+ M.positions)
    _apply_local_matrix!(data, 2n, pos2, Matrix{T}(superoperator(M)))
    return data
end

function apply!(circ::QCircuit, ρ::DensityMatrix)
    n = nqubits(ρ)
    for op in circ.operations
        if op isa ParamOp
            gate = instantiate(op)
            _apply_density_gate_unitary!(ρ.data, n, gate.positions, gate.data)
        elseif op isa QuantumGate
            _apply_density_gate_unitary!(ρ.data, n, op.positions, op.data)
        else
            _apply_density_map!(ρ.data, n, op)
        end
    end
    return ρ
end

function apply(circ::QCircuit, ψ::StateVector)
    out = copy(ψ)
    apply!(circ, out)
    return out
end

function apply(circ::QCircuit, ρ::DensityMatrix)
    out = copy(ρ)
    apply!(circ, out)
    return out
end

Base.:*(circ::QCircuit, ψ::StateVector) = apply(circ, ψ)
Base.:*(circ::QCircuit, ρ::DensityMatrix) = apply(circ, ρ)
