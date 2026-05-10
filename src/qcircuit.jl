#=
    qcircuit.jl

Lightweight circuit container.

The public API remains intentionally simple: a circuit is an ordered list of
operations, and nested circuits are flattened at construction time so that the
execution kernels can work with a compact, type-stable storage vector.
=#
using .Gates: ParamOp

const CircuitElement = Union{QuantumGate, QuantumMap, ParamOp}

struct QCircuit <: QuantumOperation
    operations::Vector{CircuitElement}
end

QCircuit() = QCircuit(CircuitElement[])

function QCircuit(xs::AbstractVector; flatten::Bool=true)
    if flatten
        out = CircuitElement[]
        for x in xs
            _flatten_push!(out, x)
        end
        return QCircuit(out)
    else
        return QCircuit(CircuitElement[xs...])
    end
end

QCircuit(x::CircuitElement) = QCircuit(CircuitElement[x])
QCircuit(x::QCircuit) = copy(x)
QCircuit(x1::Union{CircuitElement,QCircuit}, x2::Union{CircuitElement,QCircuit}, xs::Vararg{Union{CircuitElement,QCircuit}}) =
    QCircuit(Any[x1, x2, xs...])

function _flatten_push!(out::Vector{CircuitElement}, x)
    if x isa QCircuit
        for y in x.operations
            _flatten_push!(out, y)
        end
    elseif x isa CircuitElement
        push!(out, x)
    else
        throw(ArgumentError("unsupported circuit element of type $(typeof(x))"))
    end
    return out
end

Base.length(c::QCircuit) = length(c.operations)
Base.getindex(c::QCircuit, i::Int) = c.operations[i]
Base.iterate(c::QCircuit, st...) = iterate(c.operations, st...)
Base.push!(c::QCircuit, x) = (_flatten_push!(c.operations, x); c)
Base.copy(c::QCircuit) = QCircuit(copy(c.operations); flatten=false)

function nqubits(c::QCircuit)
    isempty(c) && return 0
    qmax = 0
    for op in c.operations
        for q in positions(op)
            qmax = max(qmax, q)
        end
    end
    return qmax
end
