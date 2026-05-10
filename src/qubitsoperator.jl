"""
    qubitsoperator.jl

Sum-of-terms observable / Hamiltonian container.
"""
struct QubitsOperator <: QuantumHamiltonian
    terms::Vector{QubitsTerm}
    function QubitsOperator(terms::AbstractVector{<:QubitsTerm})
        new(QubitsTerm[terms...])
    end
end

QubitsOperator() = QubitsOperator(QubitsTerm[])
QubitsOperator(ts::QubitsTerm...) = QubitsOperator(collect(ts))
QubitsOperator(ts::AbstractVector) = QubitsOperator(QubitsTerm[ts...])

Base.length(op::QubitsOperator) = length(op.terms)
Base.isempty(op::QubitsOperator) = isempty(op.terms)
Base.getindex(op::QubitsOperator, i::Int) = op.terms[i]
Base.iterate(op::QubitsOperator, st=1) = st > length(op) ? nothing : (op[st], st + 1)
Base.copy(op::QubitsOperator) = QubitsOperator(copy(op.terms))
Base.push!(op::QubitsOperator, t::QubitsTerm) = (push!(op.terms, t); op)
Base.eltype(::Type{QubitsOperator}) = QubitsTerm
Base.eltype(::QubitsOperator) = QubitsTerm
Base.adjoint(op::QubitsOperator) = QubitsOperator([adjoint(t) for t in op.terms])
Base.:+(A::QubitsOperator, B::QubitsOperator) = QubitsOperator(vcat(A.terms, B.terms))
Base.:*(λ::Number, op::QubitsOperator) = QubitsOperator([λ * t for t in op.terms])
Base.:*(op::QubitsOperator, λ::Number) = λ * op

function nqubits(op::QubitsOperator)
    isempty(op) && return 0
    qmax = 0
    for t in op.terms
        qmax = max(qmax, nqubits(t))
    end
    return qmax
end

function Base.show(io::IO, op::QubitsOperator)
    print(io, "QubitsOperator($(length(op)) term(s))")
end

function numeric_eltype(op::QubitsOperator)
    isempty(op) && return ComplexF64
    T = Base.eltype(op.terms[1])
    for t in op.terms[2:end]
        T = promote_type(T, Base.eltype(t))
    end
    return T
end

_term_key(t::QubitsTerm) = (
    Tuple(t.positions),
    Tuple(Tuple(vec(M)) for M in t.op),
)

function simplify!(op::QubitsOperator)
    isempty(op) && return op
    merged = Dict{Any,Number}()
    exemplar = Dict{Any,QubitsTerm}()
    for t in op.terms
        key = _term_key(t)
        merged[key] = get(merged, key, zero(typeof(t.coeff))) + t.coeff
        exemplar[key] = t
    end
    empty!(op.terms)
    for (key, c) in merged
        t = exemplar[key]
        push!(op.terms, QubitsTerm(copy(t.positions), copy(t.op), c))
    end
    return op
end
