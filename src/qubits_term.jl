"""
    qubits_term.jl

Single operator term in a qubit Hamiltonian / observable.

The representation remains close to the original MyJuliVQC implementation:
a term is a coefficient times an ordered product of one-qubit operators.
"""
const _OP_MAPPING = Dict(
    "I" => ComplexF64[1 0; 0 1],
    "X" => ComplexF64[0 1; 1 0],
    "Y" => ComplexF64[0 -im; im 0],
    "Z" => ComplexF64[1 0; 0 -1],
    "+" => ComplexF64[0 1; 0 0],
    "-" => ComplexF64[0 0; 1 0],
    "u" => ComplexF64[1 0; 0 0],
    "d" => ComplexF64[0 0; 0 1],
    "0" => ComplexF64[1 0; 0 0],
    "1" => ComplexF64[0 0; 0 1],
)

_local_op(x::AbstractMatrix) = Matrix{ComplexF64}(x)
_local_op(x::AbstractString) = get(_OP_MAPPING, String(x)) do
    throw(ArgumentError("unsupported local operator label: $x"))
end

function _normalize_term(pos::Vector{Int}, ops::Vector)
    length(pos) == length(ops) || throw(ArgumentError("number of positions and local operators must match"))
    perm = sortperm(pos)
    return pos[perm], [_local_op(ops[i]) for i in perm]
end

struct QubitsTerm <: QuantumHamiltonian
    positions::Vector{Int}
    op::Vector{Matrix{ComplexF64}}
    coeff::Number
    function QubitsTerm(pos::Vector{Int}, ops::Vector, c::Number)
        p, o = _normalize_term(copy(pos), copy(ops))
        new(p, o, c)
    end
end

positions(t::QubitsTerm) = t.positions
oplist(t::QubitsTerm) = t.op
coeff(t::QubitsTerm) = t.coeff
nqubits(t::QubitsTerm) = isempty(t.positions) ? 0 : maximum(t.positions)

QubitsTerm(pos::Tuple, ops::Vector, c::Number) = QubitsTerm(collect(pos), ops, c)

function QubitsTerm(x::AbstractDict{Int}; coeff::Number=1.0)
    sites = Int[]
    ops = Any[]
    for (k, v) in x
        push!(sites, k)
        push!(ops, v)
    end
    return QubitsTerm(sites, ops, coeff)
end

QubitsTerm(x::Pair{Int,<:Union{AbstractString,AbstractMatrix}}...; coeff::Number=1.0) =
    QubitsTerm(Dict(x...); coeff=coeff)

Base.copy(t::QubitsTerm) = QubitsTerm(copy(t.positions), copy(t.op), t.coeff)
Base.isempty(t::QubitsTerm) = isempty(t.positions)
Base.adjoint(t::QubitsTerm) = QubitsTerm(copy(t.positions), [adjoint(M) for M in t.op], conj(t.coeff))
Base.:*(λ::Number, t::QubitsTerm) = QubitsTerm(copy(t.positions), copy(t.op), λ * t.coeff)
Base.:*(t::QubitsTerm, λ::Number) = λ * t

function Base.eltype(t::QubitsTerm)
    T = typeof(t.coeff)
    for M in t.op
        T = promote_type(T, eltype(M))
    end
    return T
end
