#=
    expectation.jl

Expectation-value evaluation for pure and mixed states.

The implementation follows thesis Chapter 3.4:

* do not build the full `2^n × 2^n` observable;
* simplify the operator term list first;
* for each term, build only the small local matrix `O_loc`;
* reuse the same local-application kernel family as circuit evolution.
=#
using LinearAlgebra

function _kron_many(mats::AbstractVector{<:AbstractMatrix})
    length(mats) ≥ 1 || throw(ArgumentError("_kron_many requires at least one matrix"))
    out = Matrix(mats[1])
    @inbounds for k in 2:length(mats)
        out = kron(mats[k], out)
    end
    return out
end

function _trace_from_vec(v::AbstractVector, n::Int)
    d = 1 << n
    step = d + 1
    s = zero(eltype(v))
    idx = 1
    last = d * d
    @inbounds while idx <= last
        s += v[idx]
        idx += step
    end
    return s
end

function expectation(op::QubitsOperator, ψ::StateVector)
    op2 = copy(op)
    simplify!(op2)
    n = nqubits(ψ)
    T = promote_type(eltype(ψ), numeric_eltype(op2))
    tmp = Vector{T}(undef, length(ψ))
    total = zero(ComplexF64)
    for term in op2
        copyto!(tmp, ψ.data)
        Oloc = Matrix{T}.(oplist(term)) |> _kron_many
        _apply_local_matrix!(tmp, n, positions(term), Oloc)
        total += coeff(term) * dot(ψ.data, tmp)
    end
    return total
end

function expectation(op::QubitsOperator, ρ::DensityMatrix)
    op2 = copy(op)
    simplify!(op2)
    n = nqubits(ρ)
    nlogical = 2n
    T = promote_type(eltype(ρ), numeric_eltype(op2))
    tmp = Vector{T}(undef, length(ρ))
    total = zero(ComplexF64)
    for term in op2
        copyto!(tmp, ρ.data)
        Oloc = Matrix{T}.(oplist(term)) |> _kron_many
        _apply_local_matrix!(tmp, nlogical, positions(term), Oloc)
        total += coeff(term) * _trace_from_vec(tmp, n)
    end
    return total
end
