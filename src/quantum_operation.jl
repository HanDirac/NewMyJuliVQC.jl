"""
    quantum_operation.jl

Unified abstract hierarchy and common interfaces for NewMyJuliVQC.

The goal is to keep the public object model compatible with MyJuliVQC while
making the hot-path primitives easier to optimize internally.
"""
abstract type QuantumOperation end
abstract type QuantumPrimitive   <: QuantumOperation end
abstract type QuantumHamiltonian <: QuantumOperation end

positions(op::QuantumOperation) = throw(MethodError(positions, (op,)))
ordered_positions(op::QuantumOperation) = positions(op)

mat(op::QuantumOperation) = throw(MethodError(mat, (op,)))
ordered_mat(op::QuantumOperation) = mat(op)

parameters(::QuantumOperation) = ()
nparameters(op::QuantumOperation) = length(parameters(op))
arity(op::QuantumOperation) = length(positions(op))
qubits(op::QuantumOperation) = positions(op)

function n_qubits_mat_from_external(data::AbstractMatrix)
    size(data, 1) == size(data, 2) || throw(ArgumentError("matrix must be square"))
    d = size(data, 1)
    ispow2(d) || throw(ArgumentError("matrix dimension must be a power of 2"))
    return trailing_zeros(d)
end

function n_qubits_mat_from_external(data::AbstractVector)
    L = length(data)
    ispow2(L) || throw(ArgumentError("vector length must be a power of 2"))
    n2 = trailing_zeros(L)
    iseven(n2) || throw(ArgumentError("vector length must be 4^m for a vectorized square matrix"))
    return n2 >>> 1
end
