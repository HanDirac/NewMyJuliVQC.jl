#=
    fuse_gates.jl

Circuit preprocessing by adjacent 1q/2q fusion.

This preserves the thesis Chapter 2/3 behavior: the pass is intentionally
conservative, works only for noiseless circuits, scans left-to-right, and
degrades parameterized gates to plain `QuantumGate` after fusion.
=#
using LinearAlgebra
using .Gates: ParamOp, instantiate

function fuse_gates(circ::QCircuit)
    materialized = QuantumGate[]
    for (i, op) in enumerate(circ.operations)
        if op isa QuantumMap
            throw(ArgumentError("fuse_gates only supports noiseless circuits; found QuantumMap at position $i"))
        elseif op isa ParamOp
            push!(materialized, copy(instantiate(op)))
        else
            push!(materialized, copy(op))
        end
    end

    out = QuantumGate[]
    i = 1
    while i <= length(materialized)
        g = materialized[i]
        if length(g.positions) == 2
            M = copy(g.data)
            p1, p2 = g.positions
            I2 = Matrix{eltype(M)}(I, 2, 2)

            if !isempty(out) && length(out[end].positions) == 1
                left = out[end]
                q = left.positions[1]
                if q == p1
                    M .= M * kron(I2, left.data)
                    pop!(out)
                elseif q == p2
                    M .= M * kron(left.data, I2)
                    pop!(out)
                end
            end

            if i < length(materialized) && length(materialized[i+1].positions) == 1
                right = materialized[i+1]
                q = right.positions[1]
                if q == p1
                    M .= kron(I2, right.data) * M
                    i += 1
                elseif q == p2
                    M .= kron(right.data, I2) * M
                    i += 1
                end
            end

            push!(out, QuantumGate((p1, p2), M; validate=false))
        else
            push!(out, g)
        end
        i += 1
    end

    return QCircuit(out; flatten=false)
end
