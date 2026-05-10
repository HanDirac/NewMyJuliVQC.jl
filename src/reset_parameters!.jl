#=
    reset_parameters!.jl

Reset the active parameters of a circuit in the exact order returned by
`active_parameters(circ)`.
=#
using .Gates: ParamOp, invalidate!

function reset_parameters!(circ::QCircuit, paras::AbstractVector)
    idx = 1
    for op in circ.operations
        if op isa ParamOp
            @inbounds for k in eachindex(op.params)
                if op.mask[k]
                    idx <= length(paras) || throw(ArgumentError("not enough parameters supplied to reset_parameters!"))
                    op.params[k] = convert(eltype(op.params), paras[idx])
                    idx += 1
                end
            end
            invalidate!(op)
        end
    end
    idx == length(paras) + 1 || throw(ArgumentError("too many parameters supplied to reset_parameters!"))
    return circ
end
