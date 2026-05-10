#=
    active_parameters.jl

Extract trainable parameters from a circuit in traversal order.
=#
using .Gates: ParamOp

function active_parameters(c::QCircuit)
    vals = Float64[]
    for op in c.operations
        if op isa ParamOp
            @inbounds for i in eachindex(op.params)
                if op.mask[i]
                    push!(vals, Float64(real(op.params[i])))
                end
            end
        end
    end
    return vals
end
