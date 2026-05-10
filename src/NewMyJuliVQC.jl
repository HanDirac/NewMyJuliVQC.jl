"""
    NewMyJuliVQC

A performance-oriented rewrite of MyJuliVQC for Julia 1.10 that preserves the
original external API while keeping the Chapter 3 design constraints intact:

* pure states are stored as length-2^n column-major 1D arrays;
* mixed states are stored as length-2^(2n) column-major 1D arrays;
* `QuantumGate` / `QuantumMap` remain the core primitive abstractions;
* state evolution still follows the Schrödinger-style tensor-contraction route;
* `measure!`, `expectation`, and gradient computation keep the same mathematical
  structure as the thesis, with analytic local derivatives replacing numerical
  local derivatives in parameterized gates.

Optional acceleration is deliberately dependency-free at baseline. If
`LoopVectorization.jl` is available in the user's environment, selected inner
kernels upgrade automatically. Large dense `mul!` paths also benefit from
whatever BLAS backend is active (for example `MKL.jl` if the user loads it
before this package).
"""
module NewMyJuliVQC

using LinearAlgebra
using Random

const _HAS_LOOPVECTORIZATION = let
    try
        Core.eval(@__MODULE__, :(import LoopVectorization))
        true
    catch
        false
    end
end

const _HAS_STATICARRAYS = let
    try
        Core.eval(@__MODULE__, :(import StaticArrays))
        true
    catch
        false
    end
end

const _HAS_STRIDEARRAYSCORE = let
    try
        Core.eval(@__MODULE__, :(import StrideArraysCore))
        true
    catch
        false
    end
end

const _HAS_OCTAVIAN = let
    try
        Core.eval(@__MODULE__, :(import Octavian))
        true
    catch
        false
    end
end

has_loopvectorization() = _HAS_LOOPVECTORIZATION
has_staticarrays() = _HAS_STATICARRAYS
has_stridearrayscore() = _HAS_STRIDEARRAYSCORE
has_octavian() = _HAS_OCTAVIAN

const _USE_OUTER_THREADS = Ref(false)
const _DLOC_THREAD_THRESHOLD = Ref(8)
const _EXPECTATION_TERM_THREAD_THRESHOLD = Ref(32)

"""
    set_threading!(; outer_threads=false, dloc_threshold=8,
                     expectation_term_threshold=32, blas_threads=nothing)

Keep the external threading configuration API stable.

`outer_threads` currently controls only the explicitly threaded outer loops
inside selected routines; single-thread execution remains the default because
the primary target of NewMyJuliVQC is strong single-core throughput.
"""
function set_threading!(;
    outer_threads::Bool = _USE_OUTER_THREADS[],
    dloc_threshold::Int = _DLOC_THREAD_THRESHOLD[],
    expectation_term_threshold::Int = _EXPECTATION_TERM_THREAD_THRESHOLD[],
    blas_threads::Union{Nothing,Int} = nothing,
)
    _USE_OUTER_THREADS[] = outer_threads
    _DLOC_THREAD_THRESHOLD[] = dloc_threshold
    _EXPECTATION_TERM_THREAD_THRESHOLD[] = expectation_term_threshold
    if blas_threads !== nothing
        try
            LinearAlgebra.BLAS.set_num_threads(blas_threads)
        catch
        end
    end
    return nothing
end

use_outer_threads() = _USE_OUTER_THREADS[]
dloc_thread_threshold() = _DLOC_THREAD_THRESHOLD[]
expectation_term_thread_threshold() = _EXPECTATION_TERM_THREAD_THRESHOLD[]

export set_threading!

include("statevector.jl")
include("densitymatrix.jl")
include("quantum_operation.jl")
include("quantumgate.jl")
include("gates.jl")

using .Gates: ParamOp, instantiate, local_derivative,
              XGate, YGate, ZGate, HGate, SGate, TGate, sqrtXGate, sqrtYGate,
              RxGate, RyGate, RzGate, CRxGate, CRyGate, CRzGate,
              SWAPGate, iSWAPGate, CNOTGate, CZGate,
              TOFFOLIGate, FREDKINGate, CONTROLGate, CONTROLCONTROLGate,
              FSIMGate
import .Gates: invalidate!

include("quantummap.jl")
include("channels.jl")
using .Channels: AmplitudeDamping, PhaseDamping, Depolarizing

include("qcircuit.jl")
include("active_parameters.jl")
include("reset_parameters!.jl")
include("fuse_gates.jl")
include("apply.jl")
include("measure!.jl")
include("qubits_term.jl")
include("qubitsoperator.jl")
include("expectation.jl")
include("gradient.jl")

export StateVector, DensityMatrix, QCircuit, CircuitElement
export apply!, apply, measure!, expectation
export QubitsTerm, QubitsOperator, simplify!
export QuantumOperation, QuantumPrimitive, QuantumHamiltonian
export QuantumGate, QuantumMap, n_qubits_mat_from_external
export active_parameters, reset_parameters!, fuse_gates
export XGate, YGate, ZGate, HGate, SGate, TGate, sqrtXGate, sqrtYGate
export RxGate, RyGate, RzGate, CRxGate, CRyGate, CRzGate
export SWAPGate, iSWAPGate, CNOTGate, CZGate
export TOFFOLIGate, FREDKINGate, CONTROLGate, CONTROLCONTROLGate
export FSIMGate
export AmplitudeDamping, PhaseDamping, Depolarizing
export gradient, LossExpectationRealSV, LossExpectationRealDM

end
