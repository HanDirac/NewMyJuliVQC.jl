using JSON, Base.Threads
using BenchmarkTools
using NewMyJuliVQC
using DataFrames
using CSV
mark = "NewMyJuliVQC"

const single_channel_nqubits = 5:7
const benchmarks = Dict()


function build_circuit_AmplitudeDamping(nqubits::Int)
	circuit = QCircuit()
	push!(circuit, AmplitudeDamping(1; γ=0.2))
	return circuit
end

function build_circuit_PhaseDamping(nqubits::Int)
	circuit = QCircuit()
	push!(circuit, PhaseDamping(1; γ=0.2))
	return circuit
end


function build_circuit_Depolarizing(nqubits::Int)
	circuit = QCircuit()
	push!(circuit, Depolarizing(1; p=0.2))
	return circuit
end



macro task(name::String, nqubits_ex, body)
    nqubits = nqubits_ex.args[2]
    msg = "benchmarking $name"
    quote
        @info $msg
        benchmarks[$(name)] = Dict()
        benchmarks[$(name)]["nqubits"] = $(esc(nqubits))
        benchmarks[$(name)]["meantimes"] = []
        benchmarks[$(name)]["stdtimes"] = []
        benchmarks[$(name)]["minimumtimes"] = []
        benchmarks[$(name)]["maximumtimes"] = []
        for result in $(esc(body)) 
            push!(benchmarks[$(name)]["meantimes"],  result[1])
            push!(benchmarks[$(name)]["stdtimes"], result[2])
            push!(benchmarks[$(name)]["minimumtimes"], result[3])
            push!(benchmarks[$(name)]["maximumtimes"], result[4])
        end

    end
end


@task "AmplitudeDamping" nqubits=single_channel_nqubits begin
    map(single_channel_nqubits) do k
        circuit = build_circuit_AmplitudeDamping(k)
        t = @benchmark apply!($circuit, state) setup=(state = DensityMatrix(ComplexF32, $k))
        tojson(x) = isfinite(x) ? x : missing   # NaN/Inf -> missing
        data = (mean(t).time/1e9, tojson(std(t).time/1e9), minimum(t).time/1e9, maximum(t).time/1e9)

    end
end

@task "PhaseDamping" nqubits=single_channel_nqubits begin
    map(single_channel_nqubits) do k
        circuit = build_circuit_PhaseDamping(k)
        t = @benchmark apply!($circuit, state) setup=(state = DensityMatrix(ComplexF32, $k))
        tojson(x) = isfinite(x) ? x : missing   # NaN/Inf -> missing
        data = (mean(t).time/1e9, tojson(std(t).time/1e9), minimum(t).time/1e9, maximum(t).time/1e9)
    end
end

@task "Depolarizing" nqubits=single_channel_nqubits begin
    map(single_channel_nqubits) do k
        circuit = build_circuit_Depolarizing(k)
        t = @benchmark apply!($circuit, state) setup=(state = DensityMatrix(ComplexF32, $k))
        tojson(x) = isfinite(x) ? x : missing   # NaN/Inf -> missing
        data = (mean(t).time/1e9, tojson(std(t).time/1e9), minimum(t).time/1e9, maximum(t).time/1e9)
    end
end

if !ispath("./mim_peformance_tests")
    mkpath("./mim_peformance_tests")
end

write("./mim_peformance_tests/NewMyJuliVQC_single_channel_test.json",
      JSON.json(benchmarks, 4))
