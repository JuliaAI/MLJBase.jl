function __init__()
    global HANDLE_GIVEN_ID = Dict{UInt64,Symbol}()
    global DEFAULT_RESOURCE = Ref{AbstractResource}(CPU1())
    global DEFAULT_SCITYPE_CHECK_LEVEL = Ref{Int}(1)
    global SHOW_COLOR = Ref{Bool}(true)
    global DEFAULT_LOGGER = Ref{Any}(nothing)

    # for testing asynchronous training of learning networks:
    global TESTING = parse(Bool, get(ENV, "TEST_MLJBASE", "false"))
    if TESTING
        global MACHINE_CHANNEL =
            RemoteChannel(() -> Channel(100), myid())
    end


    MLJModelInterface.set_interface_mode(MLJModelInterface.FullInterface())
    _register_error_hints()
end

function _register_error_hints()
    isdefined(Base.Experimental, :register_error_hint) || return nothing
    operation_funcs = (
        predict,
        predict_mode,
        predict_mean,
        predict_median,
        predict_joint,
        transform,
        inverse_transform,
    )
    Base.Experimental.register_error_hint(MethodError) do io, exc, argtypes, kwargs
        if exc.f === evaluate! &&
            !isempty(argtypes) &&
            argtypes[1] <: Union{
                Model,
                Pair{String,<:Model},
                AbstractVector{<:Union{Model,Pair{String,<:Model}}},
            }
            print(
                io,
                "\n`evaluate!` is for `Machine` objects (or pairs/vectors of machines). " *
                "To evaluate a `Model` directly, use `evaluate` instead of `evaluate!`.",
            )
        elseif !isempty(argtypes) &&
            argtypes[1] <: Model &&
            any(op -> exc.f === op, operation_funcs)
            op_name = nameof(exc.f)
            print(
                io,
                "\n`$(op_name)` must be called on a `Machine`, not a `Model` " *
                "(unless supplying a `fitresult` as in " *
                "`$(op_name)(model, fitresult, data...)`). " *
                "Did you forget to wrap your model in a machine and fit it, e.g., " *
                "`mach = machine(model, data...); fit!(mach); $(op_name)(mach, ...)`?",
            )
        end
    end
end
