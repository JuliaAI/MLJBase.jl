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
        end
    end
end
