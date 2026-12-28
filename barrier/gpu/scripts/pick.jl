"definitions by name from a file that does not load here as a whole, into module M: one text for both"
function pick!(M, file, names)
    named(e) = !(e isa Expr) ? nothing : e.head === :macrocall ? named(e.args[end]) : e.head === :function || (e.head === :(=) && Meta.isexpr(e.args[1], :call)) ? e.args[1].args[1] : nothing
    found = Symbol[]; for e in Meta.parseall(read(file, String); filename=file).args; n = named(e); n in names && (Core.eval(M, e); push!(found, n)); end; sort(found) == sort(collect(names)) || error("$file: $names, found $found")
end
