# The cuDSS library of CUDSS_jll into the depot, on a login node: with the cluster's CUDA toolkit, which has no cuDSS, the package does not fetch it by itself. Prints the folder for JULIA_CUDSS_LIBRARY_PATH (run.sh).
using Pkg, TOML
m = only(filter(m -> m["arch"] == "x86_64" && m["os"] == "linux" && m["cuda"] == "13.0", TOML.parsefile(joinpath(dirname(dirname(Base.find_package("CUDSS_jll"))), "Artifacts.toml"))["CUDSS"])); h = Base.SHA1(m["git-tree-sha1"])
Pkg.Artifacts.artifact_exists(h) || Pkg.Artifacts.download_artifact(h, m["download"][1]["url"], m["download"][1]["sha256"]); println(joinpath(Pkg.Artifacts.artifact_path(h), "lib"))
