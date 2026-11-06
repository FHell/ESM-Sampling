# Precompile workload of ESMDevice (docs/system/roadmap.md §5; ledger E30, E31). With
# ESM_DEVICE_WORKLOAD set while this extension is precompiled (a comma-separated list of fast, all,
# f32; `hpc/prepare_env.sh` passes it through, e.g. `ESM_DEVICE_WORKLOAD=fast,all bash
# hpc/new_campaign.sh H5`), the replica driver's setup runs once per listed variant on
# `hpc/configs/device_smoke.toml` on the CPU backend: the host start and Reactant's tracing of the
# six device programs are then in this extension's package image, and a fresh process starts a run
# in about a quarter of the time (Reactant's tracing does not depend on the backend or, to a few
# seconds, on the shapes). Unset (development): no workload, the extension is empty.
#
# An extension (triggered by PrecompileTools, which Reactant loads) and not a workload in ESMDevice
# itself: the setup fills ESMDevice's module-level caches (PROFILES, DSHAPES, the *_SOURCE refs),
# which would be saved in ESMDevice's image with the workload model's data; an extension's image
# keeps only its own module. The setup executes no device program: Reactant 0.2.304 cannot execute
# one while precompiling. Needs the repository's data/ (the config's model file).
module ESMDeviceWorkload

using ESMDevice
using ESMSampling
using PrecompileTools: @setup_workload, @compile_workload

const VARIANTS = Tuple(Symbol.(strip.(split(get(ENV, "ESM_DEVICE_WORKLOAD", ""), ','; keepempty=false))))

if !isempty(VARIANTS)
    @setup_workload begin
        root = dirname(pkgdir(ESMDevice))
        for v in VARIANTS
            v in (:fast, :all, :f32) || error("ESM_DEVICE_WORKLOAD: unknown variant $v (fast, all, f32)")
        end
        @compile_workload begin
            cd(root) do
                for v in VARIANTS
                    cfg = ESMSampling.load_config("hpc/configs/device_smoke.toml")
                    cfg.device_backend = "cpu"
                    cfg.replica_init_sweeps = 0
                    cfg.checkpoint = ""
                    cfg.verbose = false
                    cfg.out = joinpath(mktempdir(), "workload.h5")
                    if v === :fast
                        ESMDevice.replica_device_setup(cfg)
                    elseif v === :all
                        ESMDevice.replica_device_setup(cfg; families=:all)
                    else
                        ESMDevice.F32.replica_device_setup(cfg)
                    end
                end
            end
        end
    end
end

end
