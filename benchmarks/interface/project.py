from machinable.project import Project


class Benchmarks(Project):
    def on_resolve_remotes(self):
        version = "85fc17f32babf2858c18104c64e1aac6ad991363"
        src = f"url+https://raw.githubusercontent.com/machinable-org/machinable/{version}/integrations"
        return {
            "slurm": src + "/slurm/slurm.py",
            "mpi": src + "/mpi/mpi.py",
        }
