import json

from machinable import Interface
from pydantic import BaseModel, ConfigDict

import livn
from livn.env import Env
from livn.utils import ObjSpec, P, import_instance


class Run(Interface):
    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid")

        system: str | dict = "systems/graphs/EI"
        model: ObjSpec = None
        io: ObjSpec = None
        selection: str | int | float | dict | None = None
        params: bool | dict = True
        dt: float | None = None
        encoding: ObjSpec = None
        decoding: ObjSpec = ("livn.decoding.GatherAndMerge", {"duration": 60_000})
        figure: ObjSpec = None

    def version_front(self, file: str, loc: int = 0):
        """One solution's decoded parameters, from a `tune --export` document."""
        with open(file) as handle:
            document = json.load(handle)

        solutions = {int(s["loc"]): s for s in document["solutions"]}
        if loc not in solutions:
            raise ValueError(
                f"no solution loc={loc} in {file}; it has "
                f"{', '.join(str(k) for k in sorted(solutions))}"
            )

        return {"params": dict(solutions[loc]["params"])}

    def version_params(self, file: str):
        with open(file) as handle:
            document = json.load(handle)
        return {"params": dict(document.get("params", document))}

    def __call__(self):
        params = self.config.params
        if params is True:
            params = (
                Env.stored_params(self.config.system)
                if isinstance(self.config.system, str)
                else {}
            )

        env = livn.make(
            {
                "system": self.config.system,
                "model": self.config.model,
                "io": self.config.io,
                "selection": self.config.selection,
                "params": dict(params or {}),
            },
            comm=P.comm(),
        )

        try:
            decoding = import_instance(self.config.decoding)
            encoding = import_instance(self.config.encoding)
            figure = import_instance(self.config.figure)

            if hasattr(decoding, "out_dir") and decoding.out_dir is None:
                decoding.out_dir = self.local_directory()

            run_kwargs = {"dt": self.config.dt} if self.config.dt is not None else {}
            response = env(decoding=decoding, encoding=encoding, **run_kwargs)

            if response is not None:
                print(self.save_file(f"response_{P.rank()}.p", response), flush=True)

            if figure is not None and P.is_root(comm=env.comm):
                print(
                    figure(
                        response,
                        self.local_directory("figure.png"),
                        env=env,
                        encoding=encoding,
                    ),
                    flush=True,
                )
        finally:
            env.close()

    def on_write_meta_data(self):
        return P.rank() == 0

    def on_commit(self):
        if P.rank() != 0:
            return False
        return None
