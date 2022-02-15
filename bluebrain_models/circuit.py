from attrs import define
from os import PathLike


@define
class CircuitModel:

    circuit_path: PathLike

    pass
