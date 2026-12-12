from pathlib import Path
from .operators import OperatorProgram
from .utils import read_json


def load_program(path: str | Path) -> OperatorProgram:
    payload = read_json(path)
    value = payload["program"] if "program" in payload else payload
    return OperatorProgram.from_dict(value)

