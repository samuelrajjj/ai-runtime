from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFile:
    repo_id: str
    revision: str
    filename: str
    size: int
    sha256: str