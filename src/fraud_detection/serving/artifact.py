"""Load the one serialized Pipeline for the API, refusing any file but the one ADR 0010 chose.

``models.registry.load_pipeline`` cannot be used here: that module imports mlflow, which the
image does not install (ADR 0015). This loader needs only the base dependencies: unpickling the
artifact imports numpy, scikit-learn, lightgbm and ``fraud_detection.features``, nothing else.

**The bytes are checked before they are unpickled.** The file is read once; its sha256 is
computed on those bytes and compared with ``settings.ARTIFACT_SHA256``, and only then are the
same bytes unpickled. A file that is not the artifact never reaches ``pickle``, which runs code,
and no other file can be swapped in between the check and the load. There is no parameter to
accept another hash: serving a different model is a decision, not an argument.
"""

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from fraud_detection.config import settings

POSITIVE_CLASS: Final[int] = 1
"""The label of fraud; the score is the probability of this class."""


class ArtifactIntegrityError(RuntimeError):
    """The file is not the artifact this project serves: its sha256 is another."""


@dataclass(frozen=True)
class LoadedArtifact:
    """The loaded Pipeline and its identity.

    Attributes:
        pipeline: The fitted Pipeline, preprocessing and model together.
        path: The file it was loaded from.
        sha256: The sha256 of that file's bytes, equal to ``settings.ARTIFACT_SHA256``.
        size_bytes: The size of the file.
        name: Its name in the Model Registry.
        registry_version: Its version in the Model Registry.
        algorithm: The class name of the Pipeline's last step.
    """

    pipeline: Pipeline
    path: Path
    sha256: str
    size_bytes: int
    name: str
    registry_version: str
    algorithm: str

    def fraud_probability(self, rows: pd.DataFrame) -> np.ndarray:
        """Score raw rows with the Pipeline, as the evaluation harness does.

        Args:
            rows: Raw rows with ``settings.MODEL_INPUT_COLUMNS``; nothing is transformed here.

        Returns:
            The probability of the fraud class, one per row.
        """
        probabilities = self.pipeline.predict_proba(rows)
        column = list(self.pipeline.classes_).index(POSITIVE_CLASS)
        return np.asarray(probabilities[:, column], dtype=float)


def load_artifact(path: Path = settings.ARTIFACT_PATH) -> LoadedArtifact:
    """Read the artifact, check its sha256, and only then unpickle it.

    Args:
        path: The artifact file; injectable so a test can hand over a copy.

    Returns:
        The Pipeline and its identity.

    Raises:
        ArtifactIntegrityError: If the file's sha256 is not ``settings.ARTIFACT_SHA256``.
        TypeError: If the file holds something other than a scikit-learn Pipeline.
    """
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != settings.ARTIFACT_SHA256:
        raise ArtifactIntegrityError(
            f"{path} has sha256 {digest}, not {settings.ARTIFACT_SHA256} (ADR 0010): "
            "refusing to load another artifact"
        )
    # The bytes were checked against the hash above: only the chosen artifact is unpickled.
    pipeline = pickle.loads(data)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"{path} holds {type(pipeline).__name__}, not a Pipeline")
    return LoadedArtifact(
        pipeline=pipeline,
        path=path,
        sha256=digest,
        size_bytes=len(data),
        name=settings.REGISTERED_MODEL_NAME,
        registry_version=settings.ARTIFACT_VERSION,
        algorithm=type(pipeline[-1]).__name__,
    )
