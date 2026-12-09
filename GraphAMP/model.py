"""GraphAMP library model: a dense transition-weight matrix.

W[i, j] is the (unnormalised) weight of playing uris[j] after uris[i].
A weight of 0 means "no transition". Rows are normalised at sampling time.

Stored in S3 as recommendation_models/GAMP/<model_uri>.npz with two arrays:
  uris: unicode array of track URIs (row/column order)
  W:    float32 matrix of shape (len(uris), len(uris))
"""

import io
import pickle
from dataclasses import dataclass

import numpy as np
from boto3_tools import S3

MODEL_PREFIX = "recommendation_models/GAMP"


def npz_key(model_uri: str) -> str:
    return f"{MODEL_PREFIX}/{model_uri}.npz"


def legacy_key(model_uri: str) -> str:
    return f"{MODEL_PREFIX}/{model_uri}.gamp"


@dataclass
class LibraryModel:
    uris: list[str]
    W: np.ndarray

    @classmethod
    def empty(cls) -> "LibraryModel":
        return cls([], np.zeros((0, 0), dtype=np.float32))

    def index(self) -> dict[str, int]:
        return {uri: i for i, uri in enumerate(self.uris)}

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(
            buf, uris=np.array(self.uris, dtype=str), W=self.W.astype(np.float32)
        )
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "LibraryModel":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            return cls(z["uris"].tolist(), z["W"].astype(np.float32, copy=False))

    @classmethod
    def from_legacy_graph(cls, data: bytes) -> "LibraryModel":
        """Convert a pickled networkx.DiGraph (.gamp) into a matrix."""
        import networkx as nx

        G: nx.DiGraph = pickle.loads(data)
        uris = list(G.nodes)
        idx = {uri: i for i, uri in enumerate(uris)}
        W = np.zeros((len(uris), len(uris)), dtype=np.float32)
        for u, v, w in G.edges(data="weight", default=1e-4):
            W[idx[u], idx[v]] = w
        return cls(uris, W)


def load_model(model_uri: str, s3_service: S3) -> LibraryModel:
    """Load the .npz model, falling back to converting a legacy .gamp.

    Raises KeyError if neither exists.
    """
    try:
        return LibraryModel.from_bytes(
            s3_service.pull_obj_stream(npz_key(model_uri)).read()
        )
    except KeyError:
        pass

    data = s3_service.pull_obj_stream(legacy_key(model_uri)).read()
    return LibraryModel.from_legacy_graph(data)


def save_model(model: LibraryModel, model_uri: str, s3_service: S3) -> None:
    s3_service.put_object(model.to_bytes(), npz_key(model_uri))
