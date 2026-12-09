import numpy as np
from boto3_tools import S3
from database.db import get_session
from database.models import Models, ModelUpdates
from sqlalchemy.orm import sessionmaker

from .compute_session import SessionMatrix
from .model import LibraryModel, save_model


def apply_session(
    library: LibraryModel,
    session: SessionMatrix,
    lr: float = 1,
    existence_threshold: float = 1e-4,
) -> None:
    """Add the session's deltas to the library weights in place.

    Only transitions the session touched change. Weights are clipped at 0, and
    any weight below the existence threshold is dropped to 0 (no transition).
    Tracks in the session that are not in the library are ignored.
    """
    lib_idx = library.index()
    pairs = [(s, lib_idx[uri]) for s, uri in enumerate(session.uris) if uri in lib_idx]
    if not pairs:
        return
    s_idx, l_idx = map(np.array, zip(*pairs))

    S = session.S[np.ix_(s_idx, s_idx)]
    mask = session.mask[np.ix_(s_idx, s_idx)]
    block = np.ix_(l_idx, l_idx)

    W = library.W[block].astype(np.float64)
    updated = np.maximum(0.0, W + lr * S)
    updated[updated < existence_threshold] = 0.0
    library.W[block] = np.where(mask, updated, W).astype(np.float32)


async def accumulate(
    library: LibraryModel, session: SessionMatrix, model: Models, s3_service: S3
):
    apply_session(library, session)
    save_model(library, model.uri, s3_service)

    session_maker: sessionmaker = get_session()

    async with session_maker() as session_, session_.begin():
        session_.add(ModelUpdates())
