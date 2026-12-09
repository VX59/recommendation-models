import numpy as np
from boto3_tools import S3
from database.db import get_session
from database.models import Models, MusiqlRepository, UserLirbary
from sqlalchemy.future import select
from sqlalchemy.orm import sessionmaker

from .model import LibraryModel, load_model

PRIOR_WEIGHT = 0.05
NEW_NODE_BOOST = 1.5


async def fetch_library(user_id: str) -> list[MusiqlRepository]:
    stmt = (
        select(MusiqlRepository)
        .select_from(UserLirbary)
        .join(MusiqlRepository, UserLirbary.record_id == MusiqlRepository.uri)
        .where(UserLirbary.user_id == user_id)
    ).order_by(MusiqlRepository.created.desc())

    session_maker: sessionmaker = get_session()

    async with session_maker() as session:
        result = await session.execute(stmt)
        rows: list[MusiqlRepository] = result.scalars().all()

        return rows


async def update_nodes(
    model: Models,
    s3_service: S3,
) -> LibraryModel:
    try:
        lib = load_model(model.uri, s3_service)
    except (RuntimeError, KeyError):
        lib = LibraryModel.empty()

    rows: list[MusiqlRepository] = await fetch_library(model.user_id)
    db_uris = {record.uri for record in rows}

    # --- 1. Remove stale nodes (keep existing order) ---
    keep = [i for i, uri in enumerate(lib.uris) if uri in db_uris]
    removed_nodes = len(lib.uris) - len(keep)
    kept_uris = [lib.uris[i] for i in keep]

    # --- 2. Add new nodes ---
    kept_set = set(kept_uris)
    new_nodes = sorted(db_uris - kept_set)
    uris = kept_uris + new_nodes
    n_old, n = len(kept_uris), len(uris)

    W = np.zeros((n, n), dtype=np.float32)
    W[:n_old, :n_old] = lib.W[np.ix_(keep, keep)]

    # --- 3. Initialize edges for new nodes (weak prior only) ---
    # Every transition from or to a new node (self-transitions included).
    W[n_old:, :] = PRIOR_WEIGHT
    W[:, n_old:] = PRIOR_WEIGHT
    new_edges = n * n - n_old * n_old

    # --- 4. Light self-reinforcement for new nodes ---
    # helps prevent uniform collapse in normalization
    W[n_old:, :] *= NEW_NODE_BOOST

    print(f"removed {removed_nodes} nodes")
    print(f"added {len(new_nodes)} new nodes, {new_edges} new edges")

    return LibraryModel(uris, W)


async def seed_new(model: Models, s3_service: S3) -> LibraryModel:
    return await update_nodes(model, s3_service)
