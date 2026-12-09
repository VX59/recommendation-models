from dataclasses import dataclass

import numpy as np
from database.db import get_session
from database.models import ModelUpdates, MusiqlHistory
from sqlalchemy import desc
from sqlalchemy.future import select
from sqlalchemy.orm import sessionmaker


async def pull_history() -> list[MusiqlHistory] | None:
    session_maker: sessionmaker = get_session()

    stmt = select(ModelUpdates.dttm).order_by(desc(ModelUpdates.dttm)).limit(1)

    async with session_maker() as session:
        result = await session.execute(stmt)
        last = result.scalar_one_or_none()

    if last:
        stmt = select(MusiqlHistory).where(MusiqlHistory.listened_at >= last)
    else:
        stmt = select(MusiqlHistory)

    async with session_maker() as session:
        result = await session.execute(stmt)
        rows = result.scalars().all()
        if rows:
            return rows

    return None


@dataclass
class SessionEvent:
    uri: str
    duration_played: float


def build_session(rows: list[MusiqlHistory]) -> list[SessionEvent]:
    session = []
    for event in rows:
        session.append(
            SessionEvent(
                event.uri,
                event.duration_played,
            )
        )
    return session


@dataclass
class ContinuityBreak:
    start: SessionEvent
    end: SessionEvent
    skipped_songs: list[SessionEvent]


def pull_continuous_session(
    session: list[SessionEvent],
) -> tuple[list[SessionEvent], list[ContinuityBreak]]:
    continuous_session = []

    full_play_threshold = 0.90

    for session_event in session:
        if session_event.duration_played >= full_play_threshold:
            continuous_session.append(session_event)

    continuity_gap = False
    K = None
    Ks = []
    for i in range(len(session)):
        if i > 0 and session[i].duration_played < full_play_threshold:
            if not continuity_gap:
                continuity_gap = True

                start_event = None
                if i > 0 and session[i - 1].duration_played >= full_play_threshold:
                    start_event = session[i - 1]

                K = ContinuityBreak(
                    start=start_event, end=None, skipped_songs=[session[i]]
                )
            else:
                K.skipped_songs.append(session[i])

        elif continuity_gap:
            continuity_gap = False
            K.end = session[i]
            Ks.append(K)

    if continuity_gap and K:
        Ks.append(K)

    return continuous_session, Ks


@dataclass
class SessionMatrix:
    """Transition-weight deltas from one batch of listening history.

    S[i, j] is the delta for uris[i] -> uris[j]; mask marks the transitions the
    session actually touched (only those are applied to the library model).
    """

    uris: list[str]
    S: np.ndarray
    mask: np.ndarray

    def index(self) -> dict[str, int]:
        return {uri: i for i, uri in enumerate(self.uris)}

    def add(self, u: str, v: str, value: float, index: dict[str, int]):
        i, j = index[u], index[v]
        self.S[i, j] += value
        self.mask[i, j] = True


def build_session_matrix(session: list[SessionEvent]) -> SessionMatrix:
    uris = list(dict.fromkeys(event.uri for event in session))
    n = len(uris)
    return SessionMatrix(uris, np.zeros((n, n)), np.zeros((n, n), dtype=bool))


def Cs(delta_ij, n):
    return np.exp(-((delta_ij - 1) / np.sqrt(n)))


def calculate_Cs(M: SessionMatrix, continuous_session: list[SessionEvent]):
    idx = M.index()
    cs_idx = np.array([idx[event.uri] for event in continuous_session], dtype=np.intp)
    n = len(cs_idx)

    # every ordered pair (i < j) in the continuous session, one row at a time
    for i in range(n - 1):
        delta_ij = np.arange(1, n - i)
        u = cs_idx[i]
        v = cs_idx[i + 1 :]
        np.add.at(M.S[u], v, Cs(delta_ij, n))
        M.mask[u, v] = True


def Cw_penalty(K: int, S: int):
    return -(K / max(1, S * 0.1))


def calculate_Cw(M: SessionMatrix, Ks: list[ContinuityBreak], S: int):
    index = M.index()
    for continuity_break in Ks:
        if continuity_break.skipped_songs:
            weighted_average = np.mean(
                [e.duration_played for e in continuity_break.skipped_songs]
            )
        else:
            continue

        cw_ids = [event.uri for event in continuity_break.skipped_songs]
        K = len(cw_ids)

        if K == 0:
            continue

        penalty = Cw_penalty(K, S) * (1 - weighted_average)

        if continuity_break.start and continuity_break.end:
            u = continuity_break.start.uri
            v = continuity_break.end.uri

            M.add(u, v, penalty, index)

            for idx, skipped in enumerate(cw_ids):
                factor = (idx + 1) / K

                M.add(u, skipped, factor * penalty, index)
                M.add(skipped, v, factor * penalty, index)


def historical_engagement(uris: list[str], session: list[SessionEvent]) -> np.ndarray:
    """(finished + 1) / (played + 2) per uri, a Beta(1, 1)-smoothed finish rate."""
    finished_threshold = 0.90

    finished = dict.fromkeys(uris, 0)
    num_played = dict.fromkeys(uris, 0)

    for event in session:
        if event.uri in num_played:
            num_played[event.uri] += 1
            if event.duration_played >= finished_threshold:
                finished[event.uri] += 1

    return np.array([(finished[u] + 1) / (num_played[u] + 2) for u in uris])


def calculate_Ce(M: SessionMatrix, session: list[SessionEvent]):
    engagement = historical_engagement(M.uris, session)
    Ce = np.outer(engagement, engagement)
    M.S *= np.where(M.mask, 1 + 0.37 * Ce, 1.0)


def normalize_rows(M: SessionMatrix):
    """Per row, over touched transitions: subtract the min, then scale to sum 1."""
    S, mask = M.S, M.mask
    has_edges = mask.any(axis=1)

    row_min = np.where(mask, S, np.inf).min(axis=1)
    row_min[~has_edges] = 0.0
    S -= np.where(mask, row_min[:, None], 0.0)

    total = np.where(mask, S, 0.0).sum(axis=1)
    scale = np.where(total > 0, total, 1.0)
    S /= scale[:, None]


async def compute_session() -> SessionMatrix | None:
    rows = await pull_history()
    if rows is None:
        return None

    session = build_session(rows)
    continuous_session, Ks = pull_continuous_session(session)

    M = build_session_matrix(session)

    calculate_Cw(M, Ks, len(session))
    calculate_Cs(M, continuous_session)
    calculate_Ce(M, session)
    normalize_rows(M)

    return M
