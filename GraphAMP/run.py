import asyncio

from boto3_tools import S3, get_S3
from database.db import get_session
from database.models import Models, Users
from sqlalchemy.future import select
from sqlalchemy.orm import sessionmaker

from .accumulate import accumulate
from .compute_session import compute_session
from .model import save_model
from .seed import seed_new


async def _main():
    session_maker: sessionmaker = get_session()
    async with session_maker() as session:
        stmt = (
            select(Models)
            .select_from(Users)
            .join(Models, Users.uri == Models.user_id)
            .where(Models.algorithm == "gamp")
        )
        results = await session.execute(stmt)
        models: list[Models] = results.scalars().all()

    s3_service: S3 = get_S3()

    for model in models:
        library = await seed_new(model, s3_service)
        if not (session := await compute_session()):
            # Still save: picks up library changes from seeding.
            save_model(library, model.uri, s3_service)
            continue
        await accumulate(library, session, model, s3_service)


def main():
    asyncio.run(_main())


if __name__ == "__main__":
    main()
