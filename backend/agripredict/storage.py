import json
from pathlib import Path

from sqlalchemy import Column, MetaData, String, Table, Text, create_engine, select
from sqlalchemy.engine import make_url

from .schemas import Diagnosis


class History:
    def __init__(self, database_url: str):
        url = make_url(database_url)
        if url.get_backend_name() == "sqlite" and url.database not in {None, "", ":memory:"}:
            Path(url.database).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url)
        self.metadata = MetaData()
        self.table = Table(
            "diagnoses",
            self.metadata,
            Column("id", String(36), primary_key=True),
            Column("created_at", String(40), index=True, nullable=False),
            Column("payload", Text, nullable=False),
        )

    def initialize(self):
        self.metadata.create_all(self.engine)

    def add(self, diagnosis: Diagnosis):
        with self.engine.begin() as connection:
            connection.execute(
                self.table.insert().values(
                    id=diagnosis.id,
                    created_at=diagnosis.created_at.isoformat(),
                    payload=diagnosis.model_dump_json(),
                )
            )

    def recent(self, limit: int) -> list[Diagnosis]:
        query = (
            select(self.table.c.payload)
            .order_by(self.table.c.created_at.desc(), self.table.c.id.desc())
            .limit(limit)
        )
        with self.engine.connect() as connection:
            return [Diagnosis.model_validate(json.loads(payload)) for payload in connection.scalars(query)]

