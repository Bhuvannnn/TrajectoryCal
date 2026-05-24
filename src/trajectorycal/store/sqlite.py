"""SQLite trajectory store (SQLAlchemy 2).

See docs/ARCHITECTURE.md §9.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

from trajectorycal.errors import StoreError
from trajectorycal.schema.events import Trajectory, TrajectoryEvent
from trajectorycal.schema.validators import EventType
from trajectorycal.store.protocol import RunSummary


class Base(DeclarativeBase):
    pass


class RunRow(Base):
    __tablename__ = "runs"

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    domain: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    label_success: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    events: Mapped[list[EventRow]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class EventRow(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("runs.trace_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    step_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    framework: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    run: Mapped[RunRow] = relationship(back_populates="events")

    __table_args__ = (
        UniqueConstraint("trace_id", "step_index", name="uq_events_trace_step"),
    )


class SQLiteTrajectoryStore:
    """SQLAlchemy-backed trajectory store."""

    def __init__(self, db_path: Path | str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._engine: Engine = create_engine(
            f"sqlite:///{path.resolve()}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(self._engine)

    @property
    def engine(self) -> Engine:
        return self._engine

    def append_event(self, event: TrajectoryEvent) -> None:
        domain = str(event.metadata.get("domain", "default"))
        label_raw = event.metadata.get("label_success")
        label_success: bool | None
        if label_raw is None:
            label_success = None
        elif isinstance(label_raw, bool):
            label_success = label_raw
        else:
            label_success = bool(label_raw)

        with Session(self._engine) as session:
            run = session.get(RunRow, event.trace_id)
            if run is None:
                run = RunRow(
                    trace_id=event.trace_id,
                    run_id=event.run_id,
                    domain=domain,
                    label_success=label_success,
                )
                session.add(run)
            else:
                run.run_id = event.run_id
                if "domain" in event.metadata:
                    run.domain = domain
                if "label_success" in event.metadata:
                    run.label_success = label_success

            row = EventRow(
                trace_id=event.trace_id,
                run_id=event.run_id,
                step_index=event.step_index,
                timestamp=_ensure_utc(event.timestamp),
                event_type=event.event_type,
                framework=event.framework,
                payload_json=json.dumps(event.payload),
                metadata_json=json.dumps(event.metadata),
            )
            session.add(row)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                msg = (
                    f"duplicate event for trace_id={event.trace_id!r} "
                    f"step_index={event.step_index}"
                )
                raise StoreError(msg) from exc

    def get_trajectory(self, trace_id: str) -> Trajectory | None:
        with Session(self._engine) as session:
            run = session.get(RunRow, trace_id)
            if run is None:
                return None
            stmt = (
                select(EventRow)
                .where(EventRow.trace_id == trace_id)
                .order_by(EventRow.step_index)
            )
            rows = list(session.scalars(stmt))
            events = [_row_to_event(row) for row in rows]
            return Trajectory(
                trace_id=trace_id,
                events=events,
                label_success=run.label_success,
                domain=run.domain,
            )

    def list_runs(self, *, limit: int = 100, offset: int = 0) -> list[RunSummary]:
        with Session(self._engine) as session:
            stmt = (
                select(RunRow, func.count(EventRow.id).label("event_count"))
                .outerjoin(EventRow, RunRow.trace_id == EventRow.trace_id)
                .group_by(RunRow.trace_id)
                .order_by(RunRow.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            summaries: list[RunSummary] = []
            for run, event_count in session.execute(stmt):
                summaries.append(
                    RunSummary(
                        trace_id=run.trace_id,
                        run_id=run.run_id,
                        domain=run.domain,
                        label_success=run.label_success,
                        event_count=int(event_count or 0),
                        created_at=run.created_at,
                    )
                )
            return summaries


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


def _row_to_event(row: EventRow) -> TrajectoryEvent:
    payload: dict[str, Any] = json.loads(row.payload_json)
    metadata: dict[str, Any] = json.loads(row.metadata_json)
    timestamp = row.timestamp
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=UTC)
    return TrajectoryEvent(
        trace_id=row.trace_id,
        run_id=row.run_id,
        step_index=row.step_index,
        timestamp=timestamp,
        event_type=cast(EventType, row.event_type),
        framework=row.framework,
        payload=payload,
        metadata=metadata,
    )
