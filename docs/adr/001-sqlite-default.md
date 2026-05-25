# ADR 001: SQLite as default trajectory store

**Status:** Accepted  
**Date:** 2026-05-24  
**Context:** Phase 1 (schema & store), Phase 8 (Docker)

## Decision

Use **SQLite** via SQLAlchemy 2 as the default `TrajectoryStore` implementation. Postgres is optional behind a Compose profile and `TRAJECTORYCAL_STORE_BACKEND=postgres` for a future adapter.

## Rationale

- **Zero ops** for portfolio demos and CI — single file under `data/trajectorycal.db`.
- **Fast local iteration** — no container required for Phases 1–7.
- **Sufficient volume** — v1 targets thousands of trajectories, not millions of events/sec.
- **Hexagonal boundary** — `TrajectoryStore` Protocol allows swapping stores without touching features, GAC, or API.

## Consequences

- **Pros:** One-command API + demo; easy backup (copy DB file); works in Docker with a named volume.
- **Cons:** Not ideal for multi-writer production; Postgres profile is provisioned but not wired in v1 store factory.
- **Follow-up:** Add `store/postgres.py` when `TRAJECTORYCAL_STORE_BACKEND=postgres` is implemented (Phase 10+).

## Alternatives considered

| Option | Why not default |
|--------|------------------|
| Postgres only | Heavier setup; hurts sub-30-minute README quickstart |
| ClickHouse | Overkill for v1; deferred to optional profile |
| In-memory only | No persistence across API restarts |
