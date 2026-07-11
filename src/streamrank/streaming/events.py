"""Event serde matching schemas/interaction_event.avsc (JSON on the wire — the .avsc is
the documented contract; schema registry consciously cut at this scale).

`event_id` is a DETERMINISTIC uuid5 of (user, item, ts, source): replaying the same log
twice produces identical ids, so the consumer's dedupe gate makes re-replays and
at-least-once redelivery converge to the same Redis state — idempotency by construction
rather than by hoping.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass

TOPIC_INTERACTIONS = "interactions.raw"
TOPIC_RECS = "recs.served"
_NS = uuid.UUID("d9e1a5a6-7c3b-4f21-9e58-1b2a4c6d8e0f")  # fixed project namespace


@dataclass
class InteractionEvent:
    event_id: str
    user_id: str
    item_id: str
    event_type: str          # watch | like | skip | share | comment
    watch_ratio: float | None
    dwell_ms: int | None
    session_id: str
    ts: int                  # epoch seconds (logged event time for replays)
    source: str              # replay | live

    def to_json(self) -> bytes:
        return json.dumps(asdict(self)).encode()

    @staticmethod
    def from_json(raw: bytes) -> InteractionEvent:
        return InteractionEvent(**json.loads(raw))

    @staticmethod
    def make(user_id, item_id, ts, watch_ratio, source, event_type="watch",
             session_id="replay", dwell_ms=None) -> InteractionEvent:
        eid = str(uuid.uuid5(_NS, f"{user_id}:{item_id}:{ts}:{source}"))
        return InteractionEvent(
            event_id=eid, user_id=str(user_id), item_id=str(item_id),
            event_type=event_type, watch_ratio=watch_ratio, dwell_ms=dwell_ms,
            session_id=session_id, ts=int(ts), source=source,
        )
