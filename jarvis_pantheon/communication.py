"""The Pantheon communication fabric.

HERMES' machinery: a typed envelope goes in, the router resolves who should
get it, and the delivery manager makes sure it arrives — at least once, in
order within a partition, with retries, a dead-letter queue and a circuit
breaker per consumer. Exactly-once delivery is not promised; consumers are
made idempotent by an inbox table that remembers which messages each one has
already handled.

The transport is an interface. The one shipped here is in-process (asyncio);
a socket transport would implement the same two methods.
"""

import asyncio
import json
import random
import time
from collections import deque
from typing import Awaitable, Callable, Optional

from jarvis_core.errors import BudgetExceeded, JarvisError, NotFound, PermissionDenied
from jarvis_pantheon.contracts import PantheonMessage

Handler = Callable[[PantheonMessage], Awaitable[Optional[dict]]]
SYSTEM_SOURCES = ("pantheon", "operator", "jarvis", "workflow", "governance")


class Transport:
    """Moves an envelope to a consumer's partition and tells the bus when one is due."""

    def bind(self, deliver: Callable[[str, str], Awaitable[None]]) -> None:
        raise NotImplementedError

    async def send(self, partition: str, consumer: str, message_id: str, *, delay: float = 0.0) -> None:
        raise NotImplementedError

    def depth(self) -> int:
        raise NotImplementedError


class InProcessTransport(Transport):
    """Per-partition FIFO queues drained by one task each, so order holds inside a partition."""

    def __init__(self, queue_size: int = 256):
        self.queue_size = queue_size
        self._queues: dict = {}
        self._pumps: dict = {}
        self._deliver = None

    def bind(self, deliver) -> None:
        self._deliver = deliver

    def depth(self) -> int:
        return sum(len(q) for q in self._queues.values())

    async def send(self, partition: str, consumer: str, message_id: str, *, delay: float = 0.0) -> None:
        queue = self._queues.setdefault(partition, deque())
        if len(queue) >= self.queue_size:
            raise BudgetExceeded(f"backpressure: partition '{partition}' already holds {self.queue_size} messages")
        queue.append((consumer, message_id, time.monotonic() + delay))
        if partition not in self._pumps:
            self._pumps[partition] = asyncio.ensure_future(self._pump(partition))

    async def _pump(self, partition: str) -> None:
        queue = self._queues[partition]
        try:
            while queue:
                consumer, message_id, due = queue[0]
                wait = due - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                queue.popleft()
                await self._deliver(consumer, message_id)
        finally:
            self._pumps.pop(partition, None)
            if not queue:
                self._queues.pop(partition, None)

    async def drain(self, timeout: float = 5.0) -> None:
        pumps = list(self._pumps.values())
        if pumps:
            await asyncio.wait(pumps, timeout=timeout)


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown_s: float):
        self.threshold, self.cooldown_s = threshold, cooldown_s
        self._failures: dict = {}
        self._opened: dict = {}

    def allow(self, key: str) -> bool:
        opened = self._opened.get(key)
        if opened is None:
            return True
        if time.monotonic() - opened >= self.cooldown_s:
            return True  # half-open: let one through
        return False

    def success(self, key: str) -> None:
        self._failures.pop(key, None)
        self._opened.pop(key, None)

    def failure(self, key: str) -> bool:
        self._failures[key] = self._failures.get(key, 0) + 1
        if self._failures[key] >= self.threshold:
            self._opened[key] = time.monotonic()
            return True
        return False

    def state(self) -> dict:
        return {k: "open" if not self.allow(k) else "half-open" for k in self._opened}


class MessageBus:
    _MIGRATIONS = [
        "CREATE TABLE pantheon_messages (id TEXT NOT NULL, consumer TEXT NOT NULL, type TEXT NOT NULL, "
        "correlation_id TEXT, mission_id TEXT, source TEXT, partition TEXT, status TEXT NOT NULL, "
        "attempts INTEGER NOT NULL DEFAULT 0, envelope TEXT NOT NULL, error TEXT, ts REAL NOT NULL, "
        "delivered_at REAL, PRIMARY KEY (id, consumer));"
        "CREATE INDEX pantheon_messages_corr ON pantheon_messages(correlation_id);"
        "CREATE TABLE pantheon_inbox (consumer TEXT NOT NULL, key TEXT NOT NULL, message_id TEXT NOT NULL, "
        "ts REAL NOT NULL, PRIMARY KEY (consumer, key))"
    ]

    def __init__(self, db, obs, registry, config, *, transport: Optional[Transport] = None, store=None):
        self._db, self._obs, self.registry, self.config, self.store = db, obs, registry, config, store
        db.migrate("pantheon_messages", self._MIGRATIONS)
        self.transport = transport or InProcessTransport(config.queue_size)
        self.transport.bind(self._deliver)
        self.breaker = CircuitBreaker(config.breaker_threshold, config.breaker_cooldown_s)
        self._handlers: dict = {}
        self._groups: dict = {}
        self._waiters: dict = {}
        self.inspectors: list = []  # governance hooks: f(message) -> None or raises
        self.stats = {"published": 0, "delivered": 0, "duplicates": 0, "retries": 0, "dead": 0, "expired": 0,
                      "rejected": 0}

    # -- wiring -----------------------------------------------------------
    def register(self, consumer: str, handler: Handler) -> None:
        self._handlers[consumer] = handler

    def unregister(self, consumer: str) -> None:
        self._handlers.pop(consumer, None)

    def group(self, group_id: str, members: Optional[list] = None) -> list:
        if members is not None:
            self._groups[group_id] = list(members)
        return self._groups.get(group_id, [])

    # -- routing (HERMES) -------------------------------------------------
    def route(self, message: PantheonMessage) -> list:
        """Resolve a target to concrete consumers: by id, by capability, or by group."""
        target = message.target
        if target.get("agentId"):
            return [target["agentId"]]
        if target.get("groupId"):
            members = self._groups.get(target["groupId"])
            if not members:
                raise NotFound(f"no group '{target['groupId']}'")
            return [m for m in members if m != message.source["agentId"]]
        capability = target["capability"]
        found = self.registry.discover(capability=capability) or self.registry.discover(capability_category=capability)
        found = [m for m in found if m.id in self._handlers and m.id != message.source["agentId"]]
        if not found:
            raise NotFound(f"no available agent offers '{capability}'")
        return [found[0].id]

    # -- publishing -------------------------------------------------------
    async def publish(self, message: PantheonMessage) -> list:
        """Validate, authenticate, inspect, persist and enqueue. Returns the consumers it went to."""
        message.validate()
        source = message.source["agentId"]
        if source not in SYSTEM_SOURCES and source not in self.registry.ids():
            self.stats["rejected"] += 1
            raise PermissionDenied(f"unknown message source '{source}'")
        if source in self.registry.ids() and not self.registry.available(source):
            self.stats["rejected"] += 1
            raise PermissionDenied(f"{source.upper()} is not allowed to send (disabled or quarantined)")
        if message.expiresAt is None:
            message.expiresAt = message.timestamp + self.config.message_ttl_s
        try:
            for inspect in self.inspectors:
                inspect(message)
        except PermissionDenied:
            self.stats["rejected"] += 1
            raise
        consumers = self.route(message)
        envelope = json.dumps(message.to_dict(), default=str)
        with self._db.transaction():
            for consumer in consumers:
                self._db.execute(
                    "INSERT OR IGNORE INTO pantheon_messages(id, consumer, type, correlation_id, mission_id, source, "
                    "partition, status, envelope, ts) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (message.id, consumer, message.type, message.correlationId, message.missionId, source,
                     message.partition, "pending", envelope, message.timestamp))
        self.stats["published"] += 1
        if self.store is not None:
            self.store.record(message.missionId, "message.received", {
                "message": message.id, "type": message.type, "from": source, "to": consumers,
                "trust": message.security["trustLevel"]}, actor=source, task_id=message.taskId,
                causation_id=message.causationId)
        for consumer in consumers:
            await self.transport.send(f"{consumer}|{message.partition}", consumer, message.id)
        return consumers

    async def request(self, message: PantheonMessage, *, timeout: float) -> dict:
        """Publish and wait for the reply that carries the same correlation id."""
        future = asyncio.get_running_loop().create_future()
        self._waiters[message.correlationId] = future
        try:
            await self.publish(message)
            return await asyncio.wait_for(future, timeout)
        finally:
            self._waiters.pop(message.correlationId, None)

    # -- delivery ---------------------------------------------------------
    def _load(self, consumer: str, message_id: str):
        row = self._db.query_one("SELECT * FROM pantheon_messages WHERE id = ? AND consumer = ?", (message_id, consumer))
        return row, (PantheonMessage(**json.loads(row["envelope"])) if row else None)

    def _mark(self, consumer: str, message_id: str, status: str, *, error: Optional[str] = None, attempts: Optional[int] = None) -> None:
        self._db.execute(
            "UPDATE pantheon_messages SET status = ?, error = ?, attempts = COALESCE(?, attempts), delivered_at = ? "
            "WHERE id = ? AND consumer = ?", (status, error, attempts, time.time(), message_id, consumer))

    async def _deliver(self, consumer: str, message_id: str) -> None:
        row, message = self._load(consumer, message_id)
        if row is None or row["status"] not in ("pending", "retrying"):
            return
        if message.expiresAt and time.time() > message.expiresAt:
            self.stats["expired"] += 1
            return self._dead(consumer, message, "expired before delivery", status="expired")
        key = message.idempotencyKey or message.id
        if self._db.query_one("SELECT 1 FROM pantheon_inbox WHERE consumer = ? AND key = ?", (consumer, key)):
            self.stats["duplicates"] += 1
            waiter = self._waiters.get(message.correlationId)
            if waiter is not None and not waiter.done():
                waiter.set_result({"status": "duplicate", "error": "already handled under this idempotency key", "text": ""})
            return self._mark(consumer, message_id, "acked", error="duplicate: already handled")
        handler = self._handlers.get(consumer)
        attempts = row["attempts"] + 1
        error = None
        if handler is None:
            error = f"no consumer registered for '{consumer}'"
        elif not self.breaker.allow(consumer):
            error = f"circuit open for '{consumer}'"
        else:
            try:
                reply = await handler(message)
                with self._db.transaction():  # the ack and the dedup record commit together
                    self._db.execute("INSERT OR IGNORE INTO pantheon_inbox VALUES(?,?,?,?)", (consumer, key, message.id, time.time()))
                    self._mark(consumer, message_id, "acked", attempts=attempts)
                self.breaker.success(consumer)
                self.stats["delivered"] += 1
                if self.store is not None:
                    self.store.record(message.missionId, "message.delivered", {
                        "message": message.id, "type": message.type, "to": consumer, "attempts": attempts},
                        actor="hermes", task_id=message.taskId, causation_id=message.id)
                waiter = self._waiters.get(message.correlationId)
                if waiter is not None and not waiter.done():
                    waiter.set_result(reply or {})
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a consumer may fail in any way
                error = f"{type(exc).__name__}: {exc}"
                if self.breaker.failure(consumer):
                    self._obs.emit("pantheon.circuit.opened", {"consumer": consumer, "error": error})
        if attempts > self.config.message_retries:
            return self._dead(consumer, message, error, attempts=attempts)
        self.stats["retries"] += 1
        self._mark(consumer, message_id, "retrying", error=error, attempts=attempts)
        # Exponential backoff with full jitter.
        delay = random.uniform(0, self.config.message_backoff_s * (2 ** (attempts - 1)))
        await self.transport.send(f"{consumer}|{message.partition}", consumer, message_id, delay=delay)

    def _dead(self, consumer: str, message: PantheonMessage, error: str, *, attempts: Optional[int] = None,
              status: str = "dead") -> None:
        self.stats["dead"] += status == "dead"
        self._mark(consumer, message.id, status, error=error, attempts=attempts)
        self._obs.emit("pantheon.message.dead", {"message": message.id, "type": message.type, "consumer": consumer,
                                                 "error": error, "status": status})
        waiter = self._waiters.get(message.correlationId)
        if waiter is not None and not waiter.done():
            waiter.set_exception(JarvisError(f"message {message.id} to {consumer} was not delivered: {error}"))

    # -- operations -------------------------------------------------------
    async def redeliver(self, message_id: str, consumer: str) -> None:
        """Operator action: give a dead-lettered message another life."""
        row, message = self._load(consumer, message_id)
        if row is None:
            raise NotFound(f"no message '{message_id}' for '{consumer}'")
        message.expiresAt = time.time() + self.config.message_ttl_s
        self._db.execute("UPDATE pantheon_messages SET status='pending', attempts=0, error=NULL, envelope=? "
                         "WHERE id=? AND consumer=?", (json.dumps(message.to_dict(), default=str), message_id, consumer))
        await self.transport.send(f"{consumer}|{message.partition}", consumer, message_id)

    async def recover(self) -> int:
        """After a restart: re-enqueue what was accepted but never acknowledged."""
        rows = self._db.query("SELECT id, consumer, partition FROM pantheon_messages WHERE status IN ('pending','retrying') ORDER BY ts")
        for row in rows:
            await self.transport.send(f"{row['consumer']}|{row['partition']}", row["consumer"], row["id"])
        return len(rows)

    def history(self, *, mission_id: Optional[str] = None, correlation_id: Optional[str] = None,
                status: Optional[str] = None, limit: int = 200) -> list:
        """Replayable, redacted message log for the communication inspector."""
        sql, params = "SELECT * FROM pantheon_messages WHERE 1=1", []
        for column, value in (("mission_id", mission_id), ("correlation_id", correlation_id), ("status", status)):
            if value:
                sql, params = sql + f" AND {column} = ?", params + [value]
        rows = self._db.query(sql + " ORDER BY ts DESC LIMIT ?", params + [limit])
        out = []
        for r in rows:
            envelope = json.loads(r["envelope"])
            envelope["payload"] = self._obs.redactor.redact(envelope["payload"])
            out.append({"id": r["id"], "consumer": r["consumer"], "status": r["status"], "attempts": r["attempts"],
                        "error": r["error"], "deliveredAt": r["delivered_at"], "envelope": envelope})
        return out

    def dead_letters(self, limit: int = 100) -> list:
        return self.history(status="dead", limit=limit) + self.history(status="expired", limit=limit)

    def snapshot(self) -> dict:
        return dict(self.stats, queued=self.transport.depth(), breakers=self.breaker.state(),
                    consumers=sorted(self._handlers), groups={k: list(v) for k, v in self._groups.items()})
