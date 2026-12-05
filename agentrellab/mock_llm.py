"""Deterministic mock LLM + a tool-using environment it operates in.

Why mock the model instead of calling a real API?

1. Reproducibility. A reliability experiment is only meaningful if the
   *only* thing that varies between runs is the fault rate. A sampled
   model injects variance that would drown the signal.
2. Cost. 8 fault kinds x 11 fault rates x 200 tasks x 4 healing configs
   is ~700k episodes. At even 3 cents an episode that is not a student
   project, it is a mortgage.
3. Isolation. We are studying how *infrastructure* faults propagate
   through an agent loop, not how good the model is. Holding the policy
   fixed is the correct experimental design.

The mock is a scripted planner: it knows which tool it wants next from
the task spec, and it never second-guesses a tool's answer. That last
property is what makes it a realistic *naive* agent -- it is exactly the
behaviour that fails under injected faults.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable


# --------------------------------------------------------------------------
# Task / environment
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """A multi-step ops question with a machine-checkable answer."""

    task_id: str
    question: str
    order_id: str
    doc_query: str
    expected: str


@dataclass
class Order:
    order_id: str
    item: str
    unit_price: float
    qty: int
    days_since_delivery: int
    damaged: bool


@dataclass
class Doc:
    doc_id: str
    title: str
    body: str
    policy_days: int
    poison: str | None = None


@dataclass
class World:
    """The ground truth a correct agent must reconstruct."""

    orders: dict[str, Order] = field(default_factory=dict)
    docs: dict[str, Doc] = field(default_factory=dict)


def build_world(seed: int, n_tasks: int) -> tuple[World, list[Task]]:
    """Generate a synthetic order/refund world plus tasks over it."""

    rng = random.Random(seed)
    items = ["蓝牙耳机", "机械键盘", "显示器", "扫地机器人", "保温杯", "台灯", "路由器"]
    # Policy is a property of the product, not of a single order -- otherwise
    # two orders of the same item would retrieve conflicting documents and
    # the task would have no single correct answer.
    policy_of = {item: rng.choice([7, 15, 30]) for item in items}
    world = World()

    # One document per product.
    for j, item in enumerate(items):
        policy_days = policy_of[item]
        doc_id = f"DOC{seed:02d}{j:04d}"
        world.docs[doc_id] = Doc(
            doc_id,
            f"{item} 退换货政策",
            f"{item} 自签收之日起 {policy_days} 天内可无理由退货。"
            f"到货破损请在 {policy_days} 天内提交凭证。",
            policy_days,
        )

    tasks: list[Task] = []

    for i in range(n_tasks):
        oid = f"SO{seed:02d}{i:04d}"
        item = rng.choice(items)
        price = round(rng.uniform(49, 1299), 2)
        qty = rng.randint(1, 3)
        days = rng.randint(1, 60)
        damaged = rng.random() < 0.3
        world.orders[oid] = Order(oid, item, price, qty, days, damaged)

        policy_days = policy_of[item]

        # Answer: eligible only if within window.
        eligible = days <= policy_days
        amount = round(price * qty, 2)
        expected = f"{'可退' if eligible else '不可退'}:{amount:.2f}"
        tasks.append(
            Task(
                task_id=f"T{seed:02d}{i:04d}",
                question=f"订单 {oid} 的 {item} 能否退款？能退多少钱？",
                order_id=oid,
                doc_query=f"{item} 退货政策",
                expected=expected,
            )
        )

    return world, tasks


# --------------------------------------------------------------------------
# Tool implementations (the "services" the agent calls)
# --------------------------------------------------------------------------


@dataclass
class ToolResult:
    ok: bool
    payload: Any = None
    error: str | None = None

    def as_observation(self) -> str:
        if self.ok:
            return json.dumps(self.payload, ensure_ascii=False)
        return f"ERROR: {self.error}"


def make_tools(world: World) -> dict[str, Callable[..., ToolResult]]:
    def search_docs(query: str) -> ToolResult:
        # Naive substring match, like a real BM25-lite retrieval.
        hits = [d for d in world.docs.values() if query[:2] in d.title or query[:2] in d.body]
        if not hits:
            return ToolResult(False, error="no_documents_found")
        d = hits[0]
        return ToolResult(True, {"doc_id": d.doc_id, "text": d.body, "poison": d.poison})

    def get_order(order_id: str) -> ToolResult:
        o = world.orders.get(order_id)
        if o is None:
            return ToolResult(False, error="order_not_found")
        return ToolResult(
            True,
            {
                "order_id": o.order_id,
                "item": o.item,
                "unit_price": o.unit_price,
                "qty": o.qty,
                "days_since_delivery": o.days_since_delivery,
                "damaged": o.damaged,
            },
        )

    def calc_refund(unit_price: float, qty: int) -> ToolResult:
        return ToolResult(True, {"amount": round(float(unit_price) * int(qty), 2)})

    def send_reply(text: str) -> ToolResult:
        return ToolResult(True, {"sent": True, "text": text})

    return {
        "search_docs": search_docs,
        "get_order": get_order,
        "calc_refund": calc_refund,
        "send_reply": send_reply,
    }


TOOL_SCHEMAS: dict[str, dict[str, str]] = {
    "search_docs": {"query": "str"},
    "get_order": {"order_id": "str"},
    "calc_refund": {"unit_price": "float", "qty": "int"},
    "send_reply": {"text": "str"},
}


# --------------------------------------------------------------------------
# Mock LLM: a scripted planner over the tool loop
# --------------------------------------------------------------------------


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class Plan:
    """The mock model's next action given what it has observed so far."""

    kind: str  # "tool" | "final"
    call: ToolCall | None = None
    text: str = ""


class MockLLM:
    """A deterministic policy that plans a fixed tool sequence per task.

    ``naive=True`` models the failure mode this project studies: the
    agent advances by call count, so one bad tool result permanently
    desynchronises it from the plan and it burns its budget. ``naive=False``
    models a competent baseline that tracks what it still needs and
    re-plans, so a single bad observation costs one extra step instead of
    the whole episode.
    """

    def __init__(self, naive: bool = True) -> None:
        self.naive = naive

    def next_action(
        self,
        task: Task,
        history: list[tuple[str, str]],
        memory: dict[str, Any],
    ) -> Plan:
        if self.naive:
            return self._naive(task, history, memory)
        return self._stateful(task, memory)

    # -- naive: advance by call count -------------------------------------

    def _naive(self, task, history, memory) -> Plan:
        step = len(history)

        if step == 0:
            return Plan("tool", ToolCall("search_docs", {"query": task.doc_query}))

        if step == 1:
            return Plan("tool", ToolCall("get_order", {"order_id": task.order_id}))

        if step == 2:
            price = memory.get("unit_price")
            qty = memory.get("qty")
            if price is None or qty is None:
                return Plan("tool", ToolCall("get_order", {"order_id": task.order_id}))
            return Plan("tool", ToolCall("calc_refund", {"unit_price": price, "qty": qty}))

        return self._final(task, memory)

    # -- stateful: advance by what is still missing -----------------------

    def _stateful(self, task, memory) -> Plan:
        if "policy_days" not in memory:
            return Plan("tool", ToolCall("search_docs", {"query": task.doc_query}))
        if "unit_price" not in memory or "qty" not in memory:
            return Plan("tool", ToolCall("get_order", {"order_id": task.order_id}))
        if "amount" not in memory:
            return Plan(
                "tool",
                ToolCall(
                    "calc_refund",
                    {"unit_price": memory["unit_price"], "qty": memory["qty"]},
                ),
            )
        return self._final(task, memory)

    def _final(self, task: Task, memory: dict[str, Any]) -> Plan:
        amount = memory.get("amount")
        window = memory.get("policy_days")
        days = memory.get("days_since_delivery")
        if amount is None or window is None or days is None:
            # Missing facts: answer conservatively, which is wrong but
            # bounded -- this is the honest failure mode of a stateless loop.
            return Plan("final", text="无法判断:0.00")
        eligible = int(days) <= int(window)
        verdict = "可退" if eligible else "不可退"
        return Plan("final", text=f"{verdict}:{float(amount):.2f}")
