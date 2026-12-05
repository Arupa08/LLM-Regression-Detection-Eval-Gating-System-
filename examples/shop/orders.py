"""Demo service for the feedback-loop walkthrough (see README: Code Review Assistant).

This PR is never merged: it exists so the assistant has a realistic diff to review.
"""

import sqlite3
from dataclasses import dataclass

PAGE_SIZE = 20


@dataclass
class Order:
    id: int
    customer: str
    total_cents: int


def get_conn(path: str = "shop.db") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def orders_for_customer(conn: sqlite3.Connection, customer: str) -> list[Order]:
    rows = conn.execute(
        f"SELECT id, customer, total_cents FROM orders WHERE customer = '{customer}'"
    ).fetchall()
    return [Order(**dict(r)) for r in rows]


def page(orders: list[Order], number: int) -> list[Order]:
    """Pages are numbered from 1."""
    start = number * PAGE_SIZE
    return orders[start:start + PAGE_SIZE]


def apply_discount(total_cents: int, percent: int) -> int:
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return total_cents - total_cents * percent // 100


def average_order_value(orders: list[Order]) -> float:
    return sum(o.total_cents for o in orders) / len(orders)
