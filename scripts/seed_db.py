"""Seed the Enterprise SaaS Operations relational database.

Works seamlessly against either PostgreSQL (Docker/AWS) or SQLite (local tests)
using the configured DATABASE_URL.

Schema:
- customers: Enterprise accounts with tier (Platinum/Gold/Silver), MRR, billing status
- orders: Commercial subscription orders and invoice status
- support_tickets: P1/P2/P3 support tickets with response_minutes, error_code, and status
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    insert,
    select,
)

from agentic_rag.config import get_settings

metadata = MetaData()

customers = Table(
    "customers",
    metadata,
    Column("customer_id", String(20), primary_key=True),
    Column("company_name", String(120), nullable=False),
    Column("tier", String(20), nullable=False),  # Platinum, Gold, Silver
    Column("mrr_usd", Float, nullable=False),
    Column("billing_status", String(20), nullable=False),  # current, past_due
    Column("account_manager", String(80), nullable=False),
)

orders = Table(
    "orders",
    metadata,
    Column("order_id", String(20), primary_key=True),
    Column("customer_id", String(20), ForeignKey("customers.customer_id"), nullable=False),
    Column("plan_name", String(80), nullable=False),
    Column("amount_usd", Float, nullable=False),
    Column("status", String(30), nullable=False),  # active, disputed, paid, pending
    Column("created_at", DateTime, nullable=False),
)

support_tickets = Table(
    "support_tickets",
    metadata,
    Column("ticket_id", String(20), primary_key=True),
    Column("customer_id", String(20), ForeignKey("customers.customer_id"), nullable=False),
    Column("order_id", String(20), ForeignKey("orders.order_id"), nullable=True),
    Column("severity", String(10), nullable=False),  # P1, P2, P3
    Column("error_code", String(40), nullable=False),
    Column("summary", String(255), nullable=False),
    Column("response_minutes", Integer, nullable=False),
    Column("downtime_minutes", Integer, nullable=False),
    Column("status", String(20), nullable=False),  # open, resolved
    Column("created_at", DateTime, nullable=False),
)


SEED_CUSTOMERS = [
    {
        "customer_id": "CUST-1001",
        "company_name": "Acme FinTech Corp",
        "tier": "Gold",
        "mrr_usd": 12000.0,
        "billing_status": "current",
        "account_manager": "Elena Rostova",
    },
    {
        "customer_id": "CUST-1002",
        "company_name": "Helios Health Systems",
        "tier": "Platinum",
        "mrr_usd": 40000.0,
        "billing_status": "current",
        "account_manager": "Marcus Vance",
    },
    {
        "customer_id": "CUST-1003",
        "company_name": "Northstar Logistics",
        "tier": "Silver",
        "mrr_usd": 3500.0,
        "billing_status": "current",
        "account_manager": "Priya Nair",
    },
    {
        "customer_id": "CUST-1004",
        "company_name": "Orbit Retail Group",
        "tier": "Gold",
        "mrr_usd": 8000.0,
        "billing_status": "past_due",
        "account_manager": "Elena Rostova",
    },
]

SEED_ORDERS = [
    {
        "order_id": "ORD-1042",
        "customer_id": "CUST-1001",
        "plan_name": "Acme Cloud Business Gold Annual",
        "amount_usd": 144000.0,
        "status": "active",
        "created_at": datetime(2026, 1, 10, 9, 0, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1058",
        "customer_id": "CUST-1002",
        "plan_name": "Acme Cloud Enterprise Platinum",
        "amount_usd": 480000.0,
        "status": "active",
        "created_at": datetime(2026, 2, 1, 12, 30, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1071",
        "customer_id": "CUST-1003",
        "plan_name": "Acme Cloud Standard Silver",
        "amount_usd": 42000.0,
        "status": "paid",
        "created_at": datetime(2026, 3, 5, 14, 15, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1089",
        "customer_id": "CUST-1004",
        "plan_name": "Acme Cloud Business Gold Monthly",
        "amount_usd": 8000.0,
        "status": "disputed",
        "created_at": datetime(2026, 11, 2, 8, 45, tzinfo=UTC),
    },
]

SEED_TICKETS = [
    # Qualifying Gold P1 breach: response 94 min > 60 min Gold SLA -> 15% of $12,000 = $1,800 (VP Finance, FIN-204)
    {
        "ticket_id": "TKT-9012",
        "customer_id": "CUST-1001",
        "order_id": "ORD-1042",
        "severity": "P1",
        "error_code": "ERR-DB-POOL-EXHAUSTED",
        "summary": "Primary database connection pool exhausted causing checkout API 500s",
        "response_minutes": 94,
        "downtime_minutes": 72,
        "status": "resolved",
        "created_at": datetime(2026, 11, 20, 15, 10, tzinfo=UTC),
    },
    # Non-qualifying maintenance window (ERR-SLA-MAINT -> Section 4.1 exclusion -> $0 credit)
    {
        "ticket_id": "TKT-9015",
        "customer_id": "CUST-1002",
        "order_id": "ORD-1058",
        "severity": "P1",
        "error_code": "ERR-SLA-MAINT",
        "summary": "API unavailable during pre-announced 72h scheduled maintenance window",
        "response_minutes": 25,
        "downtime_minutes": 30,
        "status": "resolved",
        "created_at": datetime(2026, 11, 24, 3, 0, tzinfo=UTC),
    },
    # Qualifying Platinum P1 breach: response 22 min > 15 min Platinum SLA -> 25% of $40,000 = $10,000 (CFO + GC, FIN-309)
    {
        "ticket_id": "TKT-9018",
        "customer_id": "CUST-1002",
        "order_id": "ORD-1058",
        "severity": "P1",
        "error_code": "ERR-AUTH-503",
        "summary": "Regional SSO identity broker timeout blocking enterprise logins",
        "response_minutes": 22,
        "downtime_minutes": 48,
        "status": "open",
        "created_at": datetime(2026, 12, 2, 18, 20, tzinfo=UTC),
    },
    # Excluded rate-limit customer fault (ERR-RATE-429 -> Section 4.2 exclusion -> $0 credit)
    {
        "ticket_id": "TKT-9021",
        "customer_id": "CUST-1003",
        "order_id": "ORD-1071",
        "severity": "P2",
        "error_code": "ERR-RATE-429",
        "summary": "Bulk sync job throttled after exceeding API burst quota",
        "response_minutes": 180,
        "downtime_minutes": 0,
        "status": "resolved",
        "created_at": datetime(2026, 12, 3, 11, 5, tzinfo=UTC),
    },
    # Qualifying Silver P1 breach: response 310 min > 240 min Silver SLA -> 10% of $3,500 = $350 (Support Lead, FIN-101)
    {
        "ticket_id": "TKT-9024",
        "customer_id": "CUST-1003",
        "order_id": "ORD-1071",
        "severity": "P1",
        "error_code": "ERR-DB-POOL-EXHAUSTED",
        "summary": "Warehouse tracking endpoint timed out during connection spike",
        "response_minutes": 310,
        "downtime_minutes": 95,
        "status": "open",
        "created_at": datetime(2026, 12, 5, 6, 40, tzinfo=UTC),
    },
]


def seed_database(database_url: str | None = None) -> dict[str, int]:
    """Create tables and idempotently seed Enterprise SaaS Ops sample data."""
    url = database_url or get_settings().database_url
    engine = create_engine(url, future=True)
    metadata.create_all(engine)

    with engine.begin() as conn:
        # Clear in reverse FK order so re-running is idempotent
        conn.execute(delete(support_tickets))
        conn.execute(delete(orders))
        conn.execute(delete(customers))

        conn.execute(insert(customers), SEED_CUSTOMERS)
        conn.execute(insert(orders), SEED_ORDERS)
        conn.execute(insert(support_tickets), SEED_TICKETS)

    with engine.connect() as conn:
        counts = {
            "customers": len(conn.execute(select(customers)).all()),
            "orders": len(conn.execute(select(orders)).all()),
            "support_tickets": len(conn.execute(select(support_tickets)).all()),
        }
    engine.dispose()
    return counts


if __name__ == "__main__":
    summary = seed_database()
    print(f"Seeded database ({get_settings().database_url}): {summary}")
