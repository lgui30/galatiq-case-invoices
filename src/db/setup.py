from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "inventory.db"

SEED_DATA = [
    ("WidgetA", 15, 250.00),
    ("WidgetB", 10, 500.00),
    ("GadgetX", 5, 750.00),
    ("FakeItem", 0, 0.00),
]


def setup_database(db_path: Path = DB_PATH) -> None:
    """Create inventory table and seed it with test data. Idempotent."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inventory (
                item TEXT PRIMARY KEY,
                stock INTEGER NOT NULL,
                unit_price REAL NOT NULL
            )
            """
        )
        for item, stock, unit_price in SEED_DATA:
            conn.execute(
                "INSERT OR REPLACE INTO inventory (item, stock, unit_price) VALUES (?, ?, ?)",
                (item, stock, unit_price),
            )
        conn.commit()
    finally:
        conn.close()


def reset_processed_invoices(db_path: Path = DB_PATH) -> None:
    """Clear the processed_invoices table so batch runs start fresh."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("DELETE FROM processed_invoices")
        conn.commit()
    except sqlite3.OperationalError:
        pass  # table doesn't exist yet — that's fine
    finally:
        conn.close()


if __name__ == "__main__":
    setup_database()
    print(f"Database initialized at {DB_PATH}")
