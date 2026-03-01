from __future__ import annotations

import pytest

from src.db.setup import setup_database
from src.tools.inventory import fuzzy_match_item, query_inventory


@pytest.fixture()
def db(tmp_path):
    """Provide a fresh test database in a temp directory."""
    db_path = tmp_path / "inventory.db"
    setup_database(db_path)
    return db_path


# ── query_inventory ──────────────────────────────────────────────────────────


def test_exact_match(db):
    result = query_inventory("WidgetA", db_path=db)
    assert result["found"] is True
    assert result["item"] == "WidgetA"
    assert result["stock"] == 15
    assert result["unit_price"] == 250.00


def test_exact_match_widget_b(db):
    result = query_inventory("WidgetB", db_path=db)
    assert result["found"] is True
    assert result["stock"] == 10


def test_exact_match_gadget_x(db):
    result = query_inventory("GadgetX", db_path=db)
    assert result["found"] is True
    assert result["stock"] == 5


def test_zero_stock_item(db):
    result = query_inventory("FakeItem", db_path=db)
    assert result["found"] is True
    assert result["stock"] == 0


def test_unknown_item_returns_not_found(db):
    result = query_inventory("SuperGizmo", db_path=db)
    assert result["found"] is False


# ── fuzzy_match_item ─────────────────────────────────────────────────────────


def test_fuzzy_widget_a_with_space(db):
    """'Widget A' (with space) must resolve to 'WidgetA' via space-normalization."""
    result = fuzzy_match_item("Widget A", db_path=db)
    assert result["found"] is True
    assert result["best_match"] == "WidgetA"


def test_fuzzy_gadget_x_with_space(db):
    """'Gadget X' (with space) must resolve to 'GadgetX'."""
    result = fuzzy_match_item("Gadget X", db_path=db)
    assert result["found"] is True
    assert result["best_match"] == "GadgetX"


def test_fuzzy_super_gizmo_not_found(db):
    result = fuzzy_match_item("SuperGizmo", db_path=db)
    assert result["found"] is False


def test_fuzzy_mega_sprocket_not_found(db):
    result = fuzzy_match_item("MegaSprocket", db_path=db)
    assert result["found"] is False


def test_fuzzy_widget_c_not_found(db):
    """'WidgetC' differs from 'WidgetA'/'WidgetB' only in last char (~0.857
    similarity) and must NOT be treated as a match at the 0.9 threshold."""
    result = fuzzy_match_item("WidgetC", db_path=db)
    assert result["found"] is False


def test_setup_idempotent(tmp_path):
    """Running setup_database twice must not raise or corrupt data."""
    db_path = tmp_path / "inventory.db"
    setup_database(db_path)
    setup_database(db_path)  # second call
    result = query_inventory("WidgetA", db_path=db_path)
    assert result["found"] is True
    assert result["stock"] == 15
