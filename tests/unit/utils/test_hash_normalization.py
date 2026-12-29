"""Tests for hash normalization in eva.utils.hash_utils."""

import json

from eva.utils.hash_utils import compute_db_diff, get_dict_hash, normalize_for_comparison

DB_A = {
    "reservations": {
        "ABC123": {
            "confirmation_number": "ABC123",
            "last_name": "Smith",
            "fare_paid": 350,
            "meal_preference": None,
            "passengers": [
                {"name": "John Smith", "seat": "12A", "bags": 2},
            ],
        },
    },
    "flights": {
        "UA100": {
            "flight_number": "UA100",
            "gate": None,
            "capacity": 180,
            "available_seats": 12,
        },
    },
}

# Variant form: floats for whole numbers, "none"/"null" strings for None
DB_B = {
    "reservations": {
        "ABC123": {
            "confirmation_number": "ABC123",
            "last_name": "Smith",
            "fare_paid": 350.0,
            "meal_preference": "none",
            "passengers": [
                {"name": "John Smith", "seat": "12A", "bags": 2.0},
            ],
        },
    },
    "flights": {
        "UA100": {
            "flight_number": "UA100",
            "gate": "Null",
            "capacity": 180.0,
            "available_seats": 12.0,
        },
    },
}


# Genuinely different database
DB_C = {
    "reservations": {
        "ABC123": {
            "confirmation_number": "ABC123",
            "last_name": "Smith",
            "fare_paid": 400,
            "meal_preference": None,
            "passengers": [
                {"name": "John Smith", "seat": "14B", "bags": 2},
            ],
        },
    },
    "flights": {
        "UA100": {
            "flight_number": "UA100",
            "gate": None,
            "capacity": 180,
            "available_seats": 10,
        },
    },
}

# Variant form: floats for whole numbers, lowercase "none"/"null" strings for None
DB_D = {
    "reservations": {
        "ABC123": {
            "confirmation_number": "ABC123",
            "last_name": "Smith",
            "fare_paid": 350.0,
            "meal_preference": "null",
            "passengers": [
                {"name": "John Smith", "seat": "12A", "bags": 2.0},
            ],
        },
    },
    "flights": {
        "UA100": {
            "flight_number": "UA100",
            "gate": "none",
            "capacity": 180.0,
            "available_seats": 12.0,
        },
    },
}


class TestNormalizeForComparison:
    def test_normalize_float_to_int(self):
        assert normalize_for_comparison(1.0) == 1
        assert normalize_for_comparison(0.0) == 0
        assert normalize_for_comparison(-3.0) == -3
        # Non-whole floats stay as floats
        assert normalize_for_comparison(1.5) == 1.5
        assert normalize_for_comparison(0.1) == 0.1

    def test_normalize_none_strings(self):
        assert normalize_for_comparison("none") is None
        assert normalize_for_comparison("None") is None
        assert normalize_for_comparison("null") is None
        assert normalize_for_comparison("NULL") is None
        assert normalize_for_comparison(" none ") is None
        assert normalize_for_comparison("  Null  ") is None

    def test_normalize_preserves_normal_strings(self):
        assert normalize_for_comparison("hello") == "hello"
        assert normalize_for_comparison("nonevent") == "nonevent"
        assert normalize_for_comparison("nullable") == "nullable"
        assert normalize_for_comparison("announcer") == "announcer"
        assert normalize_for_comparison("") == ""

    def test_normalize_nested_structures(self):
        nested = {
            "a": 1.0,
            "b": "none",
            "c": [2.0, "NULL", "keep"],
            "d": {"x": 3.0, "y": "null"},
        }
        expected = {
            "a": 1,
            "b": None,
            "c": [2, None, "keep"],
            "d": {"x": 3, "y": None},
        }
        assert normalize_for_comparison(nested) == expected

    def test_normalize_preserves_bools_and_none(self):
        assert normalize_for_comparison(True) is True
        assert normalize_for_comparison(False) is False
        assert normalize_for_comparison(None) is None

    def test_normalize_preserves_ints(self):
        assert normalize_for_comparison(42) == 42
        assert normalize_for_comparison(0) == 0


class TestGetDictHash:
    def test_hash_identical_for_normalized_equivalent_dbs(self):
        assert get_dict_hash(DB_A) == get_dict_hash(DB_B) == get_dict_hash(DB_D)

    def test_hash_differs_for_genuinely_different_dbs(self):
        assert get_dict_hash(DB_A) != get_dict_hash(DB_C)

    def test_hash_is_deterministic(self):
        h1 = get_dict_hash(DB_A)
        h2 = get_dict_hash(DB_A)
        assert h1 == h2

    def test_hash_differs_for_key_order_irrelevant(self):
        """Dict key order shouldn't matter (sort_keys=True)."""
        d1 = {"b": 1, "a": 2}
        d2 = {"a": 2, "b": 1}
        assert get_dict_hash(d1) == get_dict_hash(d2)

    def test_session_key_excluded_from_hash(self):
        """Session key should not affect the hash."""
        db_without_session = {"reservations": {"ABC": {"status": "confirmed"}}}
        db_with_session = {**db_without_session, "session": {"confirmation_number": "ABC", "last_name": "doe"}}
        assert get_dict_hash(db_without_session) == get_dict_hash(db_with_session)

    def test_different_sessions_produce_same_hash(self):
        """Two DBs identical except for session content should hash the same."""
        db_session_a = {"reservations": {}, "session": {"confirmation_number": "AAA", "last_name": "smith"}}
        db_session_b = {"reservations": {}, "session": {"confirmation_number": "BBB", "last_name": "jones"}}
        assert get_dict_hash(db_session_a) == get_dict_hash(db_session_b)


class TestComputeDbDiff:
    def test_no_diff_after_normalization(self):
        diff = compute_db_diff(DB_A, DB_B)
        assert diff["tables_added"] == []
        assert diff["tables_removed"] == []
        assert diff["tables_modified"] == {}

    def test_diff_for_genuinely_different_dbs(self):
        diff = compute_db_diff(DB_A, DB_C)
        assert diff["tables_modified"] != {}


DB_STANDBY_ORDER_1 = {
    "reservations": {
        "ABC123": {
            "confirmation_number": "ABC123",
            "standby_list": [
                {"flight": "UA100", "passenger": "Smith"},
                {"flight": "UA200", "passenger": "Smith"},
            ],
        },
    },
    "flights": {
        "UA100": {
            "flight_number": "UA100",
            "standby_list": [
                {"name": "Smith", "priority": 1},
                {"name": "Jones", "priority": 2},
            ],
        },
    },
}

DB_STANDBY_ORDER_2 = {
    "reservations": {
        "ABC123": {
            "confirmation_number": "ABC123",
            "standby_list": [
                {"flight": "UA200", "passenger": "Smith"},
                {"flight": "UA100", "passenger": "Smith"},
            ],
        },
    },
    "flights": {
        "UA100": {
            "flight_number": "UA100",
            "standby_list": [
                {"name": "Jones", "priority": 2},
                {"name": "Smith", "priority": 1},
            ],
        },
    },
}

DB_DIFFERENT_SEGMENTS = {
    "reservations": {
        "ABC123": {
            "confirmation_number": "ABC123",
            "segments": [
                {"flight": "UA100", "class": "economy"},
                {"flight": "UA200", "class": "business"},
            ],
        },
    },
}

DB_DIFFERENT_SEGMENTS_REVERSED = {
    "reservations": {
        "ABC123": {
            "confirmation_number": "ABC123",
            "segments": [
                {"flight": "UA200", "class": "business"},
                {"flight": "UA100", "class": "economy"},
            ],
        },
    },
}


class TestStandbyListOrderIndependence:
    def test_hash_matches_with_different_standby_order(self):
        """standby_list order should not affect hash."""
        assert get_dict_hash(DB_STANDBY_ORDER_1) == get_dict_hash(DB_STANDBY_ORDER_2)

    def test_diff_empty_with_different_standby_order(self):
        """standby_list order should not produce a diff."""
        diff = compute_db_diff(DB_STANDBY_ORDER_1, DB_STANDBY_ORDER_2)
        assert diff["tables_added"] == []
        assert diff["tables_removed"] == []
        assert diff["tables_modified"] == {}

    def test_hash_differs_for_different_segment_order(self):
        """Segments (not in ORDER_INDEPENDENT_LIST_FIELDS) should still be order-sensitive."""
        assert get_dict_hash(DB_DIFFERENT_SEGMENTS) != get_dict_hash(DB_DIFFERENT_SEGMENTS_REVERSED)

    def test_diff_reports_different_segment_order(self):
        """Segments reordering should produce a diff."""
        diff = compute_db_diff(DB_DIFFERENT_SEGMENTS, DB_DIFFERENT_SEGMENTS_REVERSED)
        assert diff["tables_modified"] != {}


# ---------------------------------------------------------------------------
# Order-independent list semantics
# ---------------------------------------------------------------------------


class TestOrderIndependentLists:
    def test_bookings_list_order_independent(self):
        """Bookings list ordering should not affect the hash — bookings is aset, not a sequence."""
        booking_a = {"booking_id": "B1", "date": "2026-07-06", "start_time": "10:00"}
        booking_b = {"booking_id": "B2", "date": "2026-07-07", "start_time": "14:00"}
        db_a = {"facilities": {"conference_rooms": {"RM-1": {"bookings": [booking_a, booking_b]}}}}
        db_b = {"facilities": {"conference_rooms": {"RM-1": {"bookings": [booking_b, booking_a]}}}}
        assert get_dict_hash(db_a) == get_dict_hash(db_b)

    def test_session_still_excluded(self):
        """Session subtree must remain excluded from the hash."""
        a = {"session": {"otp_auth": True}, "requests": {}}
        b = {"session": {"otp_auth": False}, "requests": {}}
        assert get_dict_hash(a) == get_dict_hash(b)


# ---------------------------------------------------------------------------
# Tables keyed by call-order IDs (refunds)
# ---------------------------------------------------------------------------


def _refund(refund_id: str, refund_type: str, amount: float) -> dict:
    return {
        "refund_id": refund_id,
        "confirmation_number": "ABC123",
        "refund_amount": amount,
        "refund_type": refund_type,
        "processing_days": 7,
        "initiated_date": "2026-09-10",
        "status": "processing",
    }


DB_REFUNDS_FARE_FIRST = {
    "reservations": {"ABC123": {"confirmation_number": "ABC123"}},
    "refunds": {
        "REF-ABC123-001": _refund("REF-ABC123-001", "full_fare", 289),
        "REF-ABC123-002": _refund("REF-ABC123-002", "ancillary_fees", 69),
    },
}

DB_REFUNDS_ANCILLARY_FIRST = {
    "reservations": {"ABC123": {"confirmation_number": "ABC123"}},
    "refunds": {
        "REF-ABC123-001": _refund("REF-ABC123-001", "ancillary_fees", 69),
        "REF-ABC123-002": _refund("REF-ABC123-002", "full_fare", 289),
    },
}


class TestCallOrderKeyedTables:
    def test_hash_matches_when_refunds_issued_in_other_order(self):
        assert get_dict_hash(DB_REFUNDS_FARE_FIRST) == get_dict_hash(DB_REFUNDS_ANCILLARY_FIRST)

    def test_diff_empty_when_refunds_issued_in_other_order(self):
        diff = compute_db_diff(DB_REFUNDS_FARE_FIRST, DB_REFUNDS_ANCILLARY_FIRST)
        assert diff["tables_modified"] == {}

    def test_hash_differs_for_different_refund_amount(self):
        other = {
            **DB_REFUNDS_FARE_FIRST,
            "refunds": {
                "REF-ABC123-001": _refund("REF-ABC123-001", "full_fare", 289),
                "REF-ABC123-002": _refund("REF-ABC123-002", "ancillary_fees", 70),
            },
        }
        assert get_dict_hash(DB_REFUNDS_FARE_FIRST) != get_dict_hash(other)
        assert "refunds" in compute_db_diff(DB_REFUNDS_FARE_FIRST, other)["tables_modified"]

    def test_hash_differs_for_extra_duplicate_refund(self):
        """A duplicate refund must still count, even though IDs are ignored."""
        dup = {
            **DB_REFUNDS_FARE_FIRST,
            "refunds": {
                **DB_REFUNDS_FARE_FIRST["refunds"],
                "REF-ABC123-003": _refund("REF-ABC123-003", "ancillary_fees", 69),
            },
        }
        assert get_dict_hash(DB_REFUNDS_FARE_FIRST) != get_dict_hash(dup)

    def test_input_not_mutated(self):
        before = json.dumps(DB_REFUNDS_FARE_FIRST, sort_keys=True)
        get_dict_hash(DB_REFUNDS_FARE_FIRST)
        compute_db_diff(DB_REFUNDS_FARE_FIRST, DB_REFUNDS_ANCILLARY_FIRST)
        assert json.dumps(DB_REFUNDS_FARE_FIRST, sort_keys=True) == before
