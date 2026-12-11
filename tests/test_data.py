import json

import pytest

from rag_assistant.data import load_dataset


def test_csv_parses_records_and_preserves_csv_row_numbers():
    result = load_dataset(b"name,price\nTent,20\nPack,30\n", "products.csv")
    assert [document["source_id"] for document in result.documents] == [
        "row-2",
        "row-3",
    ]
    assert result.documents[0]["record"]["price"] == 20


def test_json_object_list_and_nested_fields_are_supported():
    payload = json.dumps([{"name": "Tent", "details": {"capacity": 2}}]).encode()
    result = load_dataset(payload, "products.json")
    assert result.documents[0]["source_id"] == "record-1"
    assert "details.capacity: 2" in result.documents[0]["text"]


def test_blank_and_duplicate_rows_are_removed_and_reported():
    result = load_dataset(
        b"name,price\nTent,20\nTent,20\n,\nPack,\n", "products.csv"
    )
    assert result.stats["records_read"] == 4
    assert result.stats["valid_records"] == 2
    assert result.stats["duplicate_records"] == 1
    assert result.stats["empty_records"] == 1
    assert result.stats["missing_by_column"] == {"name": 1, "price": 2}


@pytest.mark.parametrize(
    "filename,contents",
    [
        ("products.txt", b"name\nTent"),
        ("products.json", b"[1, 2]"),
        ("products.csv", b""),
    ],
)
def test_invalid_or_empty_input_has_clear_error(filename, contents):
    with pytest.raises((ValueError, json.JSONDecodeError)):
        load_dataset(contents, filename)


def test_json_single_record_object_is_supported():
    result = load_dataset(b'{"name":"Tent","price":20}', "product.json")
    assert result.documents[0]["record"] == {"name": "Tent", "price": 20}
