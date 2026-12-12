"""The feature dictionary of the README (section b) is the request contract, written out.

``serving/contract.py`` is the single source of truth for ``POST /predict`` (ADR 0014, D8), and
the README's table is written from it (``docs/ROADMAP.md``, section 5.2). ``contract_rows``
renders the four columns that come from the schema: the field, its JSON type, its restriction
and its example. The test compares them, field by field and in order, with the README's table.
The two descriptive columns, what the field is and how the model uses it, are prose: they are
not compared.

Every comparison first runs on inputs where the expected problems are known (a synthetic model,
a synthetic table, a mutated README), so a clean result on the real ones means something: the
same pattern as ``tests/test_docs_consistency.py``.

To print the generated columns, the ones the README's table has to carry:
``uv run python -m tests.test_readme_dictionary``.
"""

import json
import sys
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic.fields import FieldInfo

from fraud_detection import settings
from fraud_detection.serving.contract import TransactionRequest

README = settings.ROOT_DIR / "README.md"
SECTION_START = "\n## b · "
HEADER = ("Campo", "Tipo JSON", "Restricción", "Ejemplo", "Qué es", "Cómo lo usa el modelo")
COMPARED = HEADER[1:4]
"""The columns that come from the schema, after the field name itself."""

Row = tuple[str, ...]


def _restriction(schema: dict[str, Any], field: FieldInfo) -> str:
    """The restriction of one field, in the README's words, from its schema and metadata."""
    parts = []
    if "enum" in schema:
        values = [f"`{value}`" for value in schema["enum"]]
        parts.append(", ".join(values[:-1]) + " o " + values[-1] if len(values) > 1 else values[0])
    if "minimum" in schema:
        # The value, not its JSON spelling: for the same ge=0 on a float field, pydantic 2.9
        # writes 0.0 and 2.14 writes 0.
        minimum = schema["minimum"]
        parts.append(f"≥ {int(minimum) if float(minimum).is_integer() else minimum}")
    if any(getattr(item, "allow_inf_nan", True) is False for item in field.metadata):
        parts.append("finito")
    return ", ".join(parts)


def contract_rows(model: type[BaseModel]) -> list[Row]:
    """Field, JSON type, restriction and example of every field of the model, in field order.

    The JSON type, the minimum, the allowed values and the example are read from the JSON
    schema FastAPI publishes in ``/docs``. Finiteness is not in that schema, so it is read from
    the field's metadata (``allow_inf_nan=False``).
    """
    properties = model.model_json_schema()["properties"]
    rows = []
    for name, field in model.model_fields.items():
        schema = properties[name]
        example = f"`{json.dumps(schema['examples'][0])}`"
        rows.append((f"`{name}`", schema["type"], _restriction(schema, field), example))
    return rows


def _cells(line: str) -> Row | None:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return None
    return tuple(cell.strip() for cell in stripped.strip("|").split("|"))


def section_b(text: str) -> str:
    """The README's section b, from its heading to the next section."""
    start = text.index(SECTION_START)
    end = text.find("\n## ", start + len(SECTION_START))
    return text[start:] if end == -1 else text[start:end]


def readme_rows(section: str) -> list[Row] | None:
    """The rows of the table with the dictionary's header, or None if there is no such table."""
    lines = iter(section.splitlines())
    for line in lines:
        if _cells(line) == HEADER:
            next(lines)  # the |---| separator
            rows = []
            for row_line in lines:
                cells = _cells(row_line)
                if cells is None:
                    break
                rows.append(cells)
            return rows
    return None


def compare(readme: list[Row] | None, contract: list[Row]) -> list[str]:
    """One line per disagreement between the README's table and the contract's rows."""
    if readme is None:
        return ["the README's section b has no table with the dictionary's header"]
    problems = []
    listed: dict[str, Row] = {}
    for row in readme:
        if len(row) != len(HEADER):
            problems.append(f"malformed row: {row}")
            continue
        if row[0] in listed:
            problems.append(f"listed twice: {row[0]}")
        listed[row[0]] = row
    expected = {row[0]: row for row in contract}
    for name in expected:
        if name not in listed:
            problems.append(f"missing from the README: {name}")
    for name in listed:
        if name not in expected:
            problems.append(f"not in the contract: {name}")
    if not problems and list(listed) != list(expected):
        problems.append(f"order differs: README {list(listed)}, contract {list(expected)}")
    for name in expected.keys() & listed.keys():
        for column, written, actual in zip(
            COMPARED, listed[name][1:4], expected[name][1:], strict=True
        ):
            if written != actual:
                problems.append(f"{name}, {column}: README {written!r}, contract {actual!r}")
    return sorted(problems)


def readme_problems(text: str, model: type[BaseModel] = TransactionRequest) -> list[str]:
    """Compare the dictionary table of a README text with a request model."""
    return compare(readme_rows(section_b(text)), contract_rows(model))


# --- The instrument, on inputs whose answer is known ---------------------------------------


class _Synthetic(BaseModel):
    """A request model whose rows are written by hand in the test below."""

    model_config = ConfigDict(extra="forbid", strict=True)

    count: int = Field(ge=1, examples=[3])
    kind: str = Field(examples=["A"], json_schema_extra={"enum": ["A", "B"]})
    size: float = Field(ge=0, allow_inf_nan=False, examples=[2.5])
    ratio: float = Field(ge=0.5, examples=[0.75])
    label: str = Field(examples=["x"])


def test_contract_rows_of_a_known_model() -> None:
    assert contract_rows(_Synthetic) == [
        ("`count`", "integer", "≥ 1", "`3`"),
        ("`kind`", "string", "`A` o `B`", '`"A"`'),
        ("`size`", "number", "≥ 0, finito", "`2.5`"),
        ("`ratio`", "number", "≥ 0.5", "`0.75`"),
        ("`label`", "string", "", '`"x"`'),
    ]


def test_compare_finds_every_known_problem() -> None:
    contract = [
        ("`a`", "integer", "≥ 1", "`1`"),
        ("`b`", "number", "≥ 0, finito", "`0.0`"),
        ("`c`", "string", "`X` o `Y`", '`"X"`'),
    ]
    readme = [
        ("`a`", "number", "≥ 1", "`1`", "qué", "cómo"),
        ("`b`", "number", "≥ 0", "`0.0`", "qué", "cómo"),
        ("`z`", "string", "", '`"z"`', "qué", "cómo"),
        ("`a`", "integer", "≥ 1", "`1`"),
    ]
    assert compare(readme, contract) == sorted(
        [
            "`a`, Tipo JSON: README 'number', contract 'integer'",
            "`b`, Restricción: README '≥ 0', contract '≥ 0, finito'",
            "malformed row: ('`a`', 'integer', '≥ 1', '`1`')",
            "missing from the README: `c`",
            "not in the contract: `z`",
        ]
    )


def test_compare_finds_a_reordered_table() -> None:
    contract = [("`a`", "integer", "", "`1`"), ("`b`", "integer", "", "`2`")]
    readme = [("`b`", "integer", "", "`2`", "", ""), ("`a`", "integer", "", "`1`", "", "")]
    assert compare(readme, contract) == [
        "order differs: README ['`b`', '`a`'], contract ['`a`', '`b`']"
    ]


def test_compare_finds_a_missing_table() -> None:
    assert compare(readme_rows("## b · Sin tabla\n\nTexto.\n"), []) == [
        "the README's section b has no table with the dictionary's header"
    ]


# --- The real README against the real contract ---------------------------------------------


def test_the_readme_dictionary_is_the_contract() -> None:
    problems = readme_problems(README.read_text(encoding="utf-8"))
    assert not problems, "README section b and serving/contract.py disagree:\n" + "\n".join(
        problems
    )


def test_a_contract_change_fails_against_the_real_readme() -> None:
    """Control: the same README against a contract whose ``step`` accepts 0 must fail."""
    fields: dict[str, Any] = {
        name: (field.annotation, field) for name, field in TransactionRequest.model_fields.items()
    }
    fields["step"] = (int, Field(ge=0, examples=[450]))
    loosened = create_model("Loosened", __config__=TransactionRequest.model_config, **fields)
    assert readme_problems(README.read_text(encoding="utf-8"), loosened) == [
        "`step`, Restricción: README '≥ 1', contract '≥ 0'"
    ]


def test_a_readme_edit_fails_against_the_real_contract() -> None:
    """Control: the real README with the restriction of ``amount`` edited must fail."""
    text = README.read_text(encoding="utf-8")
    edited = text.replace("| `amount` | number | ≥ 0, finito |", "| `amount` | number | ≥ 0 |")
    assert edited != text, "the control did not find the amount row it edits"
    assert readme_problems(edited) == [
        "`amount`, Restricción: README '≥ 0', contract '≥ 0, finito'"
    ]


@pytest.mark.parametrize("field", list(TransactionRequest.model_fields))
def test_every_contract_field_is_required(field: str) -> None:
    """The table lists the request's fields; all of them are required, none optional."""
    assert field in TransactionRequest.model_json_schema()["required"]


def test_the_contract_admits_no_other_field() -> None:
    """The table is the whole request: any other field is refused (extra="forbid")."""
    assert TransactionRequest.model_json_schema()["additionalProperties"] is False


if __name__ == "__main__":
    # UTF-8 whatever the console's code page: on Windows it is cp1252, which has no "≥".
    for generated in contract_rows(TransactionRequest):
        sys.stdout.buffer.write(("| " + " | ".join(generated) + " |\n").encode("utf-8"))
