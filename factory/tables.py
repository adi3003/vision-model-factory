"""Downloads as CSV files."""
import csv
import io

from fastapi.responses import Response


def safe_cell(value):
    """A cell that starts with = or + can run as a formula in Excel. A quote in front of it stops that."""
    return f"'{value}" if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t") else value


def csv_reply(name: str, rows: list[dict], columns: list[str]) -> Response:
    """Send rows as a CSV file. The mark at the start tells Excel that the text is UTF-8."""
    output = io.StringIO()
    writer = csv.DictWriter(output, columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: safe_cell(value) for key, value in row.items()} for row in rows)
    return Response("\ufeff" + output.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}"'})
