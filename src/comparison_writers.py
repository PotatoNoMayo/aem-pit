"""Excel and Markdown writers for comparison tables."""

from comparison_common import COMPARISON_MD_FILE, COMPARISON_XLSX_FILE
from utils import ensure_project_directories


def write_excel(tables):
    """Write all comparison tables to a formatted Excel workbook."""
    import pandas as pd

    ensure_project_directories()
    with pd.ExcelWriter(COMPARISON_XLSX_FILE, engine="openpyxl") as writer:
        for sheet_name, table in tables.items():
            safe_sheet_name = sheet_name[:31]
            table.to_excel(writer, sheet_name=safe_sheet_name, index=False)

        workbook = writer.book
        for worksheet in workbook.worksheets:
            worksheet.freeze_panes = "A2"
            style_header_row(worksheet)
            auto_adjust_columns(worksheet)


def style_header_row(worksheet):
    """Apply simple formatting to the header row of an Excel worksheet."""
    from openpyxl.styles import Alignment, Font, PatternFill

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    for row in worksheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")


def auto_adjust_columns(worksheet):
    """Auto-adjust Excel column widths with reasonable limits."""
    from openpyxl.utils import get_column_letter

    for column_cells in worksheet.columns:
        column_letter = get_column_letter(column_cells[0].column)
        max_length = 0
        for cell in column_cells:
            cell_value = "" if cell.value is None else str(cell.value)
            longest_line = max(cell_value.split("\n"), key=len, default="")
            max_length = max(max_length, len(longest_line))
        worksheet.column_dimensions[column_letter].width = min(
            max(max_length + 2, 12), 65
        )


def write_markdown(tables, best_prediction_model):
    """Write all comparison tables to one Markdown file."""
    ensure_project_directories()
    lines = [
        "# NCVM Comparison Tables",
        "",
        "These tables consolidate dataset settings, sensing modes, DSP features, validation results, and model performance for the NCVM simulation study.",
        "",
    ]

    if best_prediction_model:
        lines.append(f"Prediction trend tables use: **{best_prediction_model}**.")
        lines.append("")

    for title, table in tables.items():
        lines.append(f"## {title}")
        lines.append("")
        lines.append(dataframe_to_markdown(table))
        lines.append("")

    COMPARISON_MD_FILE.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_markdown(table):
    """Convert a DataFrame to a Markdown table without extra dependencies."""
    display = table.copy()
    display = display.fillna("")
    for column in display.columns:
        display[column] = display[column].map(format_markdown_cell)

    headers = list(display.columns)
    rows = display.values.tolist()
    widths = []
    for index, header in enumerate(headers):
        row_widths = [len(str(row[index])) for row in rows]
        widths.append(max([len(str(header))] + row_widths))

    header_line = "| " + " | ".join(
        str(header).ljust(widths[index]) for index, header in enumerate(headers)
    ) + " |"
    separator_line = "| " + " | ".join("-" * width for width in widths) + " |"

    row_lines = []
    for row in rows:
        row_lines.append(
            "| " + " | ".join(
                str(value).ljust(widths[index]) for index, value in enumerate(row)
            ) + " |"
        )

    return "\n".join([header_line, separator_line] + row_lines)


def format_markdown_cell(value):
    """Escape Markdown table characters and keep cells readable."""
    text = str(value)
    text = text.replace("|", "\\|")
    text = text.replace("\n", "<br>")
    return text
