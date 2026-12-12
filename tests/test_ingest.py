from taxrag.ingest import Line, code_table_rows, join_lines


def test_wrapped_lines_are_joined_and_list_items_kept_apart():
    lines = [
        Line(0, 294, 100, "Члан 40."),
        Line(0, 102, 114, "Право на паушално опорезивање не може се"),
        Line(0, 72, 128, "признати обвезнику:"),
        Line(0, 102, 142, "1) који обавља делатност рекламирања;"),
        Line(0, 102, 156, "2) чији је промет већи од"),
        Line(1, 72, 72, "6.000.000 динара."),  # continues on the next page
    ]
    assert join_lines(lines, "indent") == [
        "Члан 40.",
        "Право на паушално опорезивање не може се признати обвезнику:",
        "1) који обавља делатност рекламирања;",
        "2) чији је промет већи од 6.000.000 динара.",
    ]


def test_table_row_carries_header_to_next_page():
    _, header = code_table_rows(
        [["Шифра", "Коефицијент", None], [None, "2022.", "2023."], ["0111", "0.755", "0.711"]], []
    )
    rows, _ = code_table_rows([["6201", "4.126", "4.1"]], header)
    assert rows == ["Шифра: 6201; Коефицијент 2022.: 4.126; Коефицијент 2023.: 4.1"]
