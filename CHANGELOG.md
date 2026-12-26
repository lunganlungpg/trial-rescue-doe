# Changelog

## Unreleased

- The live page is easier to read and to use: darker links, areas that scroll with the keyboard. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: treatments numbered 1, 2, 3 brought in a treatment 0 without any plot, so an intact trial was reported as broken. Entries 101 to 103 counted as 104 treatments. Numbers are now labels like any other.
- `read_csv` accepts yes/no and 40% for `alive` and capital letters in the header, and names the line of a mistake.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
