"""Populate the EC.1 workbook template from the two rule CSVs."""
import math
#from statistics import fmean
from statistics import mean as fmean
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

from common import ROOT, RESULTS, CASES, LEVELS, fields, read_cases

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
ET.register_namespace("x", NS[1:-1])


def read_results(directory):
    files = {rule: read_cases(f"{rule}.csv", fields(rule), directory)
             for rule in ("FAFS", "LAR")}
    records = []
    for i in range(1, len(CASES) + 1):
        row = []
        for rule, data in files.items():
            cost = float(data[i][rule + " Cost"])
            gap = float(data[i][rule + " Gap"]) / 100  # Excel stores a fraction.
            if not (math.isfinite(cost) and cost > 0 and math.isfinite(gap)):
                raise ValueError(f"data{i}: invalid {rule} value")
            row.extend([cost, gap])
        if not math.isclose(row[0]*(1+row[1]), row[2]*(1+row[3]),
                            rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError(f"data{i}: the two rules imply different AO costs")
        records.append(row)
    return records


def statistics(records):
    # Group by one factor at a time, never by the cross-product of two factors.
    groups = [(j, level) for j in range(1, 5) for level in LEVELS[j]] + [(None, None)]
    result = {}
    for r, (factor, value) in enumerate(groups, 8):
        values = []
        for xi in LEVELS[0]:
            ids = [j for j, case in enumerate(CASES)
                   if case[0] == xi and (factor is None or case[factor] == value)]
            if len(ids) != (81 if factor is None else 27):
                raise ValueError("Unexpected size for EC.1 group")
            for field in (1, 3):
                gaps = [records[j][field] for j in ids]
                values.extend([fmean(gaps), min(gaps), max(gaps)])
        result.update({f"{c}{r}": v for c, v in zip("EFGHIJKLMNOP", values)})
    return result


def populate(xml, numbers):
    # Preserve the Excel formulas and update their cached values for file viewers.
    sheet = ET.fromstring(xml)
    cells = {c.get("r"): c for c in sheet.iter(NS + "c")}
    for ref, value in numbers.items():
        cell = cells[ref]
        v = cell.find(NS + "v")
        if v is None:
            v = ET.SubElement(cell, NS + "v")
        v.text = str(value)
    #return ET.tostring(sheet, encoding="utf-8", xml_declaration=True)
    return ET.tostring(sheet, encoding="utf-8")


def summarize(directory=RESULTS):
    records = read_results(directory)
    values = {"xl/worksheets/sheet1.xml": statistics(records),
              "xl/worksheets/sheet2.xml": {
                  f"{c}{r}": v for r, row in enumerate(records, 7)
                  for c, v in zip("HIJK", row)}}
    path = directory / "summary.xlsx"
    with ZipFile(ROOT / "EC1_template.xlsx") as template, ZipFile(path, "w", ZIP_DEFLATED) as book:
        for name in template.namelist():
            blob = template.read(name)
            if name in values:
                blob = populate(blob, values[name])
            book.writestr(name, blob)
    print(f"Saved {path}")


if __name__ == "__main__":
    summarize()
