"""Fill the two EC.1 worksheets from the B2 cost comparison, retaining Excel formulas."""
import math
from io import BytesIO
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile
from tempfile import TemporaryDirectory
from pathlib import Path

from common import (ROOT, RESULTS, CASES, LEVELS, COMPARISON, COST_AO,
                    COST_OPT, COST_FIELDS, read_cases)
from evaluate import gap_percent

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
ET.register_namespace("x", NS[1:-1])


def read_results(directory):
    data = read_cases(COMPARISON, COST_FIELDS, directory)
    records = []
    for i in range(1, len(CASES)+1):
        row = data[i]
        a, b = float(row[COST_AO]), float(row[COST_OPT])
        pct = gap_percent(a, b)
        if not math.isclose(pct, float(row["Gap"]), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{COMPARISON}: inconsistent percentage in case {i}")
        # CSV stores percentage points. Excel applies its own percentage format.
        records.append((a, b, pct/100.0))
    return records


def statistics(records):
    """Cache the same values as the template formulas for noncalculating viewers."""
    result = {}
    groups = [(k, v) for k in range(1, 5) for v in LEVELS[k]] + [(None, None)]
    for r, (factor, level) in enumerate(groups, 8):
        for xi, columns in zip(LEVELS[0], ("EFG", "HIJ")):
            gaps = [row[2] for c, row in zip(CASES, records)
                    if c[0] == xi and (factor is None or c[factor] == level)]
            if len(gaps) != (81 if factor is None else 27):
                raise ValueError(f"Unexpected group size in EC.1 row {r}")
            result[f"D{r}"] = len(gaps)
            for col, val in zip(columns, (mean(gaps), min(gaps), max(gaps))):
                result[f"{col}{r}"] = val

    for r, xi in enumerate((*LEVELS[0], None), 25):
        subset = [row for c, row in zip(CASES, records) if xi is None or c[0] == xi]
        ao, lar, gaps = zip(*subset)
        metrics = (len(gaps), mean(ao), mean(lar), mean(gaps), min(gaps), max(gaps),
                   gaps.count(0), sum(v > 0 for v in gaps))
        for col, val in zip("CDEFGHIJ", metrics):
            result[f"{col}{r}"] = val
    return result


def populate(xml, numbers):
    sheet = ET.fromstring(xml)
    cells = {cell.get("r"): cell for cell in sheet.iter(NS+"c")}
    for ref, value in numbers.items():
        cell = cells[ref]
        for inline in cell.findall(NS+"is"):
            cell.remove(inline)
        cell.set("t", "n")
        v = cell.find(NS+"v")
        if v is None:
            v = ET.SubElement(cell, NS+"v")
        v.text = str(value)
    # ElementTree.write supports XML declarations on Python 3.7.
    buffer = BytesIO()
    ET.ElementTree(sheet).write(buffer, encoding="utf-8", xml_declaration=True)
    return buffer.getvalue()


def summarize(directory=RESULTS):
    records = read_results(directory)
    values = {"xl/worksheets/sheet1.xml": statistics(records),
              "xl/worksheets/sheet2.xml": {
                  f"{col}{r}": value for r, row in enumerate(records, 7)
                  for col, value in zip("HIJ", row)}}
    target = directory / "summary.xlsx"
    with TemporaryDirectory(dir=directory.parent) as tmp:
        path = Path(tmp) / target.name
        with ZipFile(ROOT / "EC1_template.xlsx") as source, ZipFile(path, "w", ZIP_DEFLATED) as out:
            for name in source.namelist():
                content = source.read(name)
                if name in values:
                    content = populate(content, values[name])
                out.writestr(name, content)
        path.replace(target)
    print(f"Updated summary for {len(records)} cases.")


import csv, math
from pathlib import Path
from statistics import mean
KEYS = ('xi_mean','u_range','u_mean','u_sigma','p_ns')
COST = 'unscaled objective value'

def read_optimal_costs(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        result = {}
        for row in csv.DictReader(f):
            key = tuple(row[k].strip().replace(' ', '') if k == 'u_range' else float(row[k]) for k in KEYS)
            if key in result:
                raise ValueError('Duplicate case: {}'.format(key))
            result[key] = float(row[COST])
        return result

def summarize_optimal_costs(directory, ao_name='AO.csv', lar_name='LAR.csv'):
    ao = read_optimal_costs(directory / ao_name)
    lar = read_optimal_costs(directory / lar_name)
    if ao.keys() != lar.keys():
        raise ValueError('AO and LAR case keys differ')
    records = []
    for key, a in sorted(ao.items()):
        b = lar[key]
        if not math.isfinite(a) or not math.isfinite(b) or a <= 0:
            raise ValueError('Invalid costs: {}'.format(key))
        records.append((key,a,b,100*(a-b)/a))
    xis = sorted({k[0] for k in ao})
    groups = [(j,v) for j in range(1,5) for v in sorted({k[j] for k in ao})] + [(None,'Overall')]
    with (directory/'optimal_cost_gap_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['Factor','Level']+[f'{xi:g}_{metric}' for xi in xis for metric in ('Count','Mean (%)','Min (%)','Max (%)')])
        for j,v in groups:
            row=[KEYS[j] if j is not None else 'Overall',v if j is not None else 'All']
            for xi in xis:
                gaps=[g for k,a,b,g in records if k[0]==xi and (j is None or k[j]==v)]
                row.extend([len(gaps),mean(gaps),min(gaps),max(gaps)])
            w.writerow(row)
    with (directory/'optimal_cost_gap_cases.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(list(KEYS)+['AO optimal cost','LAR optimal cost','Gap (%)'])
        for k,a,b,g in records: w.writerow(list(k)+[a,b,g])
    return records


if __name__ == "__main__":
    summarize()
    summarize_optimal_costs(RESULTS)
