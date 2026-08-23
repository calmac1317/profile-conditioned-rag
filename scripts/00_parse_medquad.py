#!/usr/bin/env python3
"""
Parse MedQuAD XML files -> JSONL.
FIX vs earlier version: qtype is read from the <Question> element's
'qtype' attribute (NOT 'QUESTIONTYPE' on <QAPair>), which was returning
"Unknown" for every record.
"""

import os
import json
from pathlib import Path
from lxml import etree

# Keep heavy data OUTSIDE the shared OneDrive folder.
# Change this to wherever you cloned MedQuAD.
MEDQUAD_DIR = os.path.expanduser("~/RAG_local/data/MedQuAD")
OUTPUT_FILE = os.path.expanduser("~/RAG_local/data/medquad_records.jsonl")


def parse_medquad_xml(xml_path: str) -> list:
    records = []
    try:
        tree = etree.parse(xml_path)
        root = tree.getroot()

        focus_elem = root.find(".//Focus")
        focus = focus_elem.text if focus_elem is not None else Path(xml_path).stem

        for qapair in root.findall(".//QAPair"):
            q = qapair.find(".//Question")
            a = qapair.find(".//Answer")

            question = q.text if q is not None and q.text else ""
            answer = a.text if a is not None and a.text else ""
            # FIX: qtype lives on the Question element
            qtype = q.get("qtype", "Unknown") if q is not None else "Unknown"

            if question.strip() and answer.strip():
                records.append({
                    "focus": focus,
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "qtype": qtype,
                    "source_file": Path(xml_path).name,
                })
    except Exception as e:
        print(f"  WARN  error parsing {xml_path}: {e}")
    return records


def parse_medquad_directory(root_dir: str, output_file: str) -> list:
    all_records, xml_count = [], 0
    print(f"Scanning {root_dir} ...\n")
    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".xml"):
                all_records.extend(parse_medquad_xml(os.path.join(root, file)))
                xml_count += 1
    print(f"\nParsed {xml_count} XML files, extracted {len(all_records)} QA records.")

    d = os.path.dirname(output_file)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {output_file}")
    return all_records


if __name__ == "__main__":
    if not os.path.exists(MEDQUAD_DIR):
        print(f"ERROR: {MEDQUAD_DIR} not found. Clone MedQuAD there first:")
        print(f'  mkdir -p ~/RAG_local/data && cd ~/RAG_local/data && '
              f'git clone https://github.com/abachaa/MedQuAD.git')
        raise SystemExit(1)

    recs = parse_medquad_directory(MEDQUAD_DIR, OUTPUT_FILE)
    print("\nSanity check:")
    print(f"  total records: {len(recs)}")
    if recs:
        # show that qtype is now populated, not "Unknown"
        from collections import Counter
        qtypes = Counter(r["qtype"] for r in recs)
        print(f"  qtype distribution (top 5): {qtypes.most_common(5)}")
        print(f"  sample record:\n{json.dumps(recs[0], indent=2)}")
