"""Structural checks for generated submission files (not policy tests)."""
from pathlib import Path
import re
from pptx import Presentation
from pypdf import PdfReader

root = Path(__file__).resolve().parents[1]
pdf = PdfReader(str(root / "docs/final_report.pdf"))
report_text = " ".join(page.extract_text() or "" for page in pdf.pages)
print(f"Report pages: {len(pdf.pages)} (limit: 10)")
print(f"Report contains final metrics placeholders: {'[N/N]' in report_text}")
print(f"Report contains forbidden acronym: {bool(re.search(r'\bACT\b', report_text))}")
for path in sorted((root / "docs").glob("*.pptx")):
    prs = Presentation(str(path))
    text = " ".join(shape.text for slide in prs.slides for shape in slide.shapes if shape.has_text_frame)
    bounds = []
    for n, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            if shape.left < 0 or shape.top < 0 or shape.left + shape.width > prs.slide_width + 10 or shape.top + shape.height > prs.slide_height + 10:
                bounds.append((n, shape.name))
    print(f"{path.name}: {len(prs.slides)} slides; forbidden acronym={bool(re.search(r'\bACT\b', text))}; out-of-bounds shapes={len(bounds)}")
