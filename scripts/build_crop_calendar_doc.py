"""Write knowledge/jharkhand-crop-calendar.md from app/services/crop_calendar.py.

Run after changing the crop calendar; tests/test_crops.py fails if the two drift apart.
    python scripts/build_crop_calendar_doc.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.crop_calendar import CROPS  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "knowledge" / "jharkhand-crop-calendar.md"


def render() -> str:
    crops = ", ".join(k for k in CROPS)
    lines = ["---", "topic: crops", f"crops: {crops}", "---", "",
             "# Jharkhand crop calendar and growth stages", "",
             "Typical timings for common varieties in Jharkhand (days after sowing; for potato, after planting).",
             "Varieties differ: confirm with the KVK or Kisan Call Centre (1800-180-1551).", ""]
    for key, c in CROPS.items():
        lines += [f"## {c['en']} ({c['hi']}) - {key}",
                  f"- Season: {c['season'].title()}",
                  f"- Sowing time: {c['sowing']['en']}",
                  f"- Land and soil: {c['soil']['en']}",
                  f"- Seed rate and spacing: {c['seed']['en']}",
                  f"- Varieties suited to Jharkhand: {c['varieties']}",
                  "- Growth stages:"]
        lines += [f"  - {s.en} ({s.hi}): day {s.start}-{s.end}" for s in c["stages"]]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8")
    print(f"wrote {OUT}")
