"""The scripts pin the published specification extracts; keep the pins and files together."""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRACTS = sorted(p for p in (ROOT / "specifications").glob("*.md") if p.name != "README.md")


def test_every_pinned_extract_matches_its_file():
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in EXTRACTS}
    pinned = set()
    for script in sorted((ROOT / "examples").rglob("*.py")):
        text = script.read_text(encoding="utf-8")
        names = set(re.findall(r'specifications/(\w+\.md)"', text))
        for name in names:
            assert digests[name] in text, f"{script.name} pins an old digest of {name}"
        pinned |= names
    # The masked-pair document is a retrospective reconstruction, so no script requires it.
    assert set(digests) - pinned == {"masked_pair_benchmark.md"}
