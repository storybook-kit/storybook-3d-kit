"""tools/deliver.py refuses a page whose record links lamps, or does not say whether it does."""
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("deliver", ROOT / "tools" / "deliver.py")
deliver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deliver)


def page(d, **record):
    """A verified, committed 3200 x 1600 page in folder d, with `record` laid over its record."""
    buf = io.BytesIO()
    Image.new("RGB", (3200, 1600), (200, 180, 140)).save(buf, "PNG")
    png = d / "page.png"
    png.write_bytes(buf.getvalue())
    rec = {"image": "page.png", "png_sha256": hashlib.sha256(buf.getvalue()).hexdigest(), "size": [3200, 1600],
           "verified": {"identical": True}, "source": {"dirty": False}, "linked": []}
    rec.update(record)
    rec = {k: v for k, v in rec.items() if v is not None}
    path = d / "page.json"
    path.write_text(json.dumps(rec))
    return path


class LinkedLamps(unittest.TestCase):
    def refusal(self, **record):
        with tempfile.TemporaryDirectory() as d:
            problems = []
            out = deliver.deliver("HONEY-01", page(Path(d), **record), Path(d), ROOT, problems)
            self.assertIsNone(out)
            return " ".join(problems)

    def test_a_page_that_links_lamps_is_refused(self):
        said = self.refusal(linked=["eye light: lights only 'Clover.eyes'"])
        self.assertIn("links lamps", said)
        self.assertIn("Clover.eyes", said)

    def test_a_record_that_does_not_say_is_refused(self):
        self.assertIn("render it again", self.refusal(linked=None))


if __name__ == "__main__":
    unittest.main()
