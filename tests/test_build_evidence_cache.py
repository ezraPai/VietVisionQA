"""Verify that a T-011 batch keeps going and resumes from valid cache entries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.perception.evidence import perceive
from src.perception.build_evidence_cache import main


class T011ResumeTests(unittest.TestCase):
    def test_failure_does_not_replace_or_stop_valid_evidence(self):
        image = SimpleNamespace(size=(240, 160))
        valid_reply = json.dumps({
            "summary": "A sample document.",
            "regions": [{"kind": "text", "bbox_2d": [100, 100, 500, 600], "text": "123"}],
        })
        samples = {
            image_id: (image_id.removeprefix("vig_") + ".jpg", "https://example.com/" + image_id)
            for image_id in ("vig_cached", "vig_failed", "vig_later")
        }

        def read_image(filename, source_url, image_dir):
            if filename == "failed.jpg":
                raise OSError("Temporary image read error.")
            return image

        with TemporaryDirectory(prefix="vietvisionqa-t011-test-") as temporary:
            cache = Path(temporary)
            perceive(
                image_id="vig_cached", source_path=samples["vig_cached"][1],
                load_image=lambda: image, generate=lambda _image, _prompt: valid_reply, cache_root=cache,
            )
            cached = cache / "perc_v1" / "vig_cached.json"
            original = cached.read_bytes()
            generate = Mock(return_value=valid_reply)

            with (
                patch("src.perception.build_evidence_cache._image_sources", return_value=samples),
                patch("src.perception.build_evidence_cache._load_generator", return_value=generate) as load_generator,
                patch("src.perception.build_evidence_cache._read_image", side_effect=read_image) as open_image,
                patch("builtins.print"),
            ):
                self.assertEqual(main(["--cache-root", str(cache)]), 1)
                open_image.assert_any_call("later.jpg", samples["vig_later"][1], None)
                self.assertEqual(open_image.call_count, 2)
                self.assertTrue((cache / "perc_v1" / "vig_later.json").is_file())
                self.assertFalse((cache / "perc_v1" / "vig_failed.json").exists())
                self.assertEqual(cached.read_bytes(), original)
                failed = json.loads((cache / "evidence_cache_failures.jsonl").read_bytes())
                self.assertEqual(failed["image_id"], "vig_failed")

                self.assertEqual(main(["--cache-root", str(cache), "--check-cache"]), 0)
                load_generator.assert_called_once()
                self.assertEqual(generate.call_count, 1)


if __name__ == "__main__":
    unittest.main()
