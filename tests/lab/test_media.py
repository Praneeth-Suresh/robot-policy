"""Offline media links and portable report assets."""

import tempfile
import unittest
from pathlib import Path

from guided_streaming_policy.lab import media


class MediaTests(unittest.TestCase):
    def test_copy_to_report_and_reject_remote_links(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            episode = root / "episode"
            episode.mkdir()
            (episode / "clip.mp4").write_bytes(b"clip")
            portable = media.PortableMedia(root / "report")
            uri = portable.uri(episode, "clip.mp4")
            portable.copy()
            self.assertEqual((root / "report" / uri).read_bytes(), b"clip")
            with self.assertRaisesRegex(ValueError, "offline"):
                portable.uri(episode, "https://example.com/clip.mp4")
            with self.assertRaisesRegex(ValueError, "offline"):
                media.validate_video_uri("https://example.com/clip.mp4")
