"""Behavior of silent rollout recording and synchronized video grids."""

import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from PIL import Image
except ImportError:
    Image = None

from guided_streaming_policy.lab.video import FrameRecorder, VideoOptions, compose_videos


class VideoTests(unittest.TestCase):
    def test_options_validate_panel_count(self):
        self.assertTrue(VideoOptions().enabled)
        for panels in (1, 2, 4, 8):
            self.assertEqual(VideoOptions(panels=panels).panels, panels)
        for invalid in (0, 3, -1, 16):
            with self.assertRaises(ValueError):
                VideoOptions(panels=invalid)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                FrameRecorder(Path("unused.mp4"), invalid)

    def test_empty_recording_does_not_leave_video(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.mp4"
            self.assertIsNone(FrameRecorder(path, 5).close())
            self.assertFalse(path.exists())

    @unittest.skipUnless(Image is not None and Path("/bin/false").exists(), "requires Pillow")
    def test_failed_encoder_removes_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.mp4"
            with patch("guided_streaming_policy.lab.video._ffmpeg", return_value="/bin/false"):
                recorder = FrameRecorder(path, 5)
                with self.assertRaises((BrokenPipeError, RuntimeError)):
                    recorder.append(Image.new("RGB", (64, 48)))
                    recorder.close()
            self.assertFalse(path.exists())

    @unittest.skipUnless(
        Image is not None
        and (shutil.which("ffmpeg") is not None or importlib.util.find_spec("imageio_ffmpeg")),
        "video test dependencies are unavailable",
    )
    def test_record_and_compose_freezes_shorter_clip_and_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for index, count in enumerate((2, 4, 2)):
                path = root / f"{index}.mp4"
                recorder = FrameRecorder(path, 2)
                for _ in range(count):
                    color = [(220, 0, 0), (0, 220, 0), (0, 0, 220)][index]
                    recorder.append(Image.new("RGB", (64, 48), color))
                self.assertEqual(recorder.close(success=index == 0, label=str(index)), path)
                paths.append(path)
            outputs = compose_videos(
                [{"uri": str(path), "label": str(i)} for i, path in enumerate(paths)],
                root / "grid.mp4",
                panels=2,
            )
            self.assertEqual(len(outputs), 2)
            executable = shutil.which("ffmpeg")
            if executable is None:
                from imageio_ffmpeg import get_ffmpeg_exe

                executable = get_ffmpeg_exe()
            decoded = subprocess.run(
                [
                    executable,
                    "-v",
                    "error",
                    "-i",
                    str(outputs[0]),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ],
                check=True,
                capture_output=True,
            ).stdout
            frame_size = 640 * 240 * 3
            self.assertEqual(len(decoded) % frame_size, 0)
            self.assertTrue(70 <= len(decoded) // frame_size <= 80)
            offset = len(decoded) - frame_size + (120 * 640 + 160) * 3
            red, green, _ = decoded[offset : offset + 3]
            self.assertGreater(red, 150)
            self.assertLess(green, 70)
            # The left border is green for success and red for failure.
            for index, expected in ((0, "green"), (1, "red")):
                raw = subprocess.run(
                    [
                        executable,
                        "-v",
                        "error",
                        "-i",
                        str(paths[index]),
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-",
                    ],
                    check=True,
                    capture_output=True,
                ).stdout
                frame_bytes = 72 * 80 * 3
                pixel = raw[len(raw) - frame_bytes + (40 * 72 + 1) * 3 :]
                if expected == "green":
                    self.assertGreater(pixel[1], pixel[0] + 40)
                else:
                    self.assertGreater(pixel[0], pixel[1] + 40)


@unittest.skipUnless(
    Image is not None
    and (shutil.which("ffmpeg") is not None or importlib.util.find_spec("imageio_ffmpeg")),
    "video test dependencies are unavailable",
)
class GridVisibilityTests(unittest.TestCase):
    def test_grids_preserve_top_of_each_video_below_title(self):
        from guided_streaming_policy.lab.video import _ffmpeg

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = Image.new("RGB", (320, 240), (200, 0, 0))
            from PIL import ImageDraw

            ImageDraw.Draw(frame).rectangle((0, 0, 319, 12), fill=(255, 255, 255))
            source = root / "source.mp4"
            subprocess.run(
                [
                    _ffmpeg(),
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "320x240",
                    "-r",
                    "1",
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ],
                input=frame.tobytes(),
                check=True,
            )
            for panels in (1, 2, 4, 8):
                with self.subTest(panels=panels):
                    output = compose_videos(
                        [{"uri": str(source), "label": "policy"}] * panels,
                        root / f"grid-{panels}.mp4",
                        panels,
                    )[0]
                    raw = subprocess.run(
                        [
                            _ffmpeg(),
                            "-v",
                            "error",
                            "-i",
                            str(output),
                            "-frames:v",
                            "1",
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            "rgb24",
                            "-",
                        ],
                        check=True,
                        capture_output=True,
                    ).stdout
                    columns = {1: 1, 2: 2, 4: 2, 8: 4}[panels]
                    width = columns * 320
                    for index in range(panels):
                        x = (index % columns) * 320 + 160
                        y = (index // columns) * 240 + 28
                        pixel = raw[(y * width + x) * 3 :][:3]
                        self.assertGreater(min(pixel), 200)


class VideoAvailabilityTests(unittest.TestCase):
    def test_preflight_reports_missing_pillow(self):
        from guided_streaming_policy.lab.video import check_available

        with (
            patch("guided_streaming_policy.lab.video._ffmpeg", return_value="ffmpeg"),
            patch(
                "guided_streaming_policy.lab.video._image_modules",
                side_effect=RuntimeError("Video capture requires Pillow"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "requires Pillow"):
                check_available()

    @unittest.skipUnless(Image is not None, "requires Pillow")
    def test_terminal_unknown_is_not_running(self):
        from PIL import ImageDraw

        from guided_streaming_policy.lab.video import _decorate

        image = Image.new("RGB", (200, 48))
        expected = Image.new("RGB", (208, 80), (48, 52, 59))
        expected.paste(image, (4, 28))
        ImageDraw.Draw(expected).text((7, 7), "UNKNOWN", fill=(255, 255, 255))
        self.assertEqual(_decorate(image, None, "").tobytes(), expected.tobytes())


class OutputSafetyTests(unittest.TestCase):
    @unittest.skipUnless(Image is not None, "requires Pillow")
    def test_recording_does_not_overwrite_existing_video(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.mp4"
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                FrameRecorder(path, 5).append(Image.new("RGB", (64, 48)))
            self.assertEqual(path.read_bytes(), b"existing")

    def test_grid_does_not_overwrite_existing_video(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.mp4"
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                compose_videos([{"uri": "missing.mp4"}], path, panels=1)
            self.assertEqual(path.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
