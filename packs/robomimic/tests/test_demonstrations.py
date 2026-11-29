"""The HDF5 reader: lazy, read-only, with split provenance taken from the file's own masks."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from gsp_lab_robomimic.adapter import RobomimicTask
from gsp_lab_robomimic.demonstrations import read_demonstrations
from support import REPO_ROOT

from guided_streaming_policy.lab import doctor, schema

HAS_H5PY = importlib.util.find_spec("h5py") is not None
STEPS = 5


def write_dataset(
    path: Path, *, env_name: str = "PickPlaceCan", object_width: int = 14,
    masks: dict[str, list[str]] | None = None, scale: float = 1.0,
) -> None:
    import h5py

    with h5py.File(path, "w") as target:
        data = target.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": env_name, "env_version": "1.5.1"})
        for index in (0, 1, 10):
            demo = data.create_group(f"demo_{index}")
            obs = demo.create_group("obs")
            base = [[0.1 * row + index for _ in range(object_width)] for row in range(STEPS)]
            obs["object"] = base
            obs["robot0_eef_pos"] = [[0.1 * row, 0.0, 1.0] for row in range(STEPS)]
            obs["robot0_eef_quat"] = [[0.0, 0.0, 0.0, 1.0]] * STEPS
            obs["robot0_gripper_qpos"] = [[0.02, -0.02]] * STEPS
            demo["actions"] = [
                [scale * (0.4 + 0.1 * row), scale * 0.3, scale * 1.0, 0.1, 0.2, 0.3, -1.0]
                for row in range(STEPS)]
        if masks is not None:
            group = target.create_group("mask")
            for name, members in masks.items():
                group[name] = [member.encode() for member in members]


@unittest.skipUnless(HAS_H5PY, "h5py is not installed (the robomimic extra provides it)")
class SyntheticFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "low_dim_abs.hdf5"

    def read(self) -> list[schema.Episode]:
        return list(read_demonstrations(self.path, created_at="2026-01-01T00:00:00Z"))

    def test_episodes_follow_demo_order_and_use_the_files_own_split_masks(self) -> None:
        write_dataset(self.path, masks={"train": ["demo_1", "demo_10"], "valid": ["demo_0"]})
        episodes = self.read()
        self.assertEqual([e.manifest["episode_id"] for e in episodes],
                         ["demo_0", "demo_1", "demo_10"])
        self.assertEqual([e.manifest["split"] for e in episodes], ["valid", "train", "train"])
        self.assertIn("mask/train", episodes[0].manifest["split_source"])
        self.assertEqual(episodes[0].manifest["condition"], "can")

    def test_fields_times_and_actions_are_converted(self) -> None:
        write_dataset(self.path, masks={"train": ["demo_0"], "valid": ["demo_1", "demo_10"]})
        episode = self.read()[0]
        self.assertEqual(len(episode.steps), STEPS)
        step = episode.steps[2]
        self.assertAlmostEqual(step["t"], 0.1)
        declared = episode.manifest["observation_schema"]["fields"]
        self.assertEqual(sorted(step["obs"]), sorted(declared))
        self.assertEqual(len(step["obs"]["object_pos"]), 3)
        self.assertEqual(step["action_executed"]["target_rot"], [0.1, 0.2, 0.3])
        self.assertEqual(step["action_executed"]["gripper"], -1.0)
        report = doctor.check_episodes(iter([episode]), input_path="x", input_checksum="x")
        self.assertEqual(report["summary"]["counts"]["error"], 0)

    def test_the_source_file_is_not_modified(self) -> None:
        write_dataset(self.path, masks={"train": ["demo_0"], "valid": ["demo_1", "demo_10"]})
        before = (schema.sha256_file(self.path), self.path.stat().st_mtime_ns)
        self.read()
        self.assertEqual((schema.sha256_file(self.path), self.path.stat().st_mtime_ns), before)

    def test_reading_is_lazy_and_closes_the_file_when_the_iterator_is_closed(self) -> None:
        iterator = read_demonstrations(self.path)  # the file does not exist yet
        write_dataset(self.path, masks={"train": ["demo_0"], "valid": ["demo_1", "demo_10"]})
        first = next(iterator)
        self.assertEqual(first.manifest["episode_id"], "demo_0")
        iterator.close()
        import h5py
        with h5py.File(self.path, "r+"):
            pass

    def test_a_file_without_masks_has_no_split_and_doctor_says_so(self) -> None:
        write_dataset(self.path)
        episodes = self.read()
        self.assertEqual({e.manifest["split"] for e in episodes}, {None})
        self.assertEqual({e.manifest["split_source"] for e in episodes}, {"none"})
        report = doctor.check_episodes(iter(episodes), input_path="x", input_checksum="x")
        self.assertEqual([f["check"] for f in report["findings"]], ["split.not_checked"])

    def test_overlapping_masks_are_refused(self) -> None:
        write_dataset(self.path, masks={"train": ["demo_0", "demo_1"], "valid": ["demo_1"]})
        with self.assertRaisesRegex(schema.TraceReadError, "both contain"):
            self.read()

    def test_a_mask_that_names_a_missing_demonstration_is_refused(self) -> None:
        write_dataset(self.path, masks={"train": ["demo_0", "demo_99"], "valid": ["demo_1"]})
        with self.assertRaisesRegex(schema.TraceReadError, "do not exist"):
            self.read()

    def test_delta_action_data_is_refused_with_the_reason(self) -> None:
        write_dataset(self.path, scale=0.01)
        with self.assertRaisesRegex(schema.TraceReadError, "delta"):
            self.read()

    def test_an_object_vector_of_the_wrong_width_is_refused(self) -> None:
        write_dataset(self.path, object_width=10)
        with self.assertRaisesRegex(schema.TraceReadError, "has 10 values; can has 14"):
            self.read()

    def test_lift_has_ten_object_values(self) -> None:
        write_dataset(self.path, env_name="Lift", object_width=10)
        episode = self.read()[0]
        self.assertEqual(episode.manifest["condition"], "lift")
        self.assertEqual(len(episode.steps[0]["obs"]["object_to_eef_pos"]), 3)

    def test_an_unknown_environment_and_a_non_hdf5_file_raise_trace_read_error(self) -> None:
        write_dataset(self.path, env_name="Door")
        with self.assertRaisesRegex(schema.TraceReadError, "unsupported environment"):
            self.read()
        self.path.write_text("not hdf5", encoding="utf-8")
        with self.assertRaises(schema.TraceReadError):
            self.read()


@unittest.skipUnless(HAS_H5PY, "h5py is not installed")
class AdapterAndRealDataTests(unittest.TestCase):
    def test_the_adapter_reader_is_the_same_reader(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "low_dim_abs.hdf5"
            write_dataset(path, masks={"train": ["demo_0"], "valid": ["demo_1", "demo_10"]})
            episodes = list(RobomimicTask(Path(temporary)).read_demonstrations(path))
        self.assertEqual(len(episodes), 3)

    def test_the_real_datasets_split_into_180_and_20_disjoint_demonstrations(self) -> None:
        for condition in ("can", "square", "lift"):
            path = REPO_ROOT / f"Robomimic/datasets/{condition}/ph/low_dim_abs.hdf5"
            if not path.is_file():
                self.skipTest(f"{path} is not present")
            with self.subTest(condition=condition):
                episodes = list(read_demonstrations(path))
                by_split: dict[Any, set[str]] = {}
                for episode in episodes:
                    by_split.setdefault(episode.manifest["split"], set()).add(
                        episode.manifest["episode_id"])
                self.assertEqual({k: len(v) for k, v in by_split.items()},
                                 {"train": 180, "valid": 20})
                self.assertFalse(by_split["train"] & by_split["valid"])
                self.assertEqual(len(episodes), 200)


if __name__ == "__main__":
    unittest.main()
