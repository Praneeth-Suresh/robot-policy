"""Guidance must change action likelihood in the requested direction."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is not None:
    import torch

    from guided_streaming_policy.core.steering import dynaguide_gradient, rank_by_sketch


@unittest.skipUnless(find_spec("torch") is not None, "steering tests require optional torch")
class SteeringTests(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("diffusers") is not None, "sampler test requires optional diffusers"
    )
    def test_noise_guidance_changes_denoising_and_zero_preserves_default(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "Push-T/core/policy_api.py"
        spec = importlib.util.spec_from_file_location("steering_policy_api", path)
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)

        def sample(guide):
            return api.sample_actions(
                lambda **kw: torch.zeros_like(kw["sample"]),
                api.make_scheduler("ddim"),
                torch.zeros(1, 10),
                steps=3,
                generator=torch.Generator().manual_seed(1),
                noise_guide=guide,
            )

        baseline = sample(None)
        self.assertTrue(torch.equal(baseline, sample(lambda a, _t: torch.zeros_like(a))))
        self.assertFalse(torch.equal(baseline, sample(lambda a, _t: torch.ones_like(a))))

    def test_posthoc_ranking_keeps_a_base_policy_sample(self):
        samples = torch.tensor([[[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]]])
        selected, costs = rank_by_sketch(samples, torch.ones(2, 2))
        self.assertEqual(selected, 1)
        self.assertGreater(costs[0], costs[1])

    def test_dynaguide_attracts_positive_and_repels_negative(self):
        actions = torch.tensor([[[0.2, 0.0]]])

        def predictor(_obs, a):
            return a.mean(dim=1)

        positive = torch.tensor([[1.0, 0.0]])
        gradient = dynaguide_gradient(predictor, None, actions, positive, None, temperature=1.0)
        self.assertGreater(float(gradient[0, 0, 0]), 0.0)
        repulsion = dynaguide_gradient(predictor, None, actions, None, positive, temperature=1.0)
        self.assertLess(float(repulsion[0, 0, 0]), 0.0)
        self.assertFalse(gradient.requires_grad)

    def test_guidance_requires_examples_and_finite_temperature(self):
        for temperature in (0.0, float("nan")):
            with self.assertRaises(ValueError):
                dynaguide_gradient(
                    lambda _o, a: a, None, torch.zeros(1, 2), None, None, temperature=temperature
                )
