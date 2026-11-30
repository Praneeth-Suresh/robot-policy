"""Fine-tune the pinned pusht/dp weights from demos or logged rollouts.

    python -m train.finetune_from_rollouts demos --episodes 0-19 --quarter-turns 1 \
        --steps 1400 --out outputs/dp_rot90.ckpt
    python -m train.finetune_from_rollouts buffer --buffer outputs/rollouts.npz \
        --steps 200 --lora-rank 4 --out outputs/dp_adapted.ckpt

Run from ``Push-T/``. ``demos`` fine-tunes on a subset of the recorded demonstrations,
optionally rotated for a rotated goal (``core/symmetry.py``). ``buffer`` fine-tunes on a
``core.replay.RolloutBuffer`` saved with ``save``. Output goes to ``--out``; the pinned
checkpoint is never overwritten. Pass ``--lora-rank`` to train adapters only.
"""

import argparse
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT.parent))

from core import adapters  # noqa: E402
from core.finetune import finetune_from_checkpoint, train_steps  # noqa: E402
from core.replay import RolloutBuffer  # noqa: E402

CHECKPOINT = _ROOT / "checkpoints" / "pusht_state_100ep_dp.ckpt"
DATASET = _ROOT / "data" / "pusht_cchi_v7_replay.zarr.zip"


def parse_episodes(text):
    """'0-19', '3,7,9' or '0-4,10' to a sorted list of indices."""
    result = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        result.update(range(int(low), int(high or low) + 1))
    return sorted(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", choices=("demos", "buffer"))
    parser.add_argument("--episodes", default="0-19")
    parser.add_argument("--quarter-turns", type=int, default=0)
    parser.add_argument("--buffer", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.source == "demos":
        losses = finetune_from_checkpoint(
            CHECKPOINT, DATASET, parse_episodes(args.episodes), args.steps, args.out,
            quarter_turns=args.quarter_turns, lr=args.lr, lora_rank=args.lora_rank,
            seed=args.seed)
    else:
        from core.dataset import PushTDataset
        from core.models import ConditionalUnet1D
        if args.buffer is None:
            parser.error("buffer needs --buffer")
        stats = PushTDataset(dataset_path=str(DATASET), pred_horizon=16, obs_horizon=2,
                             action_horizon=8).stats
        net = ConditionalUnet1D(input_dim=2, global_cond_dim=10, updownsample_type="Conv",
                                sin_embedding_scale=1)
        net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
        windows = RolloutBuffer.load(args.buffer).windows()
        losses, ema = train_steps(net, windows, stats, args.steps, lr=args.lr, seed=args.seed,
                                  lora_rank=args.lora_rank, device="cpu")
        if args.lora_rank:
            adapters.merge_lora(ema)
        torch.save(ema.state_dict(), args.out)
    print(f"{len(losses)} steps, loss {losses[0]:.4f} -> {losses[-1]:.4f}, wrote {args.out}")


if __name__ == "__main__":
    main()
