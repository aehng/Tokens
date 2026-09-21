"""Write output_encoder-only checkpoints so validation does not load Adam state."""
import gc
import os

import torch

PAIRS = [
    (
        "experiments/checkpoints/pure_pred_k32_step50.pt",
        "experiments/checkpoints/pure_pred_k32_step50_encoder.pt",
    ),
    (
        "experiments/checkpoints/pure_pred_k32_step100.pt",
        "experiments/checkpoints/pure_pred_k32_step100_encoder.pt",
    ),
]


def main() -> None:
    for src, dst in PAIRS:
        print(f"src {src} bytes={os.path.getsize(src)}", flush=True)
        if os.path.exists(dst) and os.path.getsize(dst) > 100_000_000:
            print(f"exists {dst} bytes={os.path.getsize(dst)}", flush=True)
            continue
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        sd = ckpt["output_encoder_state_dict"]
        n = sum(v.numel() for v in sd.values())
        step = int(ckpt.get("step"))
        loss = float(ckpt.get("loss"))
        torch.save(
            {
                "step": step,
                "loss": loss,
                "n_params": n,
                "output_encoder_state_dict": sd,
            },
            dst,
        )
        print(
            f"saved {dst} step={step} loss={loss:.4f} params={n:,} bytes={os.path.getsize(dst)}",
            flush=True,
        )
        del ckpt, sd
        gc.collect()


if __name__ == "__main__":
    main()
