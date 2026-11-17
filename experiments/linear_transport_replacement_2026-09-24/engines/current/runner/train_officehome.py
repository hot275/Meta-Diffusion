"""Locked Office-Home Product-to-Clipart FiLM plus linear-transport training."""
from __future__ import annotations

import argparse
from pathlib import Path

from baselines.film_conditioning import FiLMScoreModel
from config.base_config import BaseConfig
from training.loop import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--checkpoint-dir")
    args = parser.parse_args()
    cfg = BaseConfig()
    repo = Path(__file__).resolve().parents[1]
    cfg.episodes.scheme = "officehome"
    cfg.episodes.officehome_path = str(repo / "experiments/meta_diffusion_officehome_crc/officehome/manifests/officehome_manifest.json")
    cfg.episodes.enc_source_images = 16
    cfg.episodes.query_batch = 20
    cfg.episodes.k_shots = (10,)
    cfg.model.k = 16
    cfg.model.backbone = "film_unet"
    cfg.model.score_model = "film"
    image_size = 32 if args.smoke else 64
    cfg.model.backbone_kwargs = dict(base_channels=64, channel_mult=(1,2,2), num_res_blocks=2,
                                     attn_resolutions=(16,), image_size=image_size, image_channels=3,
                                     k=16, film_mode="per_block")
    cfg.model.transport_kind = "linear"
    cfg.train.steps = args.steps or (2000 if args.smoke else 50000)
    cfg.train.ckpt_every = 10**9 if args.smoke else 5000
    cfg.train.diagnose_every = 500 if args.smoke else 5000
    cfg.train.log_every = 50
    cfg.train.lr = 2e-4; cfg.train.ema_decay = .999
    cfg.train.grad_accum_steps = 2
    cfg.global_seed = 12345
    cfg.run_name = args.run_name or ("officehome_smoke32_debug" if args.smoke else "officehome_film_linear_seed12345")
    cfg.train.ckpt_dir = str(Path(args.checkpoint_dir).resolve()) if args.checkpoint_dir else str(
        repo / "experiments/meta_diffusion_officehome_crc/officehome/checkpoints")
    checkpoint_dir = Path(cfg.train.ckpt_dir)
    if (checkpoint_dir / f"{cfg.run_name}_log.jsonl").exists() or any(
        checkpoint_dir.glob(f"{cfg.run_name}_step*.pt")
    ):
        raise FileExistsError(f"Refusing to overwrite an existing Office run: {cfg.run_name}")
    train(cfg, model_cls=FiLMScoreModel)


if __name__ == "__main__":
    main()
