"""
Train a diffusion model on images.
"""

import argparse
import os

from improved_diffusion import dist_util, logger
from improved_diffusion.image_datasets import load_data
from improved_diffusion.resample import create_named_schedule_sampler
from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
from improved_diffusion.train_util import TrainLoop


def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist()

    # Initialize wandb if enabled
    if args.use_wandb and dist_util.get_rank() == 0:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"ddpm_{args.data_name}_{args.image_size}",
            config={
                "data_name": args.data_name,
                "image_size": args.image_size,
                "num_channels": args.num_channels,
                "num_res_blocks": args.num_res_blocks,
                "attention_resolutions": args.attention_resolutions,
                "dropout": args.dropout,
                "learn_sigma": args.learn_sigma,
                "diffusion_steps": args.diffusion_steps,
                "noise_schedule": args.noise_schedule,
                "use_kl": args.use_kl,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "schedule_sampler": args.schedule_sampler,
            }
        )
        # Configure logger with wandb
        log_format = "stdout,log,csv,wandb"
    else:
        log_format = "stdout,log,csv"

    os.environ["OPENAI_LOG_FORMAT"] = log_format
    logger.configure()

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    # 디버깅 출력
    print("=" * 50)
    print(f"Model in_channels: {model.in_channels}")
    print(f"Model out_channels: {model.out_channels}")
    print(f"Model channel_mult: {model.channel_mult}")
    print(f"Model attention_resolutions: {model.attention_resolutions}")
    print(f"Image size: {args.image_size}")
    print("=" * 50)

    model.to(dist_util.dev())
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log("creating data loader...")
    data = load_data(
        data_name=args.data_name,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        class_cond=args.class_cond,
    )
    batch, cond = next(data)
    print(f"Batch shape: {batch.shape}")  # 기대: [128, 1, 28, 28]
    print(f"Batch range: [{batch.min()}, {batch.max()}]")  # 기대: [-1, 1]

    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=data,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
    ).run_loop()

    # Finish wandb run
    if args.use_wandb and dist_util.get_rank() == 0:
        import wandb
        wandb.finish()


def create_argparser():
    defaults = dict(
        data_name="",
        data_dir="",
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.0,
        lr_anneal_steps=0,
        batch_size=1,
        microbatch=-1,  # -1 disables microbatches
        ema_rate="0.9999",  # comma-separated list of EMA values
        log_interval=10,
        save_interval=10000,
        resume_checkpoint="",
        use_fp16=False,
        fp16_scale_growth=1e-3,
        # WandB settings
        use_wandb=False,
        wandb_project="improved-diffusion",
        wandb_run_name="",
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
