import os
from pathlib import Path
import re
import torch
import hydra
import torch
import wandb
import signal
from colorama import Fore
import warnings
from jaxtyping import install_import_hook
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.plugins.environments import SLURMEnvironment
from omegaconf import DictConfig, OmegaConf

from src.misc.weight_modify import checkpoint_filter_fn
from src.model.distiller import get_distiller

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.LocalLogger import LocalLogger
    from src.misc.step_tracker import StepTracker
    from src.misc.wandb_tools import update_checkpoint_path
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper


warnings.filterwarnings("ignore")
torch.set_num_threads(1)

def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def train(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # Set up the output directory.
    output_dir = Path(
        hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
    )
    print(cyan(f"Saving outputs to {output_dir}."))

    # Set up logging with wandb.
    callbacks = []

    # Get the Slurm job ID from enviroment variable
    slurm_job_id = os.environ.get('SLURM_JOB_ID', 'unknown')
    tags = cfg_dict.wandb.get("tags", [])
    tags += [f"job_id={slurm_job_id}"] if slurm_job_id != "unknown" else []
    if cfg_dict.wandb.mode != "disabled":
        logger = WandbLogger(
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=f"{cfg_dict.wandb.name} ({output_dir.name})",
            tags=tags,
            log_model=False,
            save_dir=output_dir,
            notes=f"outputs/{output_dir.parent.name}/{output_dir.name}",
            config=OmegaConf.to_container(cfg_dict),
        )
        callbacks.append(LearningRateMonitor("step", True))

        # On rank != 0, wandb.run is None.
        if wandb.run is not None:
            wandb.run.log_code("src")
    else:
        logger = LocalLogger()

    # Set up checkpointing.
    callbacks.append(
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            save_weights_only=cfg.checkpointing.save_weights_only,
            monitor="info/global_step",
            mode="max",
        )
    )
    callbacks[-1].CHECKPOINT_EQUALS_CHAR = '_'

    # Prepare the checkpoint for loading.
    checkpoint_path = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)

    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()

    trainer = Trainer(
        max_epochs=-1,
        num_nodes=cfg.trainer.num_nodes,
        accelerator="gpu",
        logger=logger,
        devices="auto",
        strategy=(
            "ddp_find_unused_parameters_true"
            if torch.cuda.device_count() > 1
            else "auto"
        ),
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        enable_progress_bar=False,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        # Hard-cap the number of test batches (env LIMIT_TEST_BATCHES). Without this,
        # max_scenes only early-returns inside test_step while Lightning still feeds
        # every remaining batch and the workers load the entire test split.
        limit_test_batches=int(os.environ.get("LIMIT_TEST_BATCHES", "0")) or None,
        # plugins=[SLURMEnvironment(requeue_signal=signal.SIGUSR1)],  # Uncomment for SLURM auto resubmission.
        inference_mode=False,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)

    distiller = None
    if cfg.train.distiller:
        distiller = get_distiller(cfg.train.distiller)
        distiller = distiller.eval()

    # Load the encoder weights
    if cfg.model.encoder.pretrained_weights and cfg.mode == "train":
        weight_path = cfg.model.encoder.pretrained_weights
        ckpt_weights = torch.load(weight_path, map_location='cpu')

        # Get base state dict
        if 'model' in ckpt_weights:
            ckpt_weights = ckpt_weights['model']
            ckpt_weights = checkpoint_filter_fn(ckpt_weights, encoder)
        elif 'state_dict' in ckpt_weights:
            ckpt_weights = ckpt_weights['state_dict']
            ckpt_weights = {k[8:]: v for k, v in ckpt_weights.items() if k.startswith('encoder.')}
        else:
            raise ValueError(f"Invalid checkpoint format: {weight_path}")

        # --- Copy weights to delta heads ---
        encoder_state = encoder.state_dict()
        delta_heads = sorted(set(
            m.group(0).split('.')[0]
            for name in encoder_state.keys()
            if (m := re.match(r'delta_gaussian_param_head\d*', name))
        ))



        copy_count, skipped_count = 0, 0

        for k, v in list(ckpt_weights.items()):
            if not k.startswith("gaussian_param_head."):
                continue

            for delta_head in delta_heads:
                new_k = k.replace("gaussian_param_head.", f"{delta_head}.")
                if new_k in encoder_state:
                    model_tensor = encoder_state[new_k]
                    if v.shape == model_tensor.shape:
                        ckpt_weights[new_k] = v.clone()
                        copy_count += 1
                    else:
                        skipped_count += 1  # shape mismatch → ignore
                else:
                    skipped_count += 1  # nonexistent key

        print(f"Copied {copy_count} weights into delta heads, skipped {skipped_count} mismatched or missing.")

        # --- Load into encoder ---
        missing_keys, unexpected_keys = encoder.load_state_dict(ckpt_weights, strict=False)

        if missing_keys:
            print(f" Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f" Unexpected keys: {unexpected_keys}")


    if cfg.model.encoder.pretrained_weights and cfg.mode == "train":

        print(cyan("Freezing all encoder parameters except 'delta_gaussian_param_head'."))
        # Iterate over all named parameters of the encoder
        for name, param in encoder.named_parameters():
            # Check if the parameter name belongs to the delta gs head
            if 'delta_gaussian_param_head' in name:
                param.requires_grad = True  # Ensure it's trainable
                # print(cyan(f"  -> Keeping trainable: {name}"))
            else:
                param.requires_grad = False  # Freeze all other parameters
                # print(f"  -> Freezing: {name}") # Uncomment to see all frozen layers
    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        get_decoder(cfg.model.decoder),
        get_losses(cfg.loss),
        step_tracker,
        distiller=distiller,
    )
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
    )

    if cfg.mode == "train":
        trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)
    else:
        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )


if __name__ == "__main__":
    train()
