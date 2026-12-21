"""Train two-lane ASR with turn, boundary, VAD and VAP heads from paired SmoothConv inputs.

Run scripts/dual_channel_asr_train.sh or pass --smoothconv-fbank-dir and --lang
directly. Each physical channel is decoded as its own lane after a causal
cross-channel interaction. With utterance cuts only the target lane has a
transcript, and its segment end (last frame) carries the boundary and turn
labels. VAD/VAP losses are used when the batch provides frame labels.
ASR uses RNN-T by default; --use-ctc true enables CTC, and --use-transducer
false selects CTC alone.
"""


from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
from shutil import copyfile
from typing import Any, Dict, Optional, Tuple, Union

import k2
import model.optim
import torch
import torch.multiprocessing as mp
import torch.nn as nn


from data.dual_channel_datamodule import DualAsrFbankDataModule
from model.decoder import Decoder
from model.joiner import Joiner
from model.encoders import add_encoder_arguments, build_encoder, resolve_encoder_defaults
from lhotse.dataset.sampling.base import CutSampler
from lhotse.utils import fix_random_seed
from model.dual_model import DualAsrModelFbank
from model.dual_model_wav import DualAsrModelWav
from model.optim import Eden, ScaledAdam
from data.tokenizer import Tokenizer
from torch import Tensor
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

from utils import diagnostics
from utils.checkpoint import load_checkpoint, remove_checkpoints
from utils.checkpoint import save_checkpoint as save_checkpoint_impl
from utils.checkpoint import (
    save_checkpoint_with_global_batch_idx,
    update_averaged_model,
)
from utils.dist import cleanup_dist, setup_dist
from utils.env import get_env_info
from utils.hooks import register_inf_check_hooks
from utils.utils import (
    AttributeDict,
    MetricsTracker,
    get_parameter_groups_with_lrs,
    setup_logger,
    str2bool,
)

LRSchedulerType = Union[torch.optim.lr_scheduler._LRScheduler, model.optim.LRScheduler]


def get_adjusted_batch_count(params: AttributeDict) -> float:
    # returns the number of batches we would have used so far if we had used the reference
    # duration.  This is for purposes of set_batch_count().
    return (
        params.batch_idx_train
        * (params.max_duration * params.world_size)
        / params.ref_duration
    )


def set_batch_count(model: Union[nn.Module, DDP], batch_count: float) -> None:
    if isinstance(model, DDP):
        # get underlying nn.Module
        model = model.module
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = batch_count
        if hasattr(module, "name"):
            module.name = name


def add_model_arguments(parser: argparse.ArgumentParser):
    add_encoder_arguments(parser)
    parser.add_argument(
        "--decoder-dim",
        type=int,
        default=512,
        help="Embedding dimension in the decoder model.",
    )

    parser.add_argument(
        "--joiner-dim",
        type=int,
        default=512,
        help="""Dimension used in the joiner model.
        Outputs from the encoder and decoder model are projected
        to this dimension before adding.
        """,
    )

    parser.add_argument(
        "--causal",
        type=str2bool,
        default=False,
        help="If True, use causal version of model.",
    )

    parser.add_argument(
        "--chunk-size",
        type=str,
        default="16,32,64,-1",
        help="Chunk sizes (at 50Hz frame rate) will be chosen randomly from this list during training. "
        " Must be just -1 if --causal=False",
    )

    parser.add_argument(
        "--chunk-sec",
        type=float,
        default="0.08",
        help=""
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help=""
    )

    parser.add_argument(
        "--left-context-frames",
        type=str,
        default="64,128,256,-1",
        help="Maximum left-contexts for causal training, measured in frames which will "
        "be converted to a number of chunks.  If splitting into chunks, "
        "chunk left-context frames will be chosen randomly from this list; else not relevant.",
    )

    parser.add_argument(
        "--use-transducer",
        type=str2bool,
        default=True,
        help="If True, use Transducer head.",
    )

    parser.add_argument(
        "--use-ctc",
        type=str2bool,
        default=False,
        help="If True, use CTC head.",
    )

    parser.add_argument(
        "--use-pretrained",
        type=str2bool,
        default=False,
        help="Use a pretrained encoder.",
    )

    parser.add_argument(
        "--encoder-embed-type",
        type=str,
        choices=["conv", "linear"],
        default=None,
        help="Automatically use conv for Fbanks and linear for waveforms.",
    )

    parser.add_argument(
        "--use-raw-wav",
        type=str2bool,
        default=False,
        help="Load target and partner waveforms from the paired SmoothConv manifests.",
    )

    parser.add_argument("--use-local-context", type=str2bool, default=True,
                        help="25 Hz short-term cross-channel interaction (ablation switch).")
    parser.add_argument("--use-long-context", type=str2bool, default=True,
                        help="5 Hz long-term block memory (ablation switch).")
    parser.add_argument("--interaction-layers", type=int, default=4,
                        help="Layers of the causal cross-channel interaction.")
    parser.add_argument("--interaction-heads", type=int, default=4)
    parser.add_argument("--interaction-left-context", type=int, default=200,
                        help="25 Hz interaction history in encoder frames (200 = 8 s).")
    parser.add_argument("--long-context-pool", type=int, default=5,
                        help="Encoder frames per long-context block (5 -> 5 Hz); 0 disables it.")
    parser.add_argument("--long-context-blocks", type=int, default=150,
                        help="Long-context history in blocks (150 = 30 s at 5 Hz).")
    parser.add_argument("--boundary-loss-scale", type=float, default=0.2)
    parser.add_argument("--vad-loss-scale", type=float, default=0.2)
    parser.add_argument("--vap-loss-scale", type=float, default=0.3)

    parser.add_argument("--turn-labels", type=Path,
                        help="Turn mapping JSON, defaults to the parent of the Fbank directory")
    parser.add_argument("--turn-loss-scale", type=float, default=1.0)
    parser.add_argument("--max-cut-duration", type=float, default=30.0)


def get_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--world-size",
        type=int,
        default=1,
        help="Number of GPUs for DDP training.",
    )

    parser.add_argument(
        "--master-port",
        type=int,
        default=12354,
        help="Master port to use for DDP training.",
    )

    parser.add_argument(
        "--tensorboard",
        type=str2bool,
        default=False,
        help="Log training information to TensorBoard.",
    )

    parser.add_argument(
        "--num-epochs",
        type=int,
        default=30,
        help="Number of epochs to train.",
    )

    parser.add_argument(
        "--start-epoch",
        type=int,
        default=1,
        help="""Resume training from this epoch. It should be positive.
        If larger than 1, it will load checkpoint from
        exp-dir/epoch-{start_epoch-1}.pt
        """,
    )

    parser.add_argument(
        "--start-batch",
        type=int,
        default=0,
        help="""If positive, --start-epoch is ignored and
        it loads the checkpoint from exp-dir/checkpoint-{start_batch}.pt
        """,
    )

    parser.add_argument(
        "--exp-dir",
        type=str,
        default=None,
        help="""The experiment dir.
        It specifies the directory where all training related
        files, e.g., checkpoints, log, etc, are saved
        """,
    )

    parser.add_argument(
        "--bpe-model",
        type=str,
        default="data/lang_bpe_500/bpe.model",
        help="Path to the BPE model",
    )

    parser.add_argument(
        "--base-lr", type=float, default=0.015, help="The base learning rate."
    )

    parser.add_argument(
        "--lr-batches",
        type=float,
        default=7500,
        help="""Number of steps that affects how rapidly the learning rate
        decreases. We suggest not to change this.""",
    )

    parser.add_argument(
        "--lr-epochs",
        type=float,
        default=3.5,
        help="""Number of epochs that affects how rapidly the learning rate decreases.
        """,
    )

    parser.add_argument(
        "--ref-duration",
        type=float,
        default=600,
        help="Reference batch duration for purposes of adjusting batch counts for setting various "
        "schedules inside the model",
    )

    parser.add_argument(
        "--context-size",
        type=int,
        default=2,
        help="The context size in the decoder. 1 means bigram; " "2 means tri-gram",
    )

    parser.add_argument(
        "--prune-range",
        type=int,
        default=5,
        help="The prune range for rnnt loss, it means how many symbols(context)"
        "we are using to compute the loss",
    )

    parser.add_argument(
        "--lm-scale",
        type=float,
        default=0.25,
        help="The scale to smooth the loss with lm "
        "(output of prediction network) part.",
    )

    parser.add_argument(
        "--am-scale",
        type=float,
        default=0.0,
        help="The scale to smooth the loss with am (output of encoder network)" "part.",
    )

    parser.add_argument(
        "--simple-loss-scale",
        type=float,
        default=0.5,
        help="To get pruning ranges, we will calculate a simple version"
        "loss(joiner is just addition), this simple loss also uses for"
        "training (as a regularization item). We will scale the simple loss"
        "with this parameter before adding to the final loss.",
    )

    parser.add_argument(
        "--ctc-loss-scale",
        type=float,
        default=0.2,
        help="Scale for CTC loss.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="The seed for random generators intended for reproducibility",
    )

    parser.add_argument(
        "--print-diagnostics",
        type=str2bool,
        default=False,
        help="Accumulate stats on activations, print them and exit.",
    )

    parser.add_argument(
        "--inf-check",
        type=str2bool,
        default=False,
        help="Add hooks to check for infinite module outputs and gradients.",
    )

    parser.add_argument(
        "--save-every-n",
        type=int,
        default=4000,
        help="""Save checkpoint after processing this number of batches"
        periodically. We save checkpoint to exp-dir/ whenever
        params.batch_idx_train % save_every_n == 0. The checkpoint filename
        has the form: f'exp-dir/checkpoint-{params.batch_idx_train}.pt'
        Note: It also saves checkpoint to `exp-dir/epoch-xxx.pt` at the
        end of each epoch where `xxx` is the epoch number counting from 1.
        """,
    )

    parser.add_argument(
        "--keep-last-k",
        type=int,
        default=30,
        help="""Only keep this number of checkpoints on disk.
        For instance, if it is 3, there are only 3 checkpoints
        in the exp-dir with filenames `checkpoint-xxx.pt`.
        It does not affect checkpoints with name `epoch-xxx.pt`.
        """,
    )

    parser.add_argument(
        "--average-period",
        type=int,
        default=200,
        help="""Update the averaged model, namely `model_avg`, after processing
        this number of batches. `model_avg` is a separate version of model,
        in which each floating-point parameter is the average of all the
        parameters from the start of training. Each time we take the average,
        we do: `model_avg = model * (average_period / batch_idx_train) +
            model_avg * ((batch_idx_train - average_period) / batch_idx_train)`.
        """,
    )

    parser.add_argument(
        "--use-fp16",
        type=str2bool,
        default=False,
        help="Whether to use half precision training.",
    )

    add_model_arguments(parser)

    return parser


def get_params() -> AttributeDict:
    """Return a dict containing training parameters.

    All training related parameters that are not passed from the commandline
    are saved in the variable `params`.

    Commandline options are merged into `params` after they are parsed, so
    you can also access them via `params`.

    Explanation of options saved in `params`:

        - best_train_loss: Best training loss so far. It is used to select
                           the model that has the lowest training loss. It is
                           updated during the training.

        - best_valid_loss: Best validation loss so far. It is used to select
                           the model that has the lowest validation loss. It is
                           updated during the training.

        - best_train_epoch: It is the epoch that has the best training loss.

        - best_valid_epoch: It is the epoch that has the best validation loss.

        - batch_idx_train: Used to writing statistics to tensorboard. It
                           contains number of batches trained so far across
                           epochs.

        - log_interval:  Print training loss if batch_idx % log_interval` is 0

        - reset_interval: Reset statistics if batch_idx % reset_interval is 0

        - valid_interval:  Run validation if batch_idx % valid_interval is 0

        - feature_dim: The model input dim. It has to match the one used
                       in computing features.

        - subsampling_factor:  The subsampling factor for the model.

        - encoder_dim: Hidden dim for multi-head attention model.

        - num_decoder_layers: Number of decoder layer of transformer decoder.

        - warm_step: The warmup period that dictates the decay of the
              scale on "simple" (un-pruned) loss.
    """
    params = AttributeDict(
        {
            "best_train_loss": float("inf"),
            "best_valid_loss": float("inf"),
            "best_train_epoch": -1,
            "best_valid_epoch": -1,
            "batch_idx_train": 0,
            "log_interval": 50,
            "reset_interval": 200,
            "valid_interval": 3000,  # For the 100h subset, use 800
            # parameters for one Fbank lane; both channels share the encoder
            "feature_dim": 80,
            "subsampling_factor": 4,  # not passed in, this is fixed.
            "warm_step": 2000,
            "env_info": get_env_info(),
            "feature_grad_mult": 0.1,
            "feature_enc_layers": [(512,10,5),(512,3,2),(512,3,2),(512,3,2),(512,3,2),(512,2,2),(512,2,2)]
        }
    )

    return params


def get_decoder_model(params: AttributeDict) -> nn.Module:
    decoder = Decoder(
        vocab_size=params.vocab_size,
        decoder_dim=params.decoder_dim,
        blank_id=params.blank_id,
        context_size=params.context_size,
    )
    return decoder


def get_joiner_model(params: AttributeDict, encoder_dim: int) -> nn.Module:
    joiner = Joiner(
        encoder_dim=encoder_dim,
        decoder_dim=params.decoder_dim,
        joiner_dim=params.joiner_dim,
        vocab_size=params.vocab_size,
    )
    return joiner


def get_model(params: AttributeDict) -> nn.Module:
    assert params.use_transducer or params.use_ctc, (
        f"At least one of them should be True, "
        f"but got params.use_transducer={params.use_transducer}, "
        f"params.use_ctc={params.use_ctc}"
    )

    encoder_embed, encoder, encoder_dim = build_encoder(params)

    if params.use_transducer:
        decoder = get_decoder_model(params)
        joiner = get_joiner_model(params, encoder_dim)
    else:
        decoder = None
        joiner = None
    model_type = DualAsrModelFbank
    waveform_args = {}
    if params.get("use_raw_wav"):
        model_type = DualAsrModelWav
        waveform_args = dict(
            feature_dim=params.feature_enc_layers[-1][0],
            feature_enc_layers=params.feature_enc_layers,
            feature_grad_mult=params.feature_grad_mult,
        )
    return model_type(
        **waveform_args,
        encoder_embed=encoder_embed,
        encoder=encoder,
        decoder=decoder,
        joiner=joiner,
        encoder_dim=encoder_dim,
        decoder_dim=params.decoder_dim,
        vocab_size=params.vocab_size,
        use_transducer=params.use_transducer,
        use_ctc=params.use_ctc,
        num_turn_states=len(params.turn_label_names),
        interaction_layers=params.interaction_layers,
        interaction_heads=params.interaction_heads,
        interaction_left_context=params.interaction_left_context,
        long_context_pool=params.long_context_pool,
        long_context_blocks=params.long_context_blocks,
        use_local_context=params.use_local_context,
        use_long_context=params.use_long_context,
    )


def load_checkpoint_if_available(
    params: AttributeDict,
    model: nn.Module,
    model_avg: nn.Module = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LRSchedulerType] = None,
) -> Optional[Dict[str, Any]]:
    """Load checkpoint from file.

    If params.start_batch is positive, it will load the checkpoint from
    `params.exp_dir/checkpoint-{params.start_batch}.pt`. Otherwise, if
    params.start_epoch is larger than 1, it will load the checkpoint from
    `params.start_epoch - 1`.

    Apart from loading state dict for `model` and `optimizer` it also updates
    `best_train_epoch`, `best_train_loss`, `best_valid_epoch`,
    and `best_valid_loss` in `params`.

    Args:
      params:
        The return value of :func:`get_params`.
      model:
        The training model.
      model_avg:
        The stored model averaged from the start of training.
      optimizer:
        The optimizer that we are using.
      scheduler:
        The scheduler that we are using.
    Returns:
      Return a dict containing previously saved training info.
    """
    if params.start_batch > 0:
        filename = params.exp_dir / f"checkpoint-{params.start_batch}.pt"
    elif params.start_epoch > 1:
        filename = params.exp_dir / f"epoch-{params.start_epoch-1}.pt"
    else:
        return None

    assert filename.is_file(), f"{filename} does not exist!"

    saved_params = load_checkpoint(
        filename,
        model=model,
        model_avg=model_avg,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    # Absolute and rotary encoders have identical parameter shapes. A strict
    # state dict load alone cannot detect a change in their position semantics.
    mode = params.get("positional_embedding", "relative")
    settings = {"positional_embedding": "relative"}
    if mode != "relative":
        settings["position_base"] = 10000.0
    if mode == "rope":
        settings["partial_rotary_factor"] = 1.0
    for key, default in settings.items():
        saved = saved_params.get(key, default)
        if saved != params.get(key, default):
            raise ValueError(f"Resume {filename} with --{key.replace('_', '-')} {saved}")

    keys = [
        "best_train_epoch",
        "best_valid_epoch",
        "batch_idx_train",
        "best_train_loss",
        "best_valid_loss",
    ]
    for k in keys:
        params[k] = saved_params[k]

    if params.start_batch > 0:
        if "cur_epoch" in saved_params:
            params["start_epoch"] = saved_params["cur_epoch"]

    return saved_params


def save_checkpoint(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    model_avg: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LRSchedulerType] = None,
    sampler: Optional[CutSampler] = None,
    scaler: Optional[GradScaler] = None,
    rank: int = 0,
) -> None:
    """Save model, optimizer, scheduler and training stats to file.

    Args:
      params:
        It is returned by :func:`get_params`.
      model:
        The training model.
      model_avg:
        The stored model averaged from the start of training.
      optimizer:
        The optimizer used in the training.
      sampler:
       The sampler for the training dataset.
      scaler:
        The scaler used for mix precision training.
    """
    if rank != 0:
        return
    filename = params.exp_dir / f"epoch-{params.cur_epoch}.pt"
    save_checkpoint_impl(
        filename=filename,
        model=model,
        model_avg=model_avg,
        params=params,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        scaler=scaler,
        rank=rank,
    )

    if params.best_train_epoch == params.cur_epoch:
        best_train_filename = params.exp_dir / "best-train-loss.pt"
        copyfile(src=filename, dst=best_train_filename)

    if params.best_valid_epoch == params.cur_epoch:
        best_valid_filename = params.exp_dir / "best-valid-loss.pt"
        copyfile(src=filename, dst=best_valid_filename)


def compute_loss(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    sp: Tokenizer,
    batch: dict,
    is_training: bool,
    grad_scale: float = 1.0,
) -> Tuple[Tensor, MetricsTracker]:
    """
    Compute loss given the model and its inputs.

    Args:
      params:
        Parameters for training. See :func:`get_params`.
      model:
        The dual-channel ASR and turn model.
      batch:
        A batch of data. See `lhotse.dataset.K2SpeechRecognitionDataset()`
        for the content in it.
      is_training:
        True for training. False for validation. When it is True, this
        function enables autograd during computation; when it is False, it
        disables autograd.
     warmup: a floating point value which increases throughout training;
        values >= 1.0 are fully warmed up and have all modules present.
    """
    device = next(model.parameters()).device
    features = batch["inputs"].to(device)
    expected_ndim = 3 if params.get("use_raw_wav") else 4
    if features.ndim != expected_ndim or features.size(1) != 2:
        raise ValueError(f"Expected paired {expected_ndim}D inputs, got {features.shape}")
    feature_lens = batch["input_lens"].to(device)
    turn_ids = batch["turn_label_id"].to(device)
    target_lane = torch.nn.functional.one_hot(
        batch["target_channel"].to(device, torch.long), 2).bool()  # (B, 2)
    asr_valid = target_lane & batch["asr_valid"].to(device).bool()[:, None]
    texts = batch["supervisions"]["text"]
    # One transcript per lane (b0c0, b0c1, ...); the partner lane is unknown.
    lane_texts = []
    for text, valid, channel in zip(texts, batch["asr_valid"].tolist(),
                                    batch["target_channel"].tolist()):
        pair = ["", ""]
        pair[channel] = text if valid else ""
        lane_texts += pair
    y = k2.RaggedTensor(sp.encode(lane_texts, out_type=int))
    batch_idx_train = params.batch_idx_train
    warm_step = params.warm_step

    # Zapformer injects auxiliary gradients during backward, outside the ASR loss.
    aux_scale = 0.0
    if is_training and params.get("encoder_type") == "zapformer":
        aux_scale = params.aux_loss_scale * grad_scale * (0.25 if batch_idx_train > 2000 else 1.0)

    with torch.set_grad_enabled(is_training):
        outputs = model(
            x=features,
            x_lens=feature_lens,
            y=y,
            prune_range=params.prune_range,
            am_scale=params.am_scale,
            lm_scale=params.lm_scale,
            asr_valid=asr_valid,
            encoder_aux_loss_scale=aux_scale,
            end_mask=target_lane,
            end_turn=torch.where(target_lane, turn_ids[:, None], -100),
            vad_labels=batch.get("vad_labels"),
            vap_labels=batch.get("vap_labels"),
        )
        simple_loss = outputs["simple_loss"]
        pruned_loss = outputs["pruned_loss"]
        ctc_loss = outputs["ctc_loss"]
        turn_loss = outputs["turn_loss"]

        # Frame losses are means over valid labels; scale them per pair to
        # match the summed sequence losses.
        loss = params.turn_loss_scale * turn_loss + features.size(0) * (
            params.boundary_loss_scale * outputs["boundary_loss"]
            + params.vad_loss_scale * outputs["vad_loss"]
            + params.vap_loss_scale * outputs["vap_loss"]
        )

        if params.use_transducer:
            s = params.simple_loss_scale
            # take down the scale on the simple loss from 1.0 at the start
            # to params.simple_loss scale by warm_step.
            simple_loss_scale = (
                s
                if batch_idx_train >= warm_step
                else 1.0 - (batch_idx_train / warm_step) * (1.0 - s)
            )
            pruned_loss_scale = (
                1.0
                if batch_idx_train >= warm_step
                else 0.1 + 0.9 * (batch_idx_train / warm_step)
            )
            loss += simple_loss_scale * simple_loss + pruned_loss_scale * pruned_loss

        if params.use_ctc:
            loss += params.ctc_loss_scale * ctc_loss

    assert loss.requires_grad == is_training

    info = MetricsTracker()
    if params.get("use_raw_wav"):
        info["frames"] = outputs["encoder_frames"].item()
    else:
        info["frames"] = (feature_lens.clamp_min(9) // params.subsampling_factor).sum().item()

    # Note: We use reduction=sum while computing the loss.
    info["loss"] = loss.detach().cpu().item()
    if params.use_transducer:
        info["simple_loss"] = simple_loss.detach().cpu().item()
        info["pruned_loss"] = pruned_loss.detach().cpu().item()
    if params.use_ctc:
        info["ctc_loss"] = ctc_loss.detach().cpu().item()

    info["turn_loss"] = turn_loss.detach().item()
    info["turn_count"] = outputs["turn_count"]
    info["turn_correct"] = outputs["turn_correct"]
    for name in ("boundary_loss", "vad_loss", "vap_loss"):
        info[name] = outputs[name].detach().item() * features.size(0)
    info["asr_count"] = outputs["asr_count"]
    return loss, info


def compute_validation_loss(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    sp: Tokenizer,
    valid_dl: torch.utils.data.DataLoader,
    world_size: int = 1,
) -> MetricsTracker:
    """Run the validation process."""
    model.eval()

    tot_loss = MetricsTracker()

    for batch_idx, batch in enumerate(valid_dl):
        loss, loss_info = compute_loss(
            params=params,
            model=model,
            sp=sp,
            batch=batch,
            is_training=False,
        )
        assert loss.requires_grad is False
        tot_loss = tot_loss + loss_info

    if world_size > 1:
        tot_loss.reduce(next(model.parameters()).device)

    if tot_loss["turn_count"]:
        logging.info("Validation turn accuracy %.2f%% (%d/%d), mean turn loss %.4f",
                     100 * tot_loss["turn_correct"] / tot_loss["turn_count"],
                     tot_loss["turn_correct"], tot_loss["turn_count"],
                     tot_loss["turn_loss"] / tot_loss["turn_count"])
    loss_value = tot_loss["loss"] / tot_loss["frames"]
    if loss_value < params.best_valid_loss:
        params.best_valid_epoch = params.cur_epoch
        params.best_valid_loss = loss_value

    return tot_loss


def train_one_epoch(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    optimizer: torch.optim.Optimizer,
    scheduler: LRSchedulerType,
    sp: Tokenizer,
    train_dl: torch.utils.data.DataLoader,
    valid_dl: torch.utils.data.DataLoader,
    scaler: GradScaler,
    model_avg: Optional[nn.Module] = None,
    tb_writer: Optional[SummaryWriter] = None,
    world_size: int = 1,
    rank: int = 0,
) -> None:
    """Train the model for one epoch.

    The training loss from the mean of all frames is saved in
    `params.train_loss`. It runs the validation process every
    `params.valid_interval` batches.

    Args:
      params:
        It is returned by :func:`get_params`.
      model:
        The model for training.
      optimizer:
        The optimizer we are using.
      scheduler:
        The learning rate scheduler, we call step() every step.
      train_dl:
        Dataloader for the training dataset.
      valid_dl:
        Dataloader for the validation dataset.
      scaler:
        The scaler used for mix precision training.
      model_avg:
        The stored model averaged from the start of training.
      tb_writer:
        Writer to write log messages to tensorboard.
      world_size:
        Number of nodes in DDP training. If it is 1, DDP is disabled.
      rank:
        The rank of the node in DDP training. If no DDP is used, it should
        be set to 0.
    """
    model.train()

    if params.use_pretrained:
        m = model.module if isinstance(model, DDP) else model
        m.encoder.eval()

    tot_loss = MetricsTracker()

    saved_bad_model = False

    def save_bad_model(suffix: str = ""):
        save_checkpoint_impl(
            filename=params.exp_dir / f"bad-model{suffix}-{rank}.pt",
            model=model,
            model_avg=model_avg,
            params=params,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=None,
            scaler=scaler,
            rank=0,
        )

    for batch_idx, batch in enumerate(train_dl):
        if batch_idx % 10 == 0:
            set_batch_count(model, get_adjusted_batch_count(params))

        params.batch_idx_train += 1
        batch_size = len(batch["supervisions"]["text"])

        try:
            with torch.amp.autocast(enabled=params.use_fp16, device_type='cuda'):
                loss, loss_info = compute_loss(
                    params=params,
                    model=model,
                    sp=sp,
                    batch=batch,
                    is_training=True,
                    grad_scale=scaler.get_scale() if params.encoder_type == "zapformer" else 1.0,
                )
            # summary stats
            tot_loss = (tot_loss * (1 - 1 / params.reset_interval)) + loss_info

            # NOTE: We use reduction==sum and loss is computed over utterances
            # in the batch and there is no normalization to it so far.
            scaler.scale(loss).backward()
            scheduler.step_batch(params.batch_idx_train)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        except:  # noqa
            save_bad_model()
            display_and_save_batch(batch, params=params, sp=sp)
            raise

        if params.print_diagnostics and batch_idx == 5:
            return

        if (
            rank == 0
            and params.batch_idx_train > 0
            and params.batch_idx_train % params.average_period == 0
        ):
            update_averaged_model(
                params=params,
                model_cur=model,
                model_avg=model_avg,
            )

        if (
            params.batch_idx_train > 0
            and params.batch_idx_train % params.save_every_n == 0
        ):
            save_checkpoint_with_global_batch_idx(
                out_dir=params.exp_dir,
                global_batch_idx=params.batch_idx_train,
                model=model,
                model_avg=model_avg,
                params=params,
                optimizer=optimizer,
                scheduler=scheduler,
                sampler=None,
                scaler=scaler,
                rank=rank,
            )
            remove_checkpoints(
                out_dir=params.exp_dir,
                topk=params.keep_last_k,
                rank=rank,
            )

        if batch_idx % 100 == 0 and params.use_fp16:
            # If the grad scale was less than 1, try increasing it.    The _growth_interval
            # of the grad scaler is configurable, but we can't configure it to have different
            # behavior depending on the current grad scale.
            cur_grad_scale = scaler._scale.item()

            if cur_grad_scale < 8.0 or (cur_grad_scale < 32.0 and batch_idx % 400 == 0):
                scaler.update(cur_grad_scale * 2.0)
            if cur_grad_scale < 0.01:
                if not saved_bad_model:
                    save_bad_model(suffix="-first-warning")
                    saved_bad_model = True
                logging.warning(f"Grad scale is small: {cur_grad_scale}")
            if cur_grad_scale < 1.0e-05:
                save_bad_model()
                raise RuntimeError(
                    f"grad_scale is too small, exiting: {cur_grad_scale}"
                )

        if batch_idx % params.log_interval == 0:
            cur_lr = max(scheduler.get_last_lr())
            cur_grad_scale = scaler._scale.item() if params.use_fp16 else 1.0

            logging.info(
                f"Epoch {params.cur_epoch}, "
                f"batch {batch_idx}, loss[{loss_info}], "
                f"tot_loss[{tot_loss}], batch size: {batch_size}, "
                f"lr: {cur_lr:.2e}, "
                + (f"grad_scale: {scaler._scale.item()}" if params.use_fp16 else "")
            )

            if tb_writer is not None:
                tb_writer.add_scalar(
                    "train/learning_rate", cur_lr, params.batch_idx_train
                )

                loss_info.write_summary(
                    tb_writer, "train/current_", params.batch_idx_train
                )
                tot_loss.write_summary(tb_writer, "train/tot_", params.batch_idx_train)
                if params.use_fp16:
                    tb_writer.add_scalar(
                        "train/grad_scale", cur_grad_scale, params.batch_idx_train
                    )

        if (batch_idx + 1) % params.valid_interval == 0 and not params.print_diagnostics:
            logging.info("Computing validation loss")
            valid_info = compute_validation_loss(
                params=params,
                model=model,
                sp=sp,
                valid_dl=valid_dl,
                world_size=world_size,
            )
            model.train()
            logging.info(f"Epoch {params.cur_epoch}, validation: {valid_info}")
            logging.info(
                f"Maximum memory allocated so far is {torch.cuda.max_memory_allocated()//1000000}MB"
            )
            if tb_writer is not None:
                valid_info.write_summary(
                    tb_writer, "train/valid_", params.batch_idx_train
                )

    if not tot_loss["frames"]:
        raise RuntimeError("The sampler produced no training batches")
    if (batch_idx + 1) % params.valid_interval:
        valid_info = compute_validation_loss(params, model, sp, valid_dl, world_size)
        logging.info("Epoch %s, validation: %s", params.cur_epoch, valid_info)
        if tb_writer is not None:
            valid_info.write_summary(tb_writer, "train/valid_", params.batch_idx_train)

    loss_value = tot_loss["loss"] / tot_loss["frames"]
    params.train_loss = loss_value
    if params.train_loss < params.best_train_loss:
        params.best_train_epoch = params.cur_epoch
        params.best_train_loss = params.train_loss


def load_turn_label_names(path: Path):
    labels = json.loads(path.read_text(encoding="utf-8"))
    if not labels or sorted(labels.values()) != list(range(len(labels))):
        raise ValueError(f"Expected contiguous turn IDs in {path}")
    return sorted(labels, key=labels.__getitem__)


def filter_training_pairs(pair, max_duration):
    targets, partners = pair
    targets = targets.filter(
        lambda cut: cut.duration <= max_duration
        and (cut.custom["asr_valid"] or cut.custom["turn_label_present"])
    )
    ids = {cut.id for cut in targets}
    if not ids:
        raise ValueError("No trainable pairs after applying duration and label filters")
    return targets, partners.filter(lambda cut: cut.id in ids)


def activity_frame_timing(params):
    """Return the first frontend observation end and output stride in seconds."""
    if params.use_raw_wav:
        receptive_field = stride = 1
        for _, kernel, layer_stride in params.feature_enc_layers:
            receptive_field += (kernel - 1) * stride
            stride *= layer_stride
        # Each encoder output groups two consecutive frontend frames.
        return (receptive_field + stride) / params.sample_rate, 2 * stride / params.sample_rate

    # The Conv2d frontend sees nine 10 ms Fbank frames at a time, with stride
    # two. The second frontend frame in the output pair ends at Fbank index 10.
    # Zipformer ConvNeXt (and noncausal Zapformer) reads three more 20 ms frames.
    right_context = 0.060 if params.encoder_type == "zipformer" or not params.causal else 0.0
    # Frame 0 is centered at 5 ms and has a 25 ms analysis window.
    return 0.1175 + right_context, 0.040


@torch.inference_mode()
def predict_batch(model, sp, batch, turn_label_names):
    """Decode both lanes; the turn is read at each lane's last frame."""
    device = next(model.parameters()).device
    out = model.encode_for_inference(
        batch["inputs"].to(device), batch["input_lens"].to(device)
    )
    encoder_out = out["encoder_out"].flatten(0, 1)
    lengths = out["lengths"].repeat_interleave(2)
    if model.use_transducer:
        from model.beam_search import greedy_search_batch

        token_ids = greedy_search_batch(model, encoder_out, lengths)
    else:
        blank_id = sp.piece_to_id("<blk>")
        paths = model.ctc_output(encoder_out).argmax(dim=-1)
        token_ids = [
            [token for token in path[:length].unique_consecutive().tolist() if token != blank_id]
            for path, length in zip(paths, lengths.tolist())
        ]
    last = (out["lengths"] - 1)[:, None, None, None].expand(-1, 2, 1, out["turn_logits"].size(-1))
    logits = out["turn_logits"].gather(2, last).squeeze(2)  # (B, 2, S)
    texts = sp.decode(token_ids)
    return {
        "text": [texts[i:i + 2] for i in range(0, len(texts), 2)],
        "turn": [[turn_label_names[i] for i in pair] for pair in logits.argmax(-1).tolist()],
        "turn_logits": logits,
    }


def run(rank, world_size, args):
    """
    Args:
      rank:
        It is a value between 0 and `world_size-1`, which is
        passed automatically by `mp.spawn()` in :func:`main`.
        The node with rank 0 is responsible for saving checkpoint.
      world_size:
        Number of GPUs for DDP training.
      args:
        The return value of get_parser().parse_args()
    """
    params = get_params()
    params.update(vars(args))
    resolve_encoder_defaults(params)
    if params.use_raw_wav:
        params.feature_dim = params.feature_enc_layers[-1][0]
        params.subsampling_factor = 2
        for _, _, stride in params.feature_enc_layers:
            params.subsampling_factor *= stride
    params.turn_label_names = load_turn_label_names(
        args.turn_labels or args.smoothconv_fbank_dir.parent / "turn_labels.json"
    )

    fix_random_seed(params.seed)
    if world_size > 1:
        setup_dist(rank, world_size, params.master_port)

    setup_logger(f"{params.exp_dir}/log/log-train")
    logging.info("Training started")

    if args.tensorboard and rank == 0:
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=f"{params.exp_dir}/tensorboard")
    else:
        tb_writer = None

    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", rank)
    logging.info(f"Device: {device}")
    params.use_fp16 = params.use_fp16 and device.type == "cuda"

    sp = Tokenizer.load(args.lang, args.lang_type)

    # <blk> is defined in local/prepare_lang_char.py
    params.blank_id = sp.piece_to_id("<blk>")
    params.vocab_size = sp.get_piece_size()

    if not params.use_transducer:
        params.ctc_loss_scale = 1.0

    logging.info(params)

    logging.info("About to create model")
    model = get_model(params)

    num_param = sum([p.numel() for p in model.parameters()])
    logging.info(f"Number of model parameters: {num_param}")

    assert params.save_every_n >= params.average_period
    model_avg: Optional[nn.Module] = None
    if rank == 0:
        # model_avg is only used with rank 0
        model_avg = copy.deepcopy(model).to(torch.float64)

    assert params.start_epoch > 0, params.start_epoch
    checkpoints = load_checkpoint_if_available(
        params=params, model=model, model_avg=model_avg
    )

    model.to(device)
    if world_size > 1:
        logging.info("Using DDP")
        model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    optimizer = ScaledAdam(
        get_parameter_groups_with_lrs(model, lr=params.base_lr, include_names=True),
        lr=params.base_lr,  # should have no effect
        clipping_scale=2.0,
    )

    scheduler = Eden(optimizer, params.lr_batches, params.lr_epochs)

    if checkpoints and "optimizer" in checkpoints:
        logging.info("Loading optimizer state dict")
        optimizer.load_state_dict(checkpoints["optimizer"])

    if (
        checkpoints
        and "scheduler" in checkpoints
        and checkpoints["scheduler"] is not None
    ):
        logging.info("Loading scheduler state dict")
        scheduler.load_state_dict(checkpoints["scheduler"])

    if params.print_diagnostics:
        opts = diagnostics.TensorDiagnosticOptions(
            512
        )  # allow 4 megabytes per sub-module
        diagnostic = diagnostics.attach_diagnostics(model, opts)

    if params.inf_check:
        register_inf_check_hooks(model)

    corpus = DualAsrFbankDataModule(args, activity_frame_timing(params))
    train_cuts = filter_training_pairs(corpus.train_cuts(), params.max_cut_duration)

    # The eager paired cuts support epoch checkpointing without sampler state.
    train_dl = corpus.train_dataloaders(train_cuts)
    valid_cuts = filter_training_pairs(corpus.valid_cuts(), params.max_cut_duration)
    valid_dl = corpus.valid_dataloaders(valid_cuts)

    if not params.print_diagnostics:
        scan_pessimistic_batches_for_oom(
            model=model,
            train_dl=train_dl,
            optimizer=optimizer,
            sp=sp,
            params=params,
        )

    scaler = GradScaler(enabled=params.use_fp16, init_scale=1.0, device='cuda')
    if checkpoints and "grad_scaler" in checkpoints:
        logging.info("Loading grad scaler state dict")
        scaler.load_state_dict(checkpoints["grad_scaler"])

    for epoch in range(params.start_epoch, params.num_epochs + 1):
        scheduler.step_epoch(epoch - 1)
        fix_random_seed(params.seed + epoch - 1)
        train_dl.sampler.set_epoch(epoch - 1)

        if tb_writer is not None:
            tb_writer.add_scalar("train/epoch", epoch, params.batch_idx_train)

        params.cur_epoch = epoch

        train_one_epoch(
            params=params,
            model=model,
            model_avg=model_avg,
            optimizer=optimizer,
            scheduler=scheduler,
            sp=sp,
            train_dl=train_dl,
            valid_dl=valid_dl,
            scaler=scaler,
            tb_writer=tb_writer,
            world_size=world_size,
            rank=rank,
        )

        if params.print_diagnostics:
            diagnostic.print_diagnostics()
            break

        save_checkpoint(
            params=params,
            model=model,
            model_avg=model_avg,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=None,
            scaler=scaler,
            rank=rank,
        )

    logging.info("Done!")

    if world_size > 1:
        torch.distributed.barrier()
        cleanup_dist()


def display_and_save_batch(
    batch: dict,
    params: AttributeDict,
    sp: Tokenizer,
) -> None:
    """Display the batch statistics and save the batch into disk.

    Args:
      batch:
        A batch of data. See `lhotse.dataset.K2SpeechRecognitionDataset()`
        for the content in it.
      params:
        Parameters for training. See :func:`get_params`.
      sp:
        The BPE model.
    """
    from lhotse.utils import uuid4

    filename = f"{params.exp_dir}/batch-{uuid4()}.pt"
    logging.info(f"Saving batch to {filename}")
    torch.save(batch, filename)

    supervisions = batch["supervisions"]
    features = batch["inputs"]

    logging.info(f"features shape: {features.shape}")

    y = sp.encode(supervisions["text"], out_type=int)
    num_tokens = sum(len(i) for i in y)
    logging.info(f"num tokens: {num_tokens}")


def scan_pessimistic_batches_for_oom(
    model: Union[nn.Module, DDP],
    train_dl: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    sp: Tokenizer,
    params: AttributeDict,
):
    from lhotse.dataset import find_pessimistic_batches

    logging.info(
        "Sanity check -- see if any of the batches in epoch 1 would cause OOM."
    )
    batches, crit_values = find_pessimistic_batches(train_dl.sampler)
    for criterion, cuts in batches.items():
        batch = train_dl.dataset[cuts]
        try:
            with torch.amp.autocast(enabled=params.use_fp16, device_type='cuda'):
                loss, _ = compute_loss(
                    params=params,
                    model=model,
                    sp=sp,
                    batch=batch,
                    is_training=True,
                )
            loss.backward()
            optimizer.zero_grad()
        except Exception as e:
            if "CUDA out of memory" in str(e):
                logging.error(
                    "Your GPU ran out of memory with the current "
                    "max_duration setting. We recommend decreasing "
                    "max_duration and trying again.\n"
                    f"Failing criterion: {criterion} "
                    f"(={crit_values[criterion]}) ..."
                )
            display_and_save_batch(batch, params=params, sp=sp)
            raise
        logging.info(
            f"Maximum memory allocated so far is {torch.cuda.max_memory_allocated()//1000000}MB"
        )


def main():
    parser = get_parser()
    Tokenizer.add_arguments(parser)
    DualAsrFbankDataModule.add_arguments(parser)
    
    args = parser.parse_args()
    if not args.exp_dir:
        args.exp_dir = "exp_smoothconv_dual"
        if args.encoder_type != "zipformer":
            args.exp_dir += f"_{args.encoder_type}"
        if args.use_raw_wav:
            args.exp_dir += "_wav"
        if args.positional_embedding != "relative":
            args.exp_dir += f"_{args.positional_embedding}"
    args.exp_dir = Path(args.exp_dir)
    if args.smoothconv_fbank_dir is None:
        parser.error("--smoothconv-fbank-dir is required")
    if args.lang is None:
        parser.error("--lang is required")
    if args.on_the_fly_feats or args.use_pretrained:
        parser.error("On-the-fly Fbanks and pretrained encoders are unsupported")
    frontend = "linear" if args.use_raw_wav else "conv"
    if args.encoder_embed_type not in (None, frontend):
        parser.error(f"This input mode requires --encoder-embed-type {frontend}")
    args.encoder_embed_type = frontend
    if args.start_batch:
        parser.error("SmoothConv paired cuts support resume from --start-epoch only")
    if args.max_cut_duration <= 0 or args.turn_loss_scale <= 0:
        parser.error("--max-cut-duration and --turn-loss-scale must be positive")

    world_size = args.world_size
    assert world_size >= 1
    if world_size > 1:
        devices = torch.cuda.device_count()
        if devices < world_size or not torch.distributed.is_nccl_available():
            parser.error(f"DDP needs {world_size} CUDA devices and NCCL (visible devices: {devices})")
        mp.spawn(run, args=(world_size, args), nprocs=world_size, join=True)
    else:
        run(rank=0, world_size=1, args=args)


torch.set_num_threads(1)
torch.set_num_interop_threads(1)

if __name__ == "__main__":
    main()
