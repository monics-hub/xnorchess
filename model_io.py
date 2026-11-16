"""
Building, saving and loading networks.

The architecture always comes from the config (num_blocks, num_filters,
policy_head, ...). New checkpoints also record the architecture they were
trained with, so loading one with a mismatching config stops with a message
that says exactly which config keys to change. Old 2025 checkpoints (a bare
state_dict) are inspected to suggest the right settings.
"""
import os

import torch

from settings import config

ARCH_KEYS = ("xnor_net", "num_blocks", "num_filters", "policy_head", "policy_conv_kernel_size",
             "resnet_batchnorm", "full_precision_first_last", "value_conv_output_channels",
             "value_linear_mid", "policy_conv_output_channels", "input_planes")


def arch():
    return {k: config.get(k) for k in ARCH_KEYS}


def build_model():
    from alpha_net import AlphaZeroNet
    return AlphaZeroNet()


def _guess_arch(state):
    """Infer the main architecture settings from a bare state_dict."""
    guess = {}
    first = state.get("conv.fp_weights", state.get("conv.weight"))
    if first is not None:
        guess["num_filters"] = int(first.shape[0])
    blocks = {k.split(".")[1] for k in state if k.startswith("residualBlocks.")}
    guess["num_blocks"] = len(blocks)
    guess["xnor_net"] = any(k.endswith("fp_weights") for k in state)
    guess["policy_head"] = "fc" if any(k.startswith("policyHead.fc") for k in state) else "conv"
    if guess["xnor_net"] and blocks:
        guess["resnet_batchnorm"] = any(".bn1." in k for k in state)
    return guess


def checkpoint_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"], ckpt
    return ckpt, {}


def load_model(path=None, eval_mode=True):
    path = path or config["model"]
    if not os.path.exists(path):
        raise SystemExit(f"Checkpoint not found: {path}\n"
                         f"Train one first (see MANUAL.md) or set `model:` in {config['_config_file']}")
    state, meta = checkpoint_state(path)
    model = build_model()
    trained = meta.get("arch")
    if trained:
        diff = {k: v for k, v in trained.items() if config.get(k) != v}
        if diff:
            lines = "\n".join(f"    {k}: {v}" for k, v in diff.items())
            raise SystemExit(f"{path} was trained with a different architecture.\n"
                             f"Set these keys in {config['_config_file']} (or use its profile):\n{lines}")
    try:
        model.load_state_dict(state)
    except RuntimeError as err:
        if any(k.startswith("convBlock1.") for k in state):
            raise SystemExit(f"{path} was saved by an older version of the code (layer names "
                             f"convBlock1 / conv1.conv1 / biased linear layers) and cannot be loaded "
                             f"without a key-renaming converter. Loadable 2025 checkpoints: "
                             f"model_1x24x1000.pt and model_1x24x2.pt (configs/legacy_1x24_fc.yml).")
        guess = _guess_arch(state)
        lines = "\n".join(f"    {k}: {v}" for k, v in guess.items())
        raise SystemExit(f"{path} does not match the architecture in {config['_config_file']}.\n"
                         f"From its weights it looks like:\n{lines}\n"
                         f"Old 2025 checkpoints: use --config configs/legacy_1x24_fc.yml and set "
                         f"`model:` / num_filters / num_blocks accordingly.\n\nPyTorch said: {err}")
    if eval_mode:
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
    return model


def save_checkpoint(path, model, optimizer=None, **extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {"model": model.state_dict(), "arch": arch()}
    if optimizer is not None:
        data["optimizer"] = optimizer.state_dict()
    data.update(extra)
    tmp = path + ".tmp"
    torch.save(data, tmp)
    os.replace(tmp, path)
