"""
Step 2 of training: supervised learning on the prepared CCRL positions.

    python3 train.py [--config configs/<name>.yml] [--resume] [--benchmark [N]]

Targets (as in AlphaZero's supervised variant):
    value  : game result for the side to move (+1 / 0 / -1), mean squared error
    policy : the move that was played, cross-entropy over 4608 move indices

Binary layers (XNORConv2d / XNORLinear) keep their real-valued fp_weights; the
forward pass uses sign(W) * alpha and, after backward, update_gradient() maps
the gradient onto fp_weights (XNOR-Net, Algorithm 1).

Checkpoints: models/<run_name>/epoch_<n>.pt and models/<run_name>/latest.pt
--resume     continue models/<run_name>/latest.pt (weights, optimizer, epoch)
--benchmark  time N training batches and estimate the epoch duration; saves nothing
"""
import settings
settings.use_config_from_argv()

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from CCRLDataset import PreparedPositions
from model_io import build_model, load_model, save_checkpoint, checkpoint_state
from settings import config
from xnor_cnn import xnor_layers, shadow_weights


def lr_at(step, total):
    lr0, lr1 = float(config["learning_rate"]), float(config["lr_final"])
    return lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * min(step, total) / max(total, 1)))


def make_optimizer(model):
    shadows = {id(t) for t in shadow_weights(model)}
    params = [p for p in model.parameters() if id(p) not in shadows]
    return torch.optim.Adam(params, lr=float(config["learning_rate"]))


def train_step(model, optimizer, batch, value_weight):
    position, policy_target, value_target = batch
    model.train()
    model.zero_grad(set_to_none=True)          # also clears the shadow-weight gradients
    value, logits = model.forward_raw(position)
    value_loss = torch.nn.functional.mse_loss(value, value_target)
    policy_loss = torch.nn.functional.cross_entropy(logits, policy_target)
    loss = value_weight * value_loss + policy_loss
    loss.backward()
    for layer in xnor_layers(model):           # each binary layer exactly once
        layer.update_gradient()
    optimizer.step()
    acc = (logits.argmax(1) == policy_target).float().mean()
    return value_loss.item(), policy_loss.item(), acc.item()


@torch.no_grad()
def validate(model, data, n, batch=1024):
    if data is None:
        return None
    model.eval()
    n = min(n, len(data))
    idx_all = np.random.default_rng(12345).choice(len(data), size=n, replace=False)
    sums = np.zeros(3)
    for start in range(0, n, batch):
        position, policy_target, value_target = data.batch(idx_all[start:start + batch])
        value, logits = model.forward_raw(position)
        k = len(policy_target)
        sums += [torch.nn.functional.mse_loss(value, value_target).item() * k,
                 torch.nn.functional.cross_entropy(logits, policy_target).item() * k,
                 (logits.argmax(1) == policy_target).float().sum().item()]
    # plain Python floats: checkpoints must stay loadable with weights_only=True
    return {k: float(v) for k, v in zip(("value_mse", "policy_ce", "policy_top1"), sums / n)}


def open_data(split):
    path = os.path.join(config["prepared_dir"], f"{split}.bin")
    if not os.path.exists(path):
        return None
    return PreparedPositions(path)


def benchmark(model, optimizer, data, steps):
    batch_size = int(config["batch_size"])
    rng = np.random.default_rng(0)
    if data is None:
        print("(no prepared data yet: timing on random positions)")
    def make():
        if data is not None:
            return data.batch(rng.integers(0, len(data), batch_size))
        pos = (torch.rand(batch_size, 16, 8, 8) < 0.1).float()
        return pos, torch.randint(0, 4608, (batch_size,)), torch.randint(-1, 2, (batch_size, 1)).float()
    for _ in range(3):
        train_step(model, optimizer, make(), 1.0)
    t = time.time()
    for _ in range(steps):
        train_step(model, optimizer, make(), 1.0)
    rate = steps * batch_size / (time.time() - t)
    print(f"training speed: {rate:,.0f} positions/s  (batch {batch_size}, {config['num_threads']} threads)")
    if data is not None:
        n = len(data)
        print(f"one epoch = {n:,} positions = {n / rate / 3600:.2f} h; "
              f"{config['num_epochs']} epochs = {n * int(config['num_epochs']) / rate / 3600:.1f} h")
    else:
        games = int(config["max_train_games"]) or 2_000_000
        per_game = int(config["positions_per_game"]) or 80
        n = games * per_game
        print(f"with the current data settings (~{n:,} positions): one epoch ~ {n / rate / 3600:.2f} h, "
              f"{config['num_epochs']} epochs ~ {n * int(config['num_epochs']) / rate / 3600:.1f} h")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="config file (default: config.yml)")
    parser.add_argument("--resume", action="store_true", help="continue models/<run_name>/latest.pt")
    parser.add_argument("--benchmark", nargs="?", const=30, type=int, metavar="N",
                        help="time N batches, print the expected training time, save nothing")
    args = parser.parse_args()

    torch.manual_seed(int(config.get("seed", 1)))
    torch.set_num_threads(int(config["num_threads"]))
    run_dir = os.path.join(config["models_dir"], config["run_name"])
    print(f"config: {config['_config_file']}\nrun:    {run_dir}")

    train_data, val_data = open_data("train"), open_data("test")
    model = build_model()
    optimizer = make_optimizer(model)
    n_params = sum(p.numel() for p in model.parameters()) - sum(t.numel() for t in shadow_weights(model))
    print(f"network: {config['num_blocks']}x{config['num_filters']}, xnor={config['xnor_net']}, "
          f"policy_head={config['policy_head']}, {n_params:,} trainable values")

    if args.benchmark:
        benchmark(model, optimizer, train_data, args.benchmark)
        return
    if train_data is None:
        raise SystemExit(f"No training data in {config['prepared_dir']}. Run prepare_ccrl.py first.")

    start_epoch, step = 0, 0
    if args.resume:
        path = os.path.join(run_dir, "latest.pt")
        state, meta = checkpoint_state(path)
        model.load_state_dict(state)
        if "optimizer" in meta:
            optimizer.load_state_dict(meta["optimizer"])
        start_epoch, step = int(meta.get("epoch", 0)), int(meta.get("step", 0))
        print(f"resumed {path} after epoch {start_epoch}")
    elif config.get("load_from_existing_model"):
        model.load_state_dict(load_model(config["model"], eval_mode=False).state_dict())
        print(f"starting from weights of {config['model']}")

    batch_size = int(config["batch_size"])
    epochs = int(config["num_epochs"])
    steps_per_epoch = len(train_data) // batch_size
    total_steps = steps_per_epoch * epochs
    value_weight = float(config["value_loss_weight"])
    log_every = int(config["log_every"])
    rng = np.random.default_rng(int(config.get("seed", 1)) + start_epoch)
    print(f"training positions: {len(train_data):,}; validation: "
          f"{len(val_data) if val_data else 0:,}; {steps_per_epoch:,} batches per epoch")
    history_path = os.path.join(run_dir, "history.jsonl")
    os.makedirs(run_dir, exist_ok=True)

    for epoch in range(start_epoch, epochs):
        order = rng.permutation(len(train_data))
        sums, count, t0, t_log = np.zeros(3), 0, time.time(), time.time()
        for b in range(steps_per_epoch):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, total_steps)
            batch = train_data.batch(order[b * batch_size:(b + 1) * batch_size])
            sums += train_step(model, optimizer, batch, value_weight)
            count += 1
            step += 1
            if count == log_every or b == steps_per_epoch - 1:
                rate = count * batch_size / (time.time() - t_log)
                left = (steps_per_epoch - b - 1) * batch_size / rate
                v, p, a = sums / count
                print(f"epoch {epoch + 1}/{epochs}  batch {b + 1:,}/{steps_per_epoch:,}  "
                      f"value {v:.4f}  policy {p:.4f}  top1 {a:.1%}  lr {lr_at(step, total_steps):.2e}  "
                      f"{rate:,.0f} pos/s  ~{left / 60:.0f} min left in epoch", flush=True)
                sums, count, t_log = np.zeros(3), 0, time.time()

        val = validate(model, val_data, int(config["val_positions"]))
        if val:
            print(f"epoch {epoch + 1} validation: value MSE {val['value_mse']:.4f}  "
                  f"policy CE {val['policy_ce']:.4f}  move accuracy {val['policy_top1']:.1%}  "
                  f"({(time.time() - t0) / 60:.1f} min)")
        extra = dict(epoch=epoch + 1, step=step, validation=val, config_file=config["_config_file"])
        save_checkpoint(os.path.join(run_dir, f"epoch_{epoch + 1}.pt"), model, optimizer, **extra)
        save_checkpoint(os.path.join(run_dir, "latest.pt"), model, optimizer, **extra)
        with open(history_path, "a") as f:
            f.write(json.dumps(dict(epoch=epoch + 1, step=step, validation=val)) + "\n")
        print(f"saved {run_dir}/epoch_{epoch + 1}.pt and latest.pt")


if __name__ == "__main__":
    main()
