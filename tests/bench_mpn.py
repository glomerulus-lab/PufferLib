"""Time the recurrent networks' CUDA ops in isolation, without nsys.

Builds the same harness as tests/test_mpn.py (tests/test_mpn_cuda.cu, bf16 by
default, like the trainer) and times, with CUDA events, the network part only
(no encoder, decoder, PPO or env):

  train fwd / bwd   forward_train / backward on one minibatch
                    (minibatch/horizon segments x horizon steps)
  rollout step      one forward step for agents/buffers agents

and scales them to one epoch (agents x horizon steps, replay_ratio 1):
  train/epoch   = (agents*horizon/minibatch) * (fwd + bwd)
  rollout/epoch = horizon * buffers * rollout step

Defaults are config/minimal.ini's sizes. Compare networks, or one network
before/after a kernel change; the trainer adds encoder/decoder/PPO on top.

Run: python tests/bench_mpn.py [mingru] [mpn_pre] [mpn] [--hidden 128] ...
"""
import argparse
import ctypes
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mpn import VP, build_cuda, ptr  # noqa: E402

NETWORK_ID = {"mingru": 0, "mpn_pre": 1, "mpn": 2}  # NetworkType in src/algo.cu


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("nets", nargs="*", help=f"any of {list(NETWORK_ID)} (default: all)")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--agents", type=int, default=8192, help="vec.total_agents")
    p.add_argument("--buffers", type=int, default=2, help="vec.num_buffers")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--float", action="store_true", help="fp32 build instead of bf16")
    p.add_argument("--fwd-rows", default="0",
                   help="mpn forward rows per warp to time, comma-separated "
                        "(0 = default for the hidden size), e.g. 1,2,4")
    p.add_argument("--bwd-rows", default="0",
                   help="mpn backward rows per warp to time, comma-separated "
                        "(0 = default for the hidden size), e.g. 1,2,4")
    args = p.parse_args()
    nets = args.nets or list(NETWORK_ID)
    bad = [n for n in nets if n not in NETWORK_ID]
    if bad:
        p.error(f"unknown network(s) {bad}; choose from {list(NETWORK_ID)}")

    lib = build_cuda(bf16=not args.float)
    fptr = ctypes.POINTER(ctypes.c_float)
    lib.mpn_time_train.argtypes = [VP] * 4 + [ctypes.c_int] * 2 + [fptr] * 2
    lib.mpn_time_rollout.argtypes = [VP] * 2 + [ctypes.c_int] * 2
    lib.mpn_time_rollout.restype = ctypes.c_float
    lib.mpn_set_bwd_rows.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.mpn_set_bwd_rows.restype = ctypes.c_int
    lib.mpn_set_fwd_rows.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.mpn_set_fwd_rows.restype = ctypes.c_int
    fwd_rows = [int(r) for r in args.fwd_rows.split(",")]
    bwd_rows = [int(r) for r in args.bwd_rows.split(",")]

    dev = "cuda"
    dt = torch.float32 if args.float else torch.bfloat16
    H, L, T = args.hidden, args.layers, args.horizon
    B = args.minibatch // T
    roll_B = args.agents // args.buffers
    mb_per_epoch = args.agents * T // args.minibatch
    g = torch.Generator(device=dev).manual_seed(0)

    print(f"\nH={H} layers={L} horizon={T} minibatch={args.minibatch} "
          f"({B} segments) agents={args.agents} buffers={args.buffers} "
          f"{'fp32' if args.float else 'bf16'} on {torch.cuda.get_device_name()}")
    print(f"{'network':<11} {'train fwd':>10} {'train bwd':>10} {'train/epoch':>12} "
          f"{'rollout step':>13} {'rollout/epoch':>14}")

    runs = [(net, f, b) for net in nets
            for f in (fwd_rows if net == "mpn" else [0])
            for b in (bwd_rows if net == "mpn" else [0])]
    for net, frows, brows in runs:
        label = net
        if net == "mpn":
            label += (f" f{lib.mpn_set_fwd_rows(frows, H)}"
                      f" b{lib.mpn_set_bwd_rows(brows, H)}")
        # Train shapes. The harness ties B to both train and rollout
        # activations, so rollout gets its own init below (it leaks the
        # previous allocations, which is fine for a one-shot benchmark).
        S = lib.mpn_init(B, T, H, L, 1, NETWORK_ID[net])
        x = torch.randn(B, T, H, generator=g, device=dev).to(dt)
        state = (0.1 * torch.randn(L, B, S, generator=g, device=dev)).to(dt)
        term = (torch.rand(B, T, generator=g, device=dev) < 0.02).to(dt)
        grad = torch.randn(B, T, H, generator=g, device=dev).to(dt)
        fwd, bwd = ctypes.c_float(), ctypes.c_float()
        lib.mpn_time_train(ptr(x), ptr(state), ptr(term), ptr(grad),
                           args.warmup, args.iters, ctypes.byref(fwd), ctypes.byref(bwd))
        del x, state, term, grad

        S = lib.mpn_init(roll_B, 1, H, L, 1, NETWORK_ID[net])
        x = torch.randn(roll_B, H, generator=g, device=dev).to(dt)
        state = torch.zeros(L, roll_B, S, device=dev, dtype=dt)
        roll = lib.mpn_time_rollout(ptr(x), ptr(state), args.warmup, args.iters)
        del x, state
        torch.cuda.empty_cache()

        train_epoch = mb_per_epoch * (fwd.value + bwd.value) / 1000
        roll_epoch = T * args.buffers * roll / 1000
        print(f"{label:<11} {fwd.value:>8.2f}ms {bwd.value:>8.2f}ms {train_epoch:>10.3f}s "
              f"{roll:>11.3f}ms {roll_epoch:>12.3f}s")
    print()


if __name__ == "__main__":
    main()
