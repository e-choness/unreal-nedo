"""NeDO's own solver (CUDA) on the reference towel: what reference.py and the plugin must reproduce.

    docker run --rm --gpus all -v <plugin>:/p -v <nedo checkout>:/nedo -w /p -e PYTHONPATH=/nedo unreal-nedo/cuda:1 \
        python Extras/truth.py <checkpoint.pt> [dt] [iterations] [seconds] [dat 0|1]
"""
import math, sys
from dataclasses import replace

import numpy as np
import torch

from nedo.config import inference_weights, load_checkpoint, load_config
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver import Solver
from nedo.state import Control, State

sys.path.insert(0, '/p/Extras')
from reference import towel  # noqa: E402


def main():
    checkpoint = sys.argv[1]
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1 / 300
    iterations = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 1.
    dat = bool(int(sys.argv[5])) if len(sys.argv) > 5 else True
    device = torch.device('cuda')
    config = load_config('/nedo/config.yaml')
    config = replace(config, physics=replace(config.physics, dt=dt),
                     solver=replace(config.solver, iterations=iterations, dat=dat))
    weights = inference_weights(load_checkpoint(checkpoint))
    network = LearnedOptimizer(**weights['config']['network']).to(device).eval()
    network.load_state_dict(weights['network'])

    rest, faces, pinned = towel()
    rest_t = torch.tensor(rest, dtype=torch.float32, device=device)
    model = ModelBuilder(rest_t, torch.tensor(faces, device=device), pinned=torch.tensor(pinned, device=device)) \
        .build(config.material, config.physics, filter_rings=config.solver.filter_rings)
    no_body = torch.zeros((0, 3), dtype=torch.float32, device=device)
    solver = Solver(model, network, torch.zeros((0, 3), dtype=torch.long, device=device), config=config.solver,
                    prescribe_pins=False)
    state = State(rest_t.clone(), torch.zeros_like(rest_t))
    edges = model.edges
    steps = int(round(seconds / dt))
    report = max(1, int(.1 / dt))
    pin_rest = rest_t[model.pinned]
    for step in range(steps):
        t = (step + 1) * dt
        pins = pin_rest + torch.tensor([.25 * math.sin(4 * t), 0, 0], device=device)
        solver.step(state, Control(no_body, no_body, pins), compute_energy=False)
        if step % report == 0 or step == steps - 1:
            x = state.positions
            ratio = model.edge_ratios(x)
            log_scale = state.history.log_scale.flatten().cpu().numpy()
            print(f't {t:5.2f}  lowest {x[:, 1].min().item():+.3f}  stretch max {ratio.max().item():.3f} '
                  f'mean {ratio.mean().item():.3f}  speed {state.velocity.norm(dim=1).max().item():.2f}  '
                  f'log scale {np.round(log_scale, 2)}', flush=True)


if __name__ == '__main__':
    with torch.no_grad():
        main()
