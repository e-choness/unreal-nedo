"""NeDO's solver in NumPy: the reference the plugin's GPU solver is checked against, and a test bench for settings.

    python Extras/reference.py <weights.nedo> [dt] [iterations] [seconds]

Follows nedo/solver/solver.py, nedo/nn/network.py and nedo/energy/kernels.py (no cloth-cloth contact, no DAT search:
updates are truncated to the radius DAT would allow in free space). Metres, kilograms, seconds, y up.
"""
import math, struct, sys
import numpy as np


def load(path):
    raw = open(path, 'rb').read()
    assert raw[:4] == b'NEDO'
    version, width, depth, scale, count = struct.unpack_from('<IIIfI', raw, 4)
    at, weights = 24, {}
    for _ in range(count):
        (length,) = struct.unpack_from('<H', raw, at); at += 2
        name = raw[at:at + length].decode(); at += length
        (dims,) = struct.unpack_from('<I', raw, at); at += 4
        shape = struct.unpack_from(f'<{dims}I', raw, at); at += 4 * dims
        n = int(np.prod(shape))
        weights[name] = np.frombuffer(raw, '<f4', n, at).reshape(shape).astype(np.float64); at += 4 * n
    return weights, scale


def layer_norm(x, w, b, prefix):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * w[prefix + '.weight'] + w[prefix + '.bias']


def linear(x, w, prefix):
    return x @ w[prefix + '.weight'].T + w[prefix + '.bias']


def silu(x):
    return x / (1 + np.exp(-x))


def gelu(x):
    # erf by Abramowitz and Stegun 7.1.26 (error below 1.5e-7)
    z = np.abs(x) / math.sqrt(2)
    t = 1 / (1 + .3275911 * z)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * np.exp(-z * z)
    return 0.5 * x * (1 + np.sign(x) * y)


def soft_clip(x):
    return 10 * np.tanh(x / 10)


class Network:
    def __init__(self, path):
        self.w, self.initial_scale = load(path)

    def __call__(self, gradient, last_gradient, last_update, log_scale, pinned, neighbors):
        w = self.w
        mask = pinned[:, None]
        raw = np.where(mask, 0, gradient)
        peak = np.abs(raw).max()
        scaled = raw / (peak if peak > 0 else 1)
        count = max((~pinned).sum() * 3, 1)
        rms = max(peak * math.sqrt(max((scaled ** 2).sum() / count, 1e-38)), 1e-38)
        step = np.maximum(np.exp(log_scale), 1e-38)
        features = np.concatenate((soft_clip(raw / rms), soft_clip(np.where(mask, 0, last_gradient) / rms),
                                   soft_clip(np.where(mask, 0, last_update) / step)), -1)
        hidden = linear(silu(linear(features, w, 'input_encoder.0')), w, 'input_encoder.2')
        n1 = layer_norm(hidden, w, None, 'blocks.0.norm1')
        mean = np.stack([n1[list(nb)].mean(0) for nb in neighbors])
        x = hidden + linear(mean, w, 'blocks.0.projection')
        x = x + linear(gelu(linear(layer_norm(x, w, None, 'blocks.0.norm2'), w, 'blocks.0.mlp.0')), w, 'blocks.0.mlp.2')
        normalized = layer_norm(x, w, None, 'output_norm')
        direction = np.tanh(linear(silu(linear(normalized, w, 'direction_head.0')), w, 'direction_head.2'))
        controller = 2 * np.tanh(linear(silu(linear(normalized.mean(0), w, 'scale_head.0')), w, 'scale_head.2') / 2) - 1
        log_scale = np.maximum(log_scale + controller, -20)
        return np.exp(log_scale) * direction, raw, log_scale


class Cloth:
    """A sheet: rest positions, triangles, pinned vertices; material as in nedo/config.py."""

    def __init__(self, rest, faces, pinned, density=.2, tri_ke=10., tri_ka=20., edge_ke=1e-3):
        self.rest, self.faces, self.pinned = rest, faces, pinned
        a, b = rest[faces[:, 1]] - rest[faces[:, 0]], rest[faces[:, 2]] - rest[faces[:, 0]]
        cross = np.cross(a, b)
        self.area = .5 * np.linalg.norm(cross, axis=1)
        b0 = a / np.linalg.norm(a, axis=1, keepdims=True)
        b1 = np.cross(cross / np.linalg.norm(cross, axis=1, keepdims=True), b0)
        dm = np.stack((np.stack(((b0 * a).sum(1), (b0 * b).sum(1)), 1), np.stack(((b1 * a).sum(1), (b1 * b).sum(1)), 1)), 1)
        self.dm_inverse = np.linalg.inv(dm)
        self.mass = np.zeros(len(rest))
        for c in range(3):
            np.add.at(self.mass, faces[:, c], self.area / 3 * density)
        edges = {}
        for f, tri in enumerate(faces):
            for c in range(3):
                i, j = sorted((tri[c], tri[(c + 1) % 3]))
                edges.setdefault((i, j), []).append((f, tri[(c + 2) % 3]))
        self.edges = np.array(sorted(edges))
        hinges = [(o[0][1], o[1][1], i, j) for (i, j), o in edges.items() if len(o) == 2]
        self.hinges = np.array(hinges).reshape(-1, 4)
        self.bending_weight = edge_ke * np.linalg.norm(rest[self.hinges[:, 3]] - rest[self.hinges[:, 2]], axis=1)
        self.mu, self.bulk = tri_ke, tri_ka + tri_ke
        self.slope = (self.bulk * (1e-10 - 1) - tri_ke) / 2e-10
        self.neighbors = [{v} for v in range(len(rest))]
        for i, j in self.edges:
            self.neighbors[i].add(j); self.neighbors[j].add(i)
        self.rest_length = np.linalg.norm(rest[self.edges[:, 1]] - rest[self.edges[:, 0]], axis=1)

    def gradient(self, x, inertial, dt, gravity):
        g = self.mass[:, None] * (x - inertial) / dt ** 2
        g[:, 1] += gravity * self.mass
        f, inv = self.faces, self.dm_inverse
        a, b = x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]
        f0 = a * inv[:, 0, 0, None] + b * inv[:, 1, 0, None]
        f1 = a * inv[:, 0, 1, None] + b * inv[:, 1, 1, None]
        cross = np.cross(f0, f1)
        det = (cross ** 2).sum(1)
        ratio = np.sqrt(np.maximum(det, 1e-20))
        derivative = np.where(det < 1e-20, self.slope, (self.bulk * (ratio - 1) - self.mu) / (2 * ratio))
        p0 = self.area[:, None] * (self.mu * f0 + 2 * derivative[:, None] * np.cross(f1, cross))
        p1 = self.area[:, None] * (self.mu * f1 + 2 * derivative[:, None] * np.cross(cross, f0))
        g1 = p0 * inv[:, 0, 0, None] + p1 * inv[:, 0, 1, None]
        g2 = p0 * inv[:, 1, 0, None] + p1 * inv[:, 1, 1, None]
        np.add.at(g, f[:, 0], -g1 - g2); np.add.at(g, f[:, 1], g1); np.add.at(g, f[:, 2], g2)
        h = self.hinges
        x0, x1, x2, x3 = x[h[:, 0]], x[h[:, 1]], x[h[:, 2]], x[h[:, 3]]
        a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
        first, second, edge = np.cross(a, b), np.cross(c, d), x3 - x2
        al, bl, el = (np.linalg.norm(v, axis=1, keepdims=True) for v in (first, second, edge))
        ok = ((al > 1e-6) & (bl > 1e-6) & (el > 1e-6))[:, 0]
        n1, n2, t = first / np.maximum(al, 1e-12), second / np.maximum(bl, 1e-12), edge / np.maximum(el, 1e-12)
        cr = np.cross(n1, n2)
        cosine, sine = (n1 * n2).sum(1, keepdims=True), (t * cr).sum(1, keepdims=True)
        angle = np.arctan2(sine, cosine)
        scale = self.bending_weight[:, None] * angle / (cosine ** 2 + sine ** 2)
        dc, ds = -sine * scale, cosine * scale
        nd = lambda n, l, v: (v - n * (n * v).sum(1, keepdims=True)) / l
        gg1 = nd(n1, al, dc * n2 + ds * np.cross(n2, t))
        gg2 = nd(n2, bl, dc * n1 + ds * np.cross(t, n1))
        ge = nd(t, el, ds * cr)
        ga, gb, gc, gd = np.cross(b, gg1), np.cross(gg1, a), np.cross(d, gg2), np.cross(gg2, c)
        for k, v in enumerate((-ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge)):
            np.add.at(g, h[ok, k], v[ok])
        return g


def simulate(network, cloth, dt, iterations, seconds, wind=None, pin_motion=None, gravity=9.81, report=10):
    x = cloth.rest.copy()
    v = np.zeros_like(x); pv = v.copy()
    log_scale = np.full(3, math.log(network.initial_scale))
    last_g = np.zeros_like(x); last_u = np.zeros_like(x)
    max_log = math.log(.5 * .85 * .02)
    steps = int(round(seconds / dt))
    for step in range(steps):
        t = step * dt
        pins = cloth.rest[cloth.pinned] + (pin_motion(t + dt) if pin_motion else 0)
        inertial = x + dt * v
        dy = np.clip((pv[:, 1] - v[:, 1]) * dt, 0, gravity * dt * dt)
        target = inertial.copy(); target[:, 1] -= dy
        inertial[cloth.pinned] = pins; target[cloth.pinned] = pins
        candidate = target.copy()
        for _ in range(iterations):
            g = cloth.gradient(candidate, inertial, dt, gravity)
            if wind is not None:
                g -= wind(t) * cloth.mass[:, None]
            update, raw, log_scale = network(g, last_g, last_u, log_scale, cloth.pinned, cloth.neighbors)
            proposal = candidate + update
            proposal[cloth.pinned] = pins
            move = proposal - candidate
            length = np.linalg.norm(move, axis=1, keepdims=True)
            proposal = candidate + move * np.minimum(1, .5 * .85 * .02 / np.maximum(length, 1e-12))
            last_g, last_u = raw, proposal - candidate
            log_scale = np.minimum(log_scale, max_log)
            candidate = proposal
        pv, v = v, (candidate - x) / dt
        x = candidate
        if step % report == 0 or step == steps - 1:
            ratio = np.linalg.norm(x[cloth.edges[:, 1]] - x[cloth.edges[:, 0]], axis=1) / cloth.rest_length
            print(f't {t + dt:5.2f}  lowest {x[:, 1].min():+.3f}  stretch max {ratio.max():.3f} mean {ratio.mean():.3f}'
                  f'  speed {np.linalg.norm(v, axis=1).max():.2f}  log scale {np.round(log_scale, 2)}', flush=True)
    return x


def towel(width=.5, height=.8, nx=12, ny=20):
    """A towel hanging from a line by its top edge, in the xy plane."""
    xs, ys = np.meshgrid(np.linspace(-width / 2, width / 2, nx), np.linspace(0, -height, ny))
    rest = np.stack((xs.ravel(), ys.ravel(), np.zeros(nx * ny)), 1)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            faces += [(a, c, b), (b, c, d)] if (i + j) % 2 else [(a, c, d), (a, d, b)]
    pinned = np.zeros(nx * ny, bool); pinned[:nx] = True
    return rest, np.array(faces), pinned


if __name__ == '__main__':
    net = Network(sys.argv[1])
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1 / 300
    iterations = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 1.
    rest, faces, pinned = towel()
    cloth = Cloth(rest, faces, pinned)
    # Pins sweep sideways, so the towel has to swing and catch up.
    simulate(net, cloth, dt, iterations, seconds, pin_motion=lambda t: np.array([.25 * math.sin(4 * t), 0, 0]),
             report=max(1, int(.1 / dt)))
