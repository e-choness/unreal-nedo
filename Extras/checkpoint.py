"""Turns a NeDO checkpoint (.pt) into the plugin's weights, with Python's standard library only (no PyTorch).

    python Extras/checkpoint.py <checkpoint.pt> <out.nedo>       the weight file reference.py reads
    python Extras/checkpoint.py <checkpoint.pt> --unreal <plugin>  Source/NeDO/Private/NeDOWeights.inl and Shaders/Private/NeDOLayout.ush

For Unreal every Linear's weight is stored transposed ([in][out]), so that the threads of a group, one per output
channel, read neighbouring floats; NeDOLayout.ush gives where each tensor starts.

A .pt file is a zip: data.pkl indexes the tensors, data/<key> holds their bytes. The weight file is
    'NEDO' | u32 version | u32 width | u32 depth | f32 initial_scale | u32 count | count x (u16 name length | name | u32 dims | dims x u32 | f32 data)
in the order the network's state dict lists them.
"""
import pickle, struct, sys, zipfile
from collections import OrderedDict


class Storage:
    def __init__(self, key, dtype):
        self.key, self.dtype = key, dtype


class Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)


def rebuild_tensor(storage, offset, size, stride, *rest):
    return Tensor(storage, offset, size, stride)


def rebuild_parameter(data, *rest):
    return data


class Reader(pickle.Unpickler):
    STORAGES = {'FloatStorage': 'f4', 'DoubleStorage': 'f8', 'LongStorage': 'i8', 'IntStorage': 'i4', 'BoolStorage': 'b1', 'HalfStorage': 'f2', 'BFloat16Storage': 'bf2'}

    def find_class(self, module, name):
        if module == 'torch._utils' and name == '_rebuild_tensor_v2':
            return rebuild_tensor
        if module == 'torch._utils' and name == '_rebuild_parameter':
            return rebuild_parameter
        if module == 'collections' and name == 'OrderedDict':
            return OrderedDict
        if module == 'torch' and name in self.STORAGES:
            return self.STORAGES[name]
        if module == 'torch' and name in ('float32', 'float64'):
            return name
        raise pickle.UnpicklingError(f'refusing {module}.{name}')

    def persistent_load(self, pid):
        kind, dtype, key, location, numel = pid
        return Storage(key, dtype)


def values(archive, root, tensor):
    if tensor.storage.dtype != 'f4':
        raise ValueError(f'{tensor.storage.dtype} tensors are not supported')
    raw = archive.read(f'{root}/data/{tensor.storage.key}')
    flat = struct.unpack(f'<{len(raw) // 4}f', raw)
    count = 1
    for n in tensor.size:
        count *= n
    out = []
    index = [0] * len(tensor.size)
    for _ in range(count):
        out.append(flat[tensor.offset + sum(i * s for i, s in zip(index, tensor.stride))])
        for d in reversed(range(len(index))):
            index[d] += 1
            if index[d] < tensor.size[d]:
                break
            index[d] = 0
    return out


def main(source, target):
    archive = zipfile.ZipFile(source)
    pkl = next(n for n in archive.namelist() if n.endswith('data.pkl'))
    root = pkl.rsplit('/', 1)[0]
    checkpoint = Reader(archive.open(pkl)).load()
    network = checkpoint['network']
    settings = checkpoint.get('config', {}).get('network', {})
    width, depth, scale = settings.get('width', 96), settings.get('depth', 1), settings.get('initial_scale', 1e-4)
    with open(target, 'wb') as out:
        out.write(b'NEDO' + struct.pack('<IIIfI', 1, width, depth, scale, len(network)))
        for name, tensor in network.items():
            data = values(archive, root, tensor)
            encoded = name.encode()
            out.write(struct.pack('<H', len(encoded)) + encoded + struct.pack('<I', len(tensor.size)))
            out.write(struct.pack(f'<{len(tensor.size)}I', *tensor.size))
            out.write(struct.pack(f'<{len(data)}f', *data))
            print(f'{name:40s} {tensor.size}')
    print(f'width {width}, depth {depth}, initial scale {scale}; other keys: {[k for k in checkpoint if k != "network"]}')


NAMES = {'input_encoder.0': 'ENC0', 'input_encoder.2': 'ENC1', 'blocks.0.norm1': 'NORM1', 'blocks.0.projection': 'PROJ',
         'blocks.0.norm2': 'NORM2', 'blocks.0.mlp.0': 'MLP0', 'blocks.0.mlp.2': 'MLP1', 'output_norm': 'NORMOUT',
         'direction_head.0': 'DIR0', 'direction_head.2': 'DIR1', 'scale_head.0': 'SCALE0', 'scale_head.2': 'SCALE1'}


def unreal(source, plugin):
    import os
    archive = zipfile.ZipFile(source)
    pkl = next(n for n in archive.namelist() if n.endswith('data.pkl'))
    root = pkl.rsplit('/', 1)[0]
    checkpoint = Reader(archive.open(pkl)).load()
    settings = checkpoint.get('config', {}).get('network', {})
    if (settings.get('width', 96), settings.get('depth', 1)) != (96, 1):
        raise ValueError('the plugin\'s shaders are written for width 96, depth 1')
    data, defines = [], []
    for name, tensor in checkpoint['network'].items():
        module, kind = name.rsplit('.', 1)
        label = NAMES[module] + ('_W' if kind == 'weight' else '_B')
        flat = values(archive, root, tensor)
        if len(tensor.size) == 2:
            rows, cols = tensor.size
            flat = [flat[r * cols + c] for c in range(cols) for r in range(rows)]
        defines.append((label, len(data)))
        data += flat
    stamp = os.path.basename(source)
    with open(os.path.join(plugin, 'Shaders/Private/NeDOLayout.ush'), 'w', newline='\n') as out:
        out.write(f'// Generated by Extras/checkpoint.py from {stamp}: where each tensor of the network starts in Weights.\n#pragma once\n')
        for label, offset in defines:
            out.write(f'#define {label} {offset}\n')
        out.write(f'#define WEIGHT_COUNT {len(data)}\n')
    with open(os.path.join(plugin, 'Source/NeDO/Private/NeDOWeights.inl'), 'w', newline='\n') as out:
        out.write(f'// Generated by Extras/checkpoint.py from {stamp}: NeDO\'s pretrained network (Apache License 2.0),\n')
        out.write('// every Linear transposed to [in][out]. Shaders/Private/NeDOLayout.ush says where each tensor starts.\n')
        out.write(f'static constexpr float NeDOInitialScale = {settings.get("initial_scale", 1e-4)!r}f;\n')
        out.write(f'static const float NeDOWeights[{len(data)}] = {{\n')
        for i in range(0, len(data), 8):
            out.write('\t' + ', '.join(f'{v:.9g}f' for v in data[i:i + 8]) + ',\n')
        out.write('};\n')
    print(f'{len(data)} weights for Unreal')


if __name__ == '__main__':
    if sys.argv[2] == '--unreal':
        unreal(sys.argv[1], sys.argv[3])
    else:
        main(*sys.argv[1:3])
