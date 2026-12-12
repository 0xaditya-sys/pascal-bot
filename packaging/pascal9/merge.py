"""Fold Pascal's output LoRA into a standalone GGUF without requantizing the learned update."""
from pathlib import Path
import sys

import gguf
import numpy as np


def merge(base_path, adapter_path, destination):
    base = gguf.GGUFReader(base_path)
    adapter = gguf.GGUFReader(adapter_path)
    arch = base.get_field("general.architecture").contents()
    if arch != adapter.get_field("general.architecture").contents():
        raise ValueError("Base and adapter architectures differ")
    weights = {t.name: t.data for t in adapter.tensors}
    if set(weights) != {"output.weight.lora_a", "output.weight.lora_b"}:
        raise ValueError("This exporter supports the Pascal output-layer adapter")
    a = weights["output.weight.lora_a"].astype(np.float32)
    b = weights["output.weight.lora_b"].astype(np.float32)
    scale = adapter.get_field("adapter.lora.alpha").contents() / a.shape[0]
    head = next(t for t in base.tensors if t.name == "output.weight")
    width, vocab = map(int, head.shape)
    if a.shape != (b.shape[1], width) or b.shape[0] != vocab:
        raise ValueError("Adapter dimensions do not match the output layer")
    merged = np.empty((vocab, width), np.float16)
    for start in range(0, vocab, 1024):
        end = min(start + 1024, vocab)
        original = gguf.quants.dequantize(head.data[start:end], head.tensor_type)
        active = np.flatnonzero(b[start:end].any(axis=1))
        original[active] += (b[start:end][active] @ a) * scale
        merged[start:end] = original
    writer = gguf.GGUFWriter(destination, arch, endianess=base.endianess)
    alignment = base.get_field("general.alignment")
    if alignment is not None:
        writer.data_alignment = alignment.contents()
    for field in base.fields.values():
        if field.name.startswith("GGUF.") or field.name in ("general.architecture", "general.name"):
            continue
        kind = field.types[0]
        subtype = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), kind, sub_type=subtype)
    writer.add_name("Pascal 9B")
    for tensor in base.tensors:
        if tensor.name == head.name:
            writer.add_tensor(tensor.name, merged)
        else:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    merge(*map(Path, sys.argv[1:]))
