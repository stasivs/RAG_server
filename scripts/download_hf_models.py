#!/usr/bin/env python
"""Export a Hugging Face encoder model to ONNX in Triton repository layout."""

import argparse
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModel, AutoTokenizer


DEFAULT_TRITON_CONFIG_PBTXT_TEMPLATE = """name: "{model_name}"
backend: "onnxruntime"
max_batch_size: {max_batch_size}

input [
  {{
    name: "input_ids"
    data_type: TYPE_INT64
    dims: [ -1 ]
  }},
  {{
    name: "attention_mask"
    data_type: TYPE_INT64
    dims: [ -1 ]
  }}
]

output [
  {{
    name: "sentence_embedding"
    data_type: TYPE_FP32
    dims: [ {embedding_dim} ]
  }}
]

instance_group [
  {{
    kind: KIND_{instance_kind}
    count: 1
  }}
]
"""


def load_encoder(model_id: str):
    """Load encoder model and tokenizer from Hugging Face."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    return model, tokenizer


def build_encoder_wrapper(encoder: torch.nn.Module) -> torch.nn.Module:
    """Wrap encoder with simple CLS pooling for ONNX export."""

    class EncoderWrapper(torch.nn.Module):
        def __init__(self, base_encoder: torch.nn.Module):
            super().__init__()
            self.encoder = base_encoder

        def forward(self, input_ids, attention_mask):
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            return outputs.last_hidden_state[:, 0, :]

    return EncoderWrapper(encoder)


def compute_output_dir(model_id: str, out_root: Path, version: str) -> Path:
    """Return directory path as <out_root>/<model_name>/<version>."""
    model_name = model_id.split("/")[-1]
    out_dir = out_root / model_name / version
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _pbtxt_dtype(dtype: torch.dtype) -> str:
    if dtype == torch.int64:
        return "TYPE_INT64"
    if dtype in (torch.float32, torch.float):
        return "TYPE_FP32"
    if dtype == torch.float16:
        return "TYPE_FP16"
    return "TYPE_FP32"


def write_triton_config_pbtxt(
    *,
    model_repo_dir: Path,
    model_name: str,
    max_batch_size: int,
    embedding_dim: int,
    instance_kind: str,
    ) -> Path:
    """Write minimal Triton config.pbtxt for an ONNX encoder."""
    model_dir = model_repo_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    config_path = model_dir / "config.pbtxt"

    pbtxt = DEFAULT_TRITON_CONFIG_PBTXT_TEMPLATE.format(
        model_name=model_name,
        max_batch_size=int(max_batch_size),
        embedding_dim=int(embedding_dim),
        instance_kind=str(instance_kind).upper(),
    )

    config_path.write_text(pbtxt, encoding="utf-8")
    return config_path


def export_encoder_onnx(model_id: str, out_root: Path, version: str = "1") -> tuple[Path, int]:
    """Export encoder to ONNX in Triton-compatible layout."""
    model, tokenizer = load_encoder(model_id)
    wrapper = build_encoder_wrapper(model)
    dummy = tokenizer("hello world", return_tensors="pt")

    out_dir = compute_output_dir(model_id, out_root, version)
    out_path = out_dir / "model.onnx"

    torch.onnx.export(
        wrapper,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(out_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["sentence_embedding"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "sentence_embedding": {0: "batch", 1: "dim"},
        },
        opset_version=17,
    )
    print(f"Saved ONNX to {out_path}")
    embedding_dim = int(getattr(getattr(model, "config", None), "hidden_size", 0) or 0)
    if embedding_dim <= 0:
        embedding_dim = 1024
    return out_path, embedding_dim


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a Hugging Face encoder model to ONNX for Triton."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        required=True,
        help="Hugging Face model id (e.g. intfloat/multilingual-e5-large).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("app/triton"),
        help="Root of Triton model-repository (default: app/triton).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="1",
        help="Triton model version (subdirectory name, default: 1).",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=4,
        help="Triton max_batch_size (default: 4).",
    )
    parser.add_argument(
        "--instance-kind",
        type=str,
        choices=["cpu", "gpu"],
        default="cpu",
        help="Triton instance kind to use in config.pbtxt (default: cpu).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    onnx_path, embedding_dim = export_encoder_onnx(
        args.model_id, args.output_root, version=args.version
    )
    model_name = args.model_id.split("/")[-1]
    cfg_path = write_triton_config_pbtxt(
        model_repo_dir=args.output_root,
        model_name=model_name,
        max_batch_size=int(args.max_batch_size),
        embedding_dim=int(embedding_dim),
        instance_kind=str(args.instance_kind),
    )
    print(f"Wrote Triton config to {cfg_path}")
    print(f"Model repo directory: {onnx_path.parent.parent}")


if __name__ == "__main__":
    main()
