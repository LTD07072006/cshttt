"""Export Branch C (CausalCircleMatch-D16 INT8 + LUT-8bit) to pure C99 header weights_int8.h.

Read-only with respect to all existing checkpoints and results.
Outputs: d:/cshttt/CircleMatch/c_edge/weights_int8.h
"""

from __future__ import annotations

import math
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(r"d:\cshttt\CircleMatch")
CKPT_PATH = ROOT / "checkpoints" / "int8_export" / "gsc_v2" / "CausalCircleMatch_D16_branchC_INT8_LUT8.pt"
OUT_HEADER = ROOT / "c_edge" / "weights_int8.h"


def quantize_per_channel_sym(w: torch.Tensor, qmax: int = 127) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to scenario_t_quantization.fake_quant_per_channel_sym."""
    reduce_dims = tuple(range(1, w.ndim))
    max_abs = w.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-8)
    scale = max_abs / float(qmax)
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale.reshape(-1).float()


def fmt_int8_array(name: str, t: torch.Tensor) -> str:
    flat = t.reshape(-1).tolist()
    lines = [f"static const int8_t {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), 16):
        chunk = ", ".join(f"{int(v):4d}" for v in flat[i:i + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def fmt_float_array(name: str, t: torch.Tensor) -> str:
    flat = t.reshape(-1).tolist()
    lines = [f"static const float {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), 6):
        chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i:i + 6])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def main() -> None:
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["quantized_state_dict"]

    blocks_out: list[str] = []
    blocks_out.append("/* Auto-generated from CausalCircleMatch_D16_branchC_INT8_LUT8.pt */")
    blocks_out.append("/* Pure C99 INT8 weights + per-channel scales + Real Sin/Cos LUT-8bit */")
    blocks_out.append("#ifndef CIRCLEMATCH_WEIGHTS_INT8_H")
    blocks_out.append("#define CIRCLEMATCH_WEIGHTS_INT8_H")
    blocks_out.append("")
    blocks_out.append("#include <stdint.h>")
    blocks_out.append("")
    blocks_out.append("#define CM_NUM_CLASSES 12")
    blocks_out.append("#define CM_N_MELS 32")
    blocks_out.append("#define CM_FRAMES 101")
    blocks_out.append("#define CM_FE_CH 8")
    blocks_out.append("#define CM_WIDTH 16")
    blocks_out.append("#define CM_HALF 8")
    blocks_out.append("#define CM_BAND_GROUPS 4")
    blocks_out.append("#define CM_BAND_CH 4")
    blocks_out.append("#define CM_NUM_STATES 5")
    blocks_out.append("#define CM_HARMONICS 2")
    blocks_out.append("#define CM_DESC_DIM 24")
    blocks_out.append("#define CM_LEAKY_SLOPE 0.125f")
    blocks_out.append("#define CM_UPDATE_SCALE 0.5f")
    blocks_out.append("#define CM_PATH_TEMP 0.25f")
    blocks_out.append("#define CM_LOC_TEMP 1.0f")
    blocks_out.append("#define CM_LUT_SCALE (1.0f / 127.0f)")
    blocks_out.append("")

    # Input quant scale
    blocks_out.append(f"static const float CM_IN_QUANT_SCALE = {float(sd['in_quant.scale'].item()):.8e}f;")
    blocks_out.append(f"static const float CM_EMBED_QUANT_SCALE = {float(sd['embed_quant.scale'].item()):.8e}f;")
    logit_scale_exp = min(math.exp(float(sd["logit_scale"].item())), 100.0)
    blocks_out.append(f"static const float CM_LOGIT_SCALE = {logit_scale_exp:.8e}f;")
    blocks_out.append("")

    # Conv & Linear layers to quantize per-channel
    layers = [
        ("FE_CONV", "fe_conv.conv.weight", "fe_conv.conv.bias", "fe_conv.conv.act_quant.scale"),
        ("EXP_DW", "exp_dw.conv.weight", "exp_dw.conv.bias", "exp_dw.conv.act_quant.scale"),
        ("EXP_PW", "exp_pw.weight", "exp_pw.bias", "exp_pw.act_quant.scale"),
        ("BAND_PROJ", "band_projection.0.weight", "band_projection.0.bias", "band_projection.0.act_quant.scale"),
        ("LATENT_PROJ", "latent_projection.0.weight", "latent_projection.0.bias", "latent_projection.0.act_quant.scale"),
        ("BLK0_P_DW", "blocks.0.predict.depthwise.conv.weight", "blocks.0.predict.depthwise.conv.bias", "blocks.0.predict.depthwise.conv.act_quant.scale"),
        ("BLK0_P_PW", "blocks.0.predict.pointwise.weight", "blocks.0.predict.pointwise.bias", "blocks.0.predict.pointwise.act_quant.scale"),
        ("BLK0_U_DW", "blocks.0.update.depthwise.conv.weight", "blocks.0.update.depthwise.conv.bias", "blocks.0.update.depthwise.conv.act_quant.scale"),
        ("BLK0_U_PW", "blocks.0.update.pointwise.weight", "blocks.0.update.pointwise.bias", "blocks.0.update.pointwise.act_quant.scale"),
        ("BLK1_P_DW", "blocks.1.predict.depthwise.conv.weight", "blocks.1.predict.depthwise.conv.bias", "blocks.1.predict.depthwise.conv.act_quant.scale"),
        ("BLK1_P_PW", "blocks.1.predict.pointwise.weight", "blocks.1.predict.pointwise.bias", "blocks.1.predict.pointwise.act_quant.scale"),
        ("BLK1_U_DW", "blocks.1.update.depthwise.conv.weight", "blocks.1.update.depthwise.conv.bias", "blocks.1.update.depthwise.conv.act_quant.scale"),
        ("BLK1_U_PW", "blocks.1.update.pointwise.weight", "blocks.1.update.pointwise.bias", "blocks.1.update.pointwise.act_quant.scale"),
    ]

    total_int8_bytes = 0
    for prefix, wk, bk, ak in layers:
        wq, ws = quantize_per_channel_sym(sd[wk])
        total_int8_bytes += wq.numel()
        blocks_out.append(fmt_int8_array(f"CM_{prefix}_W", wq))
        blocks_out.append(fmt_float_array(f"CM_{prefix}_W_SCALE", ws))
        blocks_out.append(fmt_float_array(f"CM_{prefix}_B", sd[bk].float()))
        blocks_out.append(f"static const float CM_{prefix}_ACT_SCALE = {float(sd[ak].item()):.8e}f;")
        blocks_out.append("")

    blocks_out.append(f"static const float CM_BLK0_OUT_SCALE = {float(sd['blocks.0.out_quant.scale'].item()):.8e}f;")
    blocks_out.append(f"static const float CM_BLK1_OUT_SCALE = {float(sd['blocks.1.out_quant.scale'].item()):.8e}f;")
    blocks_out.append("")

    # Fold state_norm (BatchNorm1d) into affine: y = a * x + b
    sn_w = sd["state_norm.weight"].float()
    sn_b = sd["state_norm.bias"].float()
    sn_m = sd["state_norm.running_mean"].float()
    sn_v = sd["state_norm.running_var"].float()
    sn_a = sn_w / torch.sqrt(sn_v + 1e-5)
    sn_c = sn_b - sn_m * sn_a
    blocks_out.append(fmt_float_array("CM_STATE_NORM_A", sn_a))
    blocks_out.append(fmt_float_array("CM_STATE_NORM_B", sn_c))
    blocks_out.append("")

    # Prototypes: L2-normalized and INT8 quantized with scale = 1/127
    protos = F.normalize(sd["state_prototypes"].float(), p=2.0, dim=-1, eps=1e-6)
    protos_q = torch.clamp(torch.round(protos * 127.0), -127, 127).to(torch.int8)
    total_int8_bytes += protos_q.numel()
    blocks_out.append(fmt_int8_array("CM_PROTOS_Q", protos_q))
    blocks_out.append("")

    # Real Sin/Cos LUT-8bit
    cos_lut = sd["cos_lut_int"].to(torch.int8)
    sin_lut = sd["sin_lut_int"].to(torch.int8)
    blocks_out.append(fmt_int8_array("CM_COS_LUT", cos_lut))
    blocks_out.append(fmt_int8_array("CM_SIN_LUT", sin_lut))
    blocks_out.append("")

    # Phase scorer (QLinear 24 -> 1) + keyword_bias
    ps_q, ps_s = quantize_per_channel_sym(sd["phase_scorer.weight"])
    total_int8_bytes += ps_q.numel()
    blocks_out.append(fmt_int8_array("CM_PHASE_W", ps_q))
    blocks_out.append(f"static const float CM_PHASE_W_SCALE = {float(ps_s.item()):.8e}f;")
    blocks_out.append(f"static const float CM_PHASE_B = {float(sd['phase_scorer.bias'].item()):.8e}f;")
    blocks_out.append(fmt_float_array("CM_KW_BIAS", sd["keyword_bias"].float()))
    blocks_out.append("")
    blocks_out.append("#endif /* CIRCLEMATCH_WEIGHTS_INT8_H */")
    blocks_out.append("")

    OUT_HEADER.parent.mkdir(parents=True, exist_ok=True)
    OUT_HEADER.write_text("\n".join(blocks_out), encoding="utf-8")
    print(f"Exported {OUT_HEADER} successfully!")
    print(f"Total INT8 weight + proto bytes: {total_int8_bytes} (expected 3000)")
    print(f"LUT bytes: {cos_lut.numel() + sin_lut.numel()} (expected 404)")


if __name__ == "__main__":
    main()
