"""Profile attribution for the device engine (engines/qwen3_8b/device.py).

The decode kernels come from nkilib, so instructions carry nkilib source locations, not
``<node>::`` names. Each nkilib source file maps to one step-graph node. Verified on the
production 1-layer `layers` NEFF profile (trn2, 2026-12-10): the bytes read per file equal the
node's Q (qkv 50.3 MB, attn 8.4 MB, o_proj 33.6 MB, gate_up 201.3 MB, down 100.7 MB).

Files that read no HBM (rmsnorm, rope, masks, the KV slot write in attention_block_tkg.py,
step.py glue) are left out; they read no HBM, so the bytes check is unaffected.

Use it with a profile of a 1-layer build: a 36-layer profile has no layer index per row.
"""

LAYER0 = {
    "qkv_tkg.py": "l0.qkv",
    "attention_tkg.py": "l0.attn",
    "output_projection_tkg.py": "l0.o_proj",
    "mlp_tkg_gate_up_projection.py": "l0.gate_up",
    "mlp_tkg_down_projection.py": "l0.down",
}
