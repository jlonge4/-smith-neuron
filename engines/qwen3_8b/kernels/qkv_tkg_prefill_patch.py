"""Vendored-and-patched copy of _qkv_projection_H_column_tiled from nkilib qkv_tkg.

Bug in nkilib (qkv_tkg.py lines 1565-1567): the formula for extra_space_needed
multiplies ALL tensor dims including the partition dim (shape[0] = BxS):

    extra_space_needed = sizeinbytes(dtype) * product(qkv_out_sb.shape)   # WRONG

But SbufManager.alloc_stack advances the stack pointer by shape[1]*sizeof only
(per-partition address space), not by product(shape)*sizeof.  For S_tkg=1 (decode,
BxS=1) this is coincidentally correct.  For S_tkg=64 (prefill, BxS=64) it overcounts
by 64x, making remaining_space negative and triggering a false assertion.

Fix: exclude the partition dim from extra_space_needed:

    extra_space_needed = sizeinbytes(dtype) * product(qkv_out_sb.shape[1:])  # CORRECT

This module exports `make_patched_qkv_projection_H_column_tiled(qkv_tkg_mod)` which
returns a drop-in replacement with the fix applied.  Call it inside the prefill context
manager so decode traces are unaffected.
"""

import nki.isa as nisa
import nki.language as nl


def make_patched_qkv_projection_H_column_tiled(qkv_tkg_mod):
    """Return a fixed _qkv_projection_H_column_tiled that uses shape[1:] for SBUF reservation.

    Captures module-level constants and helpers from qkv_tkg_mod at call time so the
    vendored function behaves identically to the original except for the formula fix.
    """
    # Capture module globals once so the closure is self-contained.
    sizeinbytes = qkv_tkg_mod.sizeinbytes
    div_ceil = qkv_tkg_mod.div_ceil
    H_BLOCK_SIZE = qkv_tkg_mod.H_BLOCK_SIZE
    NUM_TILES_PER_H_BLOCK = qkv_tkg_mod.NUM_TILES_PER_H_BLOCK
    TiledRange = qkv_tkg_mod.TiledRange
    kernel_assert = qkv_tkg_mod.kernel_assert
    F_MAX = qkv_tkg_mod.F_MAX
    NUM_PSUM_BANKS = qkv_tkg_mod.NUM_PSUM_BANKS
    _QKV_P2 = qkv_tkg_mod._QKV_P2
    _QKV_DGE_MODE = getattr(qkv_tkg_mod, "_QKV_DGE_MODE", None)
    _QKV_PRIORITY = getattr(qkv_tkg_mod, "_QKV_PRIORITY", None)
    _QKV_SWDGE = qkv_tkg_mod._QKV_SWDGE
    _QKV_STATIC = qkv_tkg_mod._QKV_STATIC
    _DGE_MODE_NONE = qkv_tkg_mod._DGE_MODE_NONE

    def _patched_qkv_projection_H_column_tiled(
        hidden_sb,
        qkv_w_hbm,
        qkv_out_sb,
        cfg,
        i_block_idx,
        sbm,
        has_preapplied_bias=False,
        rms_recip_sb=None,
    ):
        """Fixed copy: extra_space_needed uses shape[1:] (per-partition address space only)."""
        _, _, I = qkv_w_hbm.shape
        output_dtype = hidden_sb.dtype
        weight_dtype = qkv_w_hbm.dtype

        sbm.open_scope(name=f"qkv_projection_block_{i_block_idx}")

        # FIX: use shape[1:] to exclude partition dim.
        # nkilib bug (qkv_tkg.py:1565-1567): original uses product(all_dims)*sizeof, but
        # SbufManager.alloc_stack charges only shape[1:]*sizeof (per-partition address space).
        # For BxS=1 (decode) the values happen to be equal; for BxS=64 (prefill) the original
        # overcounts by 64x, yielding false num_w_blocks=0 and triggering the assertion.
        extra_space_needed = sizeinbytes(output_dtype)
        for i in range(1, len(qkv_out_sb.shape)):  # start at 1 to skip partition dim
            extra_space_needed *= qkv_out_sb.shape[i]

        remaining_space = sbm.get_free_space() - extra_space_needed
        size_of_qkv_w_block = I * NUM_TILES_PER_H_BLOCK * sizeinbytes(weight_dtype)
        num_available_w_blocks = remaining_space // size_of_qkv_w_block
        num_H_blocks = div_ceil(cfg.H_shard, H_BLOCK_SIZE)
        num_w_blocks = min(num_H_blocks, num_available_w_blocks)
        if sbm.is_auto_alloc():
            num_w_blocks = max(1, num_w_blocks)
        kernel_assert(num_w_blocks > 0, f"Not enough SBUF space for qkv projection weight")

        # Allocate weight tiles.
        qkv_w_sb = sbm.alloc_stack(
            (cfg.H0, num_w_blocks, NUM_TILES_PER_H_BLOCK, I),
            name=f"{sbm.get_name_prefix()}qkv_w_sb_block_{i_block_idx}",
            dtype=weight_dtype,
            buffer=nl.sbuf,
        )

        # Allocate PSUM tiles - one per I tile in this I-block.
        n_psum = div_ceil(I, cfg.i_tile_size)
        result_psum = []
        prefix = sbm.get_name_prefix()
        for psum_idx in range(n_psum):
            psum_tensor = nl.ndarray(
                (128, cfg.i_tile_size),
                dtype=nl.float32,
                name=f"{sbm.get_name_prefix()}{prefix}batch_result_psum_{i_block_idx}_{psum_idx}",
                buffer=nl.psum,
                address=None
                if sbm.is_auto_alloc()
                else (0, (psum_idx % NUM_PSUM_BANKS) * (F_MAX * sizeinbytes(nl.float32))),
            )
            result_psum.append(psum_tensor)

        # Process all H blocks with array tiling.
        for h_block in TiledRange(cfg.H1_shard, NUM_TILES_PER_H_BLOCK):
            is_remainder = h_block.size < NUM_TILES_PER_H_BLOCK
            hidden_block = hidden_sb.slice(dim=2, start=h_block.start_offset, end=h_block.end_offset)
            qkv_w_block = qkv_w_hbm.slice(dim=1, start=h_block.start_offset, end=h_block.end_offset)

            array_tiling_dim = cfg.remainder_array_tiling_dim if is_remainder else cfg.array_tiling_dim
            array_tiling_factor = cfg.remainder_array_tiling_factor if is_remainder else cfg.array_tiling_factor
            array_tiled_H1 = cfg.remainder_array_tiled_H1 if is_remainder else cfg.array_tiled_H1

            w_block_slot = h_block.index % num_w_blocks
            qkv_w_sb_block = qkv_w_sb.select(dim=1, index=w_block_slot).slice(
                dim=1, start=0, end=h_block.size
            )
            if _QKV_P2:
                nisa.dma_copy(qkv_w_sb_block, qkv_w_block, dge_mode=_QKV_DGE_MODE, priority=_QKV_PRIORITY)
            elif _QKV_SWDGE:
                nisa.dma_copy(qkv_w_sb_block, qkv_w_block, dge_mode=nisa.dge_mode.swdge)
            elif _QKV_STATIC:
                nisa.dma_copy(qkv_w_sb_block, qkv_w_block, dge_mode=_DGE_MODE_NONE)
            else:
                nisa.dma_copy(qkv_w_sb_block, qkv_w_block)

            for h1_tile in range(array_tiled_H1):
                array_tile_offset = array_tiling_factor * h1_tile
                for factor in range(array_tiling_factor):
                    h1_tile_idx = array_tile_offset + factor
                    hidden_tile = hidden_block.select(dim=2, index=h1_tile_idx)

                    for i_tile in TiledRange(I, cfg.i_tile_size):
                        qkv_w_sb_tile = qkv_w_sb_block.select(dim=1, index=h1_tile_idx).slice(
                            dim=1, start=i_tile.start_offset, end=i_tile.end_offset
                        )
                        psum_row_start = array_tiling_dim * factor
                        result_slice = result_psum[i_tile.index][
                            psum_row_start : psum_row_start + cfg.BxS, 0 : i_tile.size
                        ]
                        nisa.nc_matmul(
                            result_slice,
                            hidden_tile,
                            qkv_w_sb_tile,
                            tile_position=(0, array_tiling_dim * factor),
                            tile_size=(cfg.H0, array_tiling_dim),
                        )

        # Accumulate: reduce array-tiled PSUM partitions.
        _i_array_tiling_factor = cfg.array_tiling_factor
        _i_array_tiling_dim = cfg.array_tiling_dim
        has_only_remainder_H_block = cfg.H_shard < H_BLOCK_SIZE
        if has_only_remainder_H_block:
            _i_array_tiling_factor = cfg.remainder_array_tiling_factor
            _i_array_tiling_dim = cfg.remainder_array_tiling_dim

        for i_tile in TiledRange(I, cfg.i_tile_size):
            for factor in range(_i_array_tiling_factor):
                result_psum_slice_start = _i_array_tiling_dim * factor
                nisa.tensor_tensor(
                    qkv_out_sb[0 : cfg.BxS, i_tile.start_offset : i_tile.end_offset],
                    qkv_out_sb[0 : cfg.BxS, i_tile.start_offset : i_tile.end_offset],
                    result_psum[i_tile.index][
                        result_psum_slice_start : result_psum_slice_start + cfg.BxS, 0 : i_tile.size
                    ],
                    op=nl.add,
                )

        # FlashNorm Opt 2: apply deferred per-token 1/RMS scale once after full reduction.
        if rms_recip_sb is not None:
            for i_tile in TiledRange(I, cfg.i_tile_size):
                out_slice = qkv_out_sb[0 : cfg.BxS, i_tile.start_offset : i_tile.end_offset]
                nisa.tensor_scalar(
                    out_slice,
                    out_slice,
                    op0=nl.multiply,
                    operand0=rms_recip_sb,
                )

        sbm.close_scope()
        return qkv_out_sb

    return _patched_qkv_projection_H_column_tiled
