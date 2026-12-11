"""Exact ASTC 128-bit physical block parser, decoder, assembler, and compressibility diagnostics.

Implements the Khronos ASTC 2D specification matching ARM `astc-encoder v5.3.0`:
  - `astcenc_symbolic_physical.cpp`: void-extent, block mode, partition CEM, dual-plane, ISE bounds
  - `astcenc_block_sizes.cpp`: `decode_block_mode_2d`, bilinear weight-grid decimation (`init_decimation_info_2d`)
  - `astcenc_partition_tables.cpp`: procedural `hash52` + `select_partition`
  - `astcenc_integer_sequence.cpp`: BISE (`bits` + `trits` + `quints`) decoding
  - `astcenc_quantization.cpp` & `astcenc_weight_quant_xfer_tables.cpp`: exact unquantization tables
  - `astcenc_color_unquantize.cpp` & `astcenc_decompress_symbolic.cpp`: LDR CEM unpacking & interpolation

Provides:
  1. Bit-level inspection of real `.astc` files produced by `astcenc` (void-extent vs non-const,
     block mode, weight grid dims, weight quant levels, partition count/index, dual-plane, CEMs).
  2. Standalone Python block decompression verified against `astcenc-avx2.exe -dl`.
  3. Block recombination (`assemble_astc_bytes`) for legal 128-bit ASTC candidate selection (M4-C).
  4. Task 2 ASTC compressibility diagnostics (PCA singular values, effective rank, TV, 2D FFT,
     1-line / 2-partition / weight-grid decimation residuals, and real ASTC block error).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .astc_codec import ASTC_BLOCK_BYTES, ASTC_HEADER_BYTES, ASTC_MAGIC, ASTCHeader, parse_astc_header

# --------------------------------------------------------------------------------------
# 1. Exact ARM astcenc v5.3.0 Spec Lookup Tables
# --------------------------------------------------------------------------------------

CEM_NAMES = {
    0: "LDR_LUM_DIRECT",
    1: "LDR_LUM_DELTA",
    2: "HDR_LUM_LARGE",
    3: "HDR_LUM_SMALL",
    4: "LDR_LA_DIRECT",
    5: "LDR_LA_DELTA",
    6: "LDR_RGB_SCALE",
    7: "HDR_RGB_SCALE",
    8: "LDR_RGB_DIRECT",
    9: "LDR_RGB_DELTA",
    10: "LDR_RGB_SCALE_A",
    11: "HDR_RGB_DIRECT",
    12: "LDR_RGBA_DIRECT",
    13: "LDR_RGBA_DELTA",
    14: "HDR_RGB_LDR_A",
    15: "HDR_RGBA_DIRECT",
}

QUANT_LEVELS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256)

# (bits, trits, quints) per quant_method 0..20
_BTQ_COUNTS: Tuple[Tuple[int, int, int], ...] = (
    (1, 0, 0),  # 0: QUANT_2
    (0, 1, 0),  # 1: QUANT_3
    (2, 0, 0),  # 2: QUANT_4
    (0, 0, 1),  # 3: QUANT_5
    (1, 1, 0),  # 4: QUANT_6
    (3, 0, 0),  # 5: QUANT_8
    (1, 0, 1),  # 6: QUANT_10
    (2, 1, 0),  # 7: QUANT_12
    (4, 0, 0),  # 8: QUANT_16
    (2, 0, 1),  # 9: QUANT_20
    (3, 1, 0),  # 10: QUANT_24
    (5, 0, 0),  # 11: QUANT_32
    (3, 0, 1),  # 12: QUANT_40
    (4, 1, 0),  # 13: QUANT_48
    (6, 0, 0),  # 14: QUANT_64
    (4, 0, 1),  # 15: QUANT_80
    (5, 1, 0),  # 16: QUANT_96
    (7, 0, 0),  # 17: QUANT_128
    (5, 0, 1),  # 18: QUANT_160
    (6, 1, 0),  # 19: QUANT_192
    (8, 0, 0),  # 20: QUANT_256
)

# (scale, divisor_enc) from astcenc_integer_sequence.cpp:395-415
_ISE_SIZES: Tuple[Tuple[int, int], ...] = (
    (1, 0), (8, 2), (2, 0), (7, 1), (13, 2),
    (3, 0), (10, 1), (18, 2), (4, 0), (13, 1),
    (23, 2), (5, 0), (16, 1), (28, 2), (6, 0),
    (19, 1), (33, 2), (7, 0), (22, 1), (38, 2),
    (8, 0),
)

# Quints and trits unpacking tables (exact copy of astcenc_integer_sequence.cpp)
_QUINTS_OF_INTEGER: Tuple[Tuple[int, int, int], ...] = (
    (0,0,0),(1,0,0),(2,0,0),(3,0,0),(4,0,0),(0,4,0),(4,4,0),(4,4,4),
    (0,1,0),(1,1,0),(2,1,0),(3,1,0),(4,1,0),(1,4,0),(4,4,1),(4,4,4),
    (0,2,0),(1,2,0),(2,2,0),(3,2,0),(4,2,0),(2,4,0),(4,4,2),(4,4,4),
    (0,3,0),(1,3,0),(2,3,0),(3,3,0),(4,3,0),(3,4,0),(4,4,3),(4,4,4),
    (0,0,1),(1,0,1),(2,0,1),(3,0,1),(4,0,1),(0,4,1),(4,0,4),(0,4,4),
    (0,1,1),(1,1,1),(2,1,1),(3,1,1),(4,1,1),(1,4,1),(4,1,4),(1,4,4),
    (0,2,1),(1,2,1),(2,2,1),(3,2,1),(4,2,1),(2,4,1),(4,2,4),(2,4,4),
    (0,3,1),(1,3,1),(2,3,1),(3,3,1),(4,3,1),(3,4,1),(4,3,4),(3,4,4),
    (0,0,2),(1,0,2),(2,0,2),(3,0,2),(4,0,2),(0,4,2),(2,0,4),(3,0,4),
    (0,1,2),(1,1,2),(2,1,2),(3,1,2),(4,1,2),(1,4,2),(2,1,4),(3,1,4),
    (0,2,2),(1,2,2),(2,2,2),(3,2,2),(4,2,2),(2,4,2),(2,2,4),(3,2,4),
    (0,3,2),(1,3,2),(2,3,2),(3,3,2),(4,3,2),(3,4,2),(2,3,4),(3,3,4),
    (0,0,3),(1,0,3),(2,0,3),(3,0,3),(4,0,3),(0,4,3),(0,0,4),(1,0,4),
    (0,1,3),(1,1,3),(2,1,3),(3,1,3),(4,1,3),(1,4,3),(0,1,4),(1,1,4),
    (0,2,3),(1,2,3),(2,2,3),(3,2,3),(4,2,3),(2,4,3),(0,2,4),(1,2,4),
    (0,3,3),(1,3,3),(2,3,3),(3,3,3),(4,3,3),(3,4,3),(0,3,4),(1,3,4),
)

_TRITS_OF_INTEGER: Tuple[Tuple[int, int, int, int, int], ...] = (
    (0,0,0,0,0),(1,0,0,0,0),(2,0,0,0,0),(0,0,2,0,0),(0,1,0,0,0),(1,1,0,0,0),(2,1,0,0,0),(1,0,2,0,0),
    (0,2,0,0,0),(1,2,0,0,0),(2,2,0,0,0),(2,0,2,0,0),(0,2,2,0,0),(1,2,2,0,0),(2,2,2,0,0),(2,0,2,0,0),
    (0,0,1,0,0),(1,0,1,0,0),(2,0,1,0,0),(0,1,2,0,0),(0,1,1,0,0),(1,1,1,0,0),(2,1,1,0,0),(1,1,2,0,0),
    (0,2,1,0,0),(1,2,1,0,0),(2,2,1,0,0),(2,1,2,0,0),(0,0,0,2,2),(1,0,0,2,2),(2,0,0,2,2),(0,0,2,2,2),
    (0,0,0,1,0),(1,0,0,1,0),(2,0,0,1,0),(0,0,2,1,0),(0,1,0,1,0),(1,1,0,1,0),(2,1,0,1,0),(1,0,2,1,0),
    (0,2,0,1,0),(1,2,0,1,0),(2,2,0,1,0),(2,0,2,1,0),(0,2,2,1,0),(1,2,2,1,0),(2,2,2,1,0),(2,0,2,1,0),
    (0,0,1,1,0),(1,0,1,1,0),(2,0,1,1,0),(0,1,2,1,0),(0,1,1,1,0),(1,1,1,1,0),(2,1,1,1,0),(1,1,2,1,0),
    (0,2,1,1,0),(1,2,1,1,0),(2,2,1,1,0),(2,1,2,1,0),(0,1,0,2,2),(1,1,0,2,2),(2,1,0,2,2),(1,0,2,2,2),
    (0,0,0,2,0),(1,0,0,2,0),(2,0,0,2,0),(0,0,2,2,0),(0,1,0,2,0),(1,1,0,2,0),(2,1,0,2,0),(1,0,2,2,0),
    (0,2,0,2,0),(1,2,0,2,0),(2,2,0,2,0),(2,0,2,2,0),(0,2,2,2,0),(1,2,2,2,0),(2,2,2,2,0),(2,0,2,2,0),
    (0,0,1,2,0),(1,0,1,2,0),(2,0,1,2,0),(0,1,2,2,0),(0,1,1,2,0),(1,1,1,2,0),(2,1,1,2,0),(1,1,2,2,0),
    (0,2,1,2,0),(1,2,1,2,0),(2,2,1,2,0),(2,1,2,2,0),(0,2,0,2,2),(1,2,0,2,2),(2,2,0,2,2),(2,0,2,2,2),
    (0,0,0,0,2),(1,0,0,0,2),(2,0,0,0,2),(0,0,2,0,2),(0,1,0,0,2),(1,1,0,0,2),(2,1,0,0,2),(1,0,2,0,2),
    (0,2,0,0,2),(1,2,0,0,2),(2,2,0,0,2),(2,0,2,0,2),(0,2,2,0,2),(1,2,2,0,2),(2,2,2,0,2),(2,0,2,0,2),
    (0,0,1,0,2),(1,0,1,0,2),(2,0,1,0,2),(0,1,2,0,2),(0,1,1,0,2),(1,1,1,0,2),(2,1,1,0,2),(1,1,2,0,2),
    (0,2,1,0,2),(1,2,1,0,2),(2,2,1,0,2),(2,1,2,0,2),(0,2,2,2,2),(1,2,2,2,2),(2,2,2,2,2),(2,0,2,2,2),
    (0,0,0,0,1),(1,0,0,0,1),(2,0,0,0,1),(0,0,2,0,1),(0,1,0,0,1),(1,1,0,0,1),(2,1,0,0,1),(1,0,2,0,1),
    (0,2,0,0,1),(1,2,0,0,1),(2,2,0,0,1),(2,0,2,0,1),(0,2,2,0,1),(1,2,2,0,1),(2,2,2,0,1),(2,0,2,0,1),
    (0,0,1,0,1),(1,0,1,0,1),(2,0,1,0,1),(0,1,2,0,1),(0,1,1,0,1),(1,1,1,0,1),(2,1,1,0,1),(1,1,2,0,1),
    (0,2,1,0,1),(1,2,1,0,1),(2,2,1,0,1),(2,1,2,0,1),(0,0,1,2,2),(1,0,1,2,2),(2,0,1,2,2),(0,1,2,2,2),
    (0,0,0,1,1),(1,0,0,1,1),(2,0,0,1,1),(0,0,2,1,1),(0,1,0,1,1),(1,1,0,1,1),(2,1,0,1,1),(1,0,2,1,1),
    (0,2,0,1,1),(1,2,0,1,1),(2,2,0,1,1),(2,0,2,1,1),(0,2,2,1,1),(1,2,2,1,1),(2,2,2,1,1),(2,0,2,1,1),
    (0,0,1,1,1),(1,0,1,1,1),(2,0,1,1,1),(0,1,2,1,1),(0,1,1,1,1),(1,1,1,1,1),(2,1,1,1,1),(1,1,2,1,1),
    (0,2,1,1,1),(1,2,1,1,1),(2,2,1,1,1),(2,1,2,1,1),(0,1,1,2,2),(1,1,1,2,2),(2,1,1,2,2),(1,1,2,2,2),
    (0,0,0,2,1),(1,0,0,2,1),(2,0,0,2,1),(0,0,2,2,1),(0,1,0,2,1),(1,1,0,2,1),(2,1,0,2,1),(1,0,2,2,1),
    (0,2,0,2,1),(1,2,0,2,1),(2,2,0,2,1),(2,0,2,2,1),(0,2,2,2,1),(1,2,2,2,1),(2,2,2,2,1),(2,0,2,2,1),
    (0,0,1,2,1),(1,0,1,2,1),(2,0,1,2,1),(0,1,2,2,1),(0,1,1,2,1),(1,1,1,2,1),(2,1,1,2,1),(1,1,2,2,1),
    (0,2,1,2,1),(1,2,1,2,1),(2,2,1,2,1),(2,1,2,2,1),(0,2,1,2,2),(1,2,1,2,2),(2,2,1,2,2),(2,1,2,2,2),
    (0,0,0,1,2),(1,0,0,1,2),(2,0,0,1,2),(0,0,2,1,2),(0,1,0,1,2),(1,1,0,1,2),(2,1,0,1,2),(1,0,2,1,2),
    (0,2,0,1,2),(1,2,0,1,2),(2,2,0,1,2),(2,0,2,1,2),(0,2,2,1,2),(1,2,2,1,2),(2,2,2,1,2),(2,0,2,1,2),
    (0,0,1,1,2),(1,0,1,1,2),(2,0,1,1,2),(0,1,2,1,2),(0,1,1,1,2),(1,1,1,1,2),(2,1,1,1,2),(1,1,2,1,2),
    (0,2,1,1,2),(1,2,1,1,2),(2,2,1,1,2),(2,1,2,1,2),(0,2,2,2,2),(1,2,2,2,2),(2,2,2,2,2),(2,1,2,2,2),
)

# Weight unquantize tables (index 0..11 -> QUANT_2..QUANT_32), from astcenc_weight_quant_xfer_tables.cpp
_WEIGHT_UNSCRAMBLE_UNQUANT: Tuple[Tuple[int, ...], ...] = (
    (0, 64),
    (0, 32, 64),
    (0, 21, 43, 64),
    (0, 16, 32, 48, 64),
    (0, 64, 12, 52, 25, 39),
    (0, 9, 18, 27, 37, 46, 55, 64),
    (0, 64, 7, 57, 14, 50, 21, 43, 28, 36),
    (0, 64, 17, 47, 5, 59, 23, 41, 11, 53, 28, 36),
    (0, 4, 8, 12, 17, 21, 25, 29, 35, 39, 43, 47, 52, 56, 60, 64),
    (0, 64, 16, 48, 3, 61, 19, 45, 6, 58, 23, 41, 9, 55, 26, 38, 13, 51, 29, 35),
    (0, 64, 8, 56, 16, 48, 24, 40, 2, 62, 11, 53, 19, 45, 27, 37, 5, 59, 13, 51, 22, 42, 30, 34),
    (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
     34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64),
)

# Color endpoint scrambled pquant -> uquant tables (QUANT_6..QUANT_256 -> quant_method 4..20)
_COLOR_UNQUANT_TABLES: Dict[int, Tuple[int, ...]] = {
    4: (0, 255, 51, 204, 102, 153),
    5: (0, 36, 73, 109, 146, 182, 219, 255),
    6: (0, 255, 28, 227, 56, 199, 84, 171, 113, 142),
    7: (0, 255, 69, 186, 23, 232, 92, 163, 46, 209, 116, 139),
    8: (0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 255),
    9: (0, 255, 67, 188, 13, 242, 80, 175, 27, 228, 94, 161, 40, 215, 107, 148, 54, 201, 121, 134),
    10: (0, 255, 33, 222, 66, 189, 99, 156, 11, 244, 44, 211, 77, 178, 110, 145, 22, 233, 55, 200, 88, 167, 121, 134),
    11: (0, 8, 16, 24, 33, 41, 49, 57, 66, 74, 82, 90, 99, 107, 115, 123,
         132, 140, 148, 156, 165, 173, 181, 189, 198, 206, 214, 222, 231, 239, 247, 255),
    12: (0, 255, 32, 223, 65, 190, 97, 158, 6, 249, 39, 216, 71, 184, 104, 151,
         13, 242, 45, 210, 78, 177, 110, 145, 19, 236, 52, 203, 84, 171, 117, 138,
         26, 229, 58, 197, 91, 164, 123, 132),
    13: (0, 255, 16, 239, 32, 223, 48, 207, 65, 190, 81, 174, 97, 158, 113, 142,
         5, 250, 21, 234, 38, 217, 54, 201, 70, 185, 86, 169, 103, 152, 119, 136,
         11, 244, 27, 228, 43, 212, 59, 196, 76, 179, 92, 163, 108, 147, 124, 131),
    14: (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
         65, 69, 73, 77, 81, 85, 89, 93, 97, 101, 105, 109, 113, 117, 121, 125,
         130, 134, 138, 142, 146, 150, 154, 158, 162, 166, 170, 174, 178, 182, 186, 190,
         195, 199, 203, 207, 211, 215, 219, 223, 227, 231, 235, 239, 243, 247, 251, 255),
    15: (0, 255, 16, 239, 32, 223, 48, 207, 64, 191, 80, 175, 96, 159, 112, 143,
         3, 252, 19, 236, 35, 220, 51, 204, 67, 188, 83, 172, 100, 155, 116, 139,
         6, 249, 22, 233, 38, 217, 54, 201, 71, 184, 87, 168, 103, 152, 119, 136,
         9, 246, 25, 230, 42, 213, 58, 197, 74, 181, 90, 165, 106, 149, 122, 133,
         13, 242, 29, 226, 45, 210, 61, 194, 77, 178, 93, 162, 109, 146, 125, 130),
    16: (0, 255, 8, 247, 16, 239, 24, 231, 32, 223, 40, 215, 48, 207, 56, 199,
         64, 191, 72, 183, 80, 175, 88, 167, 96, 159, 104, 151, 112, 143, 120, 135,
         2, 253, 10, 245, 18, 237, 26, 229, 35, 220, 43, 212, 51, 204, 59, 196,
         67, 188, 75, 180, 83, 172, 91, 164, 99, 156, 107, 148, 115, 140, 123, 132,
         5, 250, 13, 242, 21, 234, 29, 226, 37, 218, 45, 210, 53, 202, 61, 194,
         70, 185, 78, 177, 86, 169, 94, 161, 102, 153, 110, 145, 118, 137, 126, 129),
    17: (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
         32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62,
         64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
         96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126,
         129, 131, 133, 135, 137, 139, 141, 143, 145, 147, 149, 151, 153, 155, 157, 159,
         161, 163, 165, 167, 169, 171, 173, 175, 177, 179, 181, 183, 185, 187, 189, 191,
         193, 195, 197, 199, 201, 203, 205, 207, 209, 211, 213, 215, 217, 219, 221, 223,
         225, 227, 229, 231, 233, 235, 237, 239, 241, 243, 245, 247, 249, 251, 253, 255),
    18: (0, 255, 8, 247, 16, 239, 24, 231, 32, 223, 40, 215, 48, 207, 56, 199,
         64, 191, 72, 183, 80, 175, 88, 167, 96, 159, 104, 151, 112, 143, 120, 135,
         1, 254, 9, 246, 17, 238, 25, 230, 33, 222, 41, 214, 49, 206, 57, 198,
         65, 190, 73, 182, 81, 174, 89, 166, 97, 158, 105, 150, 113, 142, 121, 134,
         3, 252, 11, 244, 19, 236, 27, 228, 35, 220, 43, 212, 51, 204, 59, 196,
         67, 188, 75, 180, 83, 172, 91, 164, 99, 156, 107, 148, 115, 140, 123, 132,
         4, 251, 12, 243, 20, 235, 28, 227, 36, 219, 44, 211, 52, 203, 60, 195,
         68, 187, 76, 179, 84, 171, 92, 163, 100, 155, 108, 147, 116, 139, 124, 131,
         6, 249, 14, 241, 22, 233, 30, 225, 38, 217, 46, 209, 54, 201, 62, 193,
         70, 185, 78, 177, 86, 169, 94, 161, 102, 153, 110, 145, 118, 137, 126, 129),
    19: (0, 255, 4, 251, 8, 247, 12, 243, 16, 239, 20, 235, 24, 231, 28, 227,
         32, 223, 36, 219, 40, 215, 44, 211, 48, 207, 52, 203, 56, 199, 60, 195,
         64, 191, 68, 187, 72, 183, 76, 179, 80, 175, 84, 171, 88, 167, 92, 163,
         96, 159, 100, 155, 104, 151, 108, 147, 112, 143, 116, 139, 120, 135, 124, 131,
         1, 254, 5, 250, 9, 246, 13, 242, 17, 238, 21, 234, 25, 230, 29, 226,
         33, 222, 37, 218, 41, 214, 45, 210, 49, 206, 53, 202, 57, 198, 61, 194,
         65, 190, 69, 186, 73, 182, 77, 178, 81, 174, 85, 170, 89, 166, 93, 162,
         97, 158, 101, 154, 105, 150, 109, 146, 113, 142, 117, 138, 121, 134, 125, 130,
         2, 253, 6, 249, 10, 245, 14, 241, 18, 237, 22, 233, 26, 229, 30, 225,
         34, 221, 38, 217, 42, 213, 46, 209, 50, 205, 54, 201, 58, 197, 62, 193,
         66, 189, 70, 185, 74, 181, 78, 177, 82, 173, 86, 169, 90, 165, 94, 161,
         98, 157, 102, 153, 106, 149, 110, 145, 114, 141, 118, 137, 122, 133, 126, 129),
    20: tuple(range(256)),
}


def _build_quant_mode_table() -> List[List[int]]:
    """Build exact `quant_mode_table[integer_pairs][bits]` matching ASTC spec (Section C.2.15)."""
    table: List[List[int]] = [[-1] * 128 for _ in range(10)]
    for pairs in range(1, 10):
        cnt = pairs * 2
        for bits in range(128):
            best = -1
            for q in range(4, 21):
                if get_ise_sequence_bitcount(cnt, q) <= bits:
                    best = q
            table[pairs][bits] = best
    return table


_BITREV8 = tuple(int(f"{i:08b}"[::-1], 2) for i in range(256))


def get_ise_sequence_bitcount(character_count: int, quant_level: int) -> int:
    if quant_level < 0 or quant_level >= len(_ISE_SIZES):
        return 1024
    scale, div_enc = _ISE_SIZES[quant_level]
    divisor = (div_enc << 1) + 1
    return (scale * character_count + divisor - 1) // divisor


_QUANT_MODE_TABLE = _build_quant_mode_table()


def _read_bits(buf: bytes, bitcount: int, bitoffset: int) -> int:
    if bitcount == 0:
        return 0
    byte_idx = bitoffset >> 3
    off = bitoffset & 7
    val = buf[byte_idx]
    if byte_idx + 1 < len(buf):
        val |= buf[byte_idx + 1] << 8
    if byte_idx + 2 < len(buf) and bitcount + off > 16:
        val |= buf[byte_idx + 2] << 16
    return (val >> off) & ((1 << bitcount) - 1)


def decode_ise(quant_level: int, count: int, data: bytes, bit_offset: int) -> List[int]:
    """Exact Python implementation of ARM `astcenc_integer_sequence.cpp:decode_ise`."""
    bits, trits, quints = _BTQ_COUNTS[quant_level]
    results = [0] * max(count + 4, 68)
    tq_blocks = [0] * 24

    lcounter = 0
    hcounter = 0
    tbits = (2, 2, 1, 2, 1)
    tshift = (0, 2, 4, 5, 7)
    qbits = (3, 2, 2)
    qshift = (0, 3, 5)

    for i in range(count):
        results[i] = _read_bits(data, bits, bit_offset)
        bit_offset += bits
        if trits:
            tdata = _read_bits(data, tbits[lcounter], bit_offset)
            bit_offset += tbits[lcounter]
            tq_blocks[hcounter] |= tdata << tshift[lcounter]
            if lcounter == 4:
                hcounter += 1
                lcounter = 0
            else:
                lcounter += 1
        elif quints:
            tdata = _read_bits(data, qbits[lcounter], bit_offset)
            bit_offset += qbits[lcounter]
            tq_blocks[hcounter] |= tdata << qshift[lcounter]
            if lcounter == 2:
                hcounter += 1
                lcounter = 0
            else:
                lcounter += 1

    if trits:
        nblk = (count + 4) // 5
        for i in range(nblk):
            tup = _TRITS_OF_INTEGER[tq_blocks[i] & 0xFF]
            for j in range(5):
                results[5 * i + j] |= tup[j] << bits
    elif quints:
        nblk = (count + 2) // 3
        for i in range(nblk):
            tup = _QUINTS_OF_INTEGER[tq_blocks[i] & 0x7F]
            for j in range(3):
                results[3 * i + j] |= tup[j] << bits
    return results[:count]


def decode_block_mode_2d(block_mode: int) -> Optional[Dict[str, Any]]:
    """Decode ASTC 11-bit 2D block mode (`astcenc_block_sizes.cpp:36-137`)."""
    base_qm = (block_mode >> 4) & 1
    h = (block_mode >> 9) & 1
    d = (block_mode >> 10) & 1
    a = (block_mode >> 5) & 0x3

    xw = 0
    yw = 0
    if (block_mode & 3) != 0:
        base_qm |= (block_mode & 3) << 1
        b = (block_mode >> 7) & 3
        sel = (block_mode >> 2) & 3
        if sel == 0:
            xw, yw = b + 4, a + 2
        elif sel == 1:
            xw, yw = b + 8, a + 2
        elif sel == 2:
            xw, yw = a + 2, b + 8
        else:
            b &= 1
            if block_mode & 0x100:
                xw, yw = b + 2, a + 2
            else:
                xw, yw = a + 2, b + 6
    else:
        base_qm |= ((block_mode >> 2) & 3) << 1
        if ((block_mode >> 2) & 3) == 0:
            return None
        b = (block_mode >> 9) & 3
        sel = (block_mode >> 7) & 3
        if sel == 0:
            xw, yw = 12, a + 2
        elif sel == 1:
            xw, yw = a + 2, 12
        elif sel == 2:
            xw, yw = a + 6, b + 6
            d = 0
            h = 0
        else:
            sub = (block_mode >> 5) & 3
            if sub == 0:
                xw, yw = 6, 10
            elif sub == 1:
                xw, yw = 10, 6
            else:
                return None

    qm = (base_qm - 2) + 6 * h
    if qm < 0 or qm >= len(_WEIGHT_UNSCRAMBLE_UNQUANT):
        return None
    is_dual_plane = d != 0
    weight_count = xw * yw * (2 if is_dual_plane else 1)
    weight_bits = get_ise_sequence_bitcount(weight_count, qm)
    if weight_count > 64 or weight_bits < 24 or weight_bits > 96:
        return None
    return {
        "x_weights": int(xw),
        "y_weights": int(yw),
        "is_dual_plane": bool(is_dual_plane),
        "weight_quant_method": int(qm),
        "weight_quant_levels": int(QUANT_LEVELS[qm]),
        "weight_count": int(xw * yw),
        "weight_bits": int(weight_bits),
    }


def _hash52(inp: int) -> int:
    inp &= 0xFFFFFFFF
    inp ^= inp >> 15
    inp = (inp * 0xEEDE0891) & 0xFFFFFFFF
    inp ^= inp >> 5
    inp = (inp + ((inp << 16) & 0xFFFFFFFF)) & 0xFFFFFFFF
    inp ^= inp >> 7
    inp ^= inp >> 3
    inp = (inp ^ (inp << 6)) & 0xFFFFFFFF
    inp ^= inp >> 17
    return inp


def select_partition_2d(
    seed: int,
    x: int,
    y: int,
    partition_count: int,
    small_block: bool,
) -> int:
    """Exact procedural partition hash (`astcenc_partition_tables.cpp:124-224`)."""
    if partition_count <= 1:
        return 0
    if small_block:
        x <<= 1
        y <<= 1
    seed = seed + (partition_count - 1) * 1024
    rnum = _hash52(seed)
    s = [
        (rnum >> 0) & 0xF, (rnum >> 4) & 0xF, (rnum >> 8) & 0xF, (rnum >> 12) & 0xF,
        (rnum >> 16) & 0xF, (rnum >> 20) & 0xF, (rnum >> 24) & 0xF, (rnum >> 28) & 0xF,
    ]
    s = [v * v for v in s]
    sh1 = (4 if (seed & 2) else 5) if (seed & 1) else (6 if partition_count == 3 else 5)
    sh2 = (6 if partition_count == 3 else 5) if (seed & 1) else (4 if (seed & 2) else 5)
    s = [
        s[0] >> sh1, s[1] >> sh2, s[2] >> sh1, s[3] >> sh2,
        s[4] >> sh1, s[5] >> sh2, s[6] >> sh1, s[7] >> sh2,
    ]
    a = (s[0] * x + s[1] * y + (rnum >> 14)) & 0x3F
    b = (s[2] * x + s[3] * y + (rnum >> 10)) & 0x3F
    c = (s[4] * x + s[5] * y + (rnum >> 6)) & 0x3F if partition_count > 2 else 0
    d = (s[6] * x + s[7] * y + (rnum >> 2)) & 0x3F if partition_count > 3 else 0
    if a >= b and a >= c and a >= d:
        return 0
    if b >= c and b >= d:
        return 1
    if c >= d:
        return 2
    return 3


_PARTITION_CACHE: Dict[Tuple[int, int, int, int], np.ndarray] = {}


def get_partition_map_2d(bx: int, by: int, partition_count: int, partition_index: int) -> np.ndarray:
    """Return `[by, bx]` uint8 partition ID map."""
    key = (int(bx), int(by), int(partition_count), int(partition_index))
    cached = _PARTITION_CACHE.get(key)
    if cached is not None:
        return cached
    if partition_count <= 1:
        arr = np.zeros((by, bx), dtype=np.uint8)
        _PARTITION_CACHE[key] = arr
        return arr
    small = (bx * by) < 32
    arr = np.empty((by, bx), dtype=np.uint8)
    for y in range(by):
        for x in range(bx):
            arr[y, x] = select_partition_2d(partition_index, x, y, partition_count, small)
    _PARTITION_CACHE[key] = arr
    return arr


_DECIMATION_CACHE: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def get_decimation_table_2d(
    bx: int, by: int, xw: int, yw: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact ASTC weight bilinear infill indices & integer weights (`astcenc_block_sizes.cpp:279-325`)."""
    key = (int(bx), int(by), int(xw), int(yw))
    cached = _DECIMATION_CACHE.get(key)
    if cached is not None:
        return cached
    n_tex = bx * by
    idx_arr = np.zeros((n_tex, 4), dtype=np.int32)
    wt_arr = np.zeros((n_tex, 4), dtype=np.int32)
    cnt_arr = np.zeros(n_tex, dtype=np.int32)
    sx = (1024 + bx // 2) // max(1, bx - 1) if bx > 1 else 0
    sy = (1024 + by // 2) // max(1, by - 1) if by > 1 else 0

    for y in range(by):
        for x in range(bx):
            tix = y * bx + x
            x_w = (sx * x * (xw - 1) + 32) >> 6
            y_w = (sy * y * (yw - 1) + 32) >> 6
            xf = x_w & 0xF
            yf = y_w & 0xF
            xi = x_w >> 4
            yi = y_w >> 4
            q0 = xi + yi * xw
            q = (q0, q0 + 1, q0 + xw, q0 + xw + 1)
            prod = xf * yf
            w3 = (prod + 8) >> 4
            w1 = xf - w3
            w2 = yf - w3
            w0 = 16 - xf - yf + w3
            ws = (w0, w1, w2, w3)
            k = 0
            for i in range(4):
                if ws[i] != 0:
                    idx_arr[tix, k] = q[i]
                    wt_arr[tix, k] = ws[i]
                    k += 1
            cnt_arr[tix] = k

    res = (idx_arr, wt_arr, cnt_arr)
    _DECIMATION_CACHE[key] = res
    return res


def _bit_transfer_signed(a: int, b: int) -> Tuple[int, int]:
    """`astcenc_vecmathlib_common_4.h:350-358`: updates `(a, b)` in place."""
    b_new = (b >> 1) | (a & 0x80)
    a_new = (a >> 1) & 0x3F
    if a_new & 0x20:
        a_new -= 0x40
    return a_new, b_new


def _uncontract(rgba: List[int]) -> List[int]:
    r, g, b, a = rgba
    return [(r + b) >> 1, (g + b) >> 1, b, a]


def unpack_ldr_endpoints(cem: int, v: Sequence[int]) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Decode LDR color endpoint pair `(ep0_u8, ep1_u8)` for CEMs 0..13."""
    if cem == 0:
        ep0 = [v[0], v[0], v[0], 255]
        ep1 = [v[1], v[1], v[1], 255]
    elif cem == 1:
        l0 = (v[0] >> 2) | (v[1] & 0xC0)
        l1 = min(255, l0 + (v[1] & 0x3F))
        ep0 = [l0, l0, l0, 255]
        ep1 = [l1, l1, l1, 255]
    elif cem == 4:
        ep0 = [v[0], v[0], v[0], v[2]]
        ep1 = [v[1], v[1], v[1], v[3]]
    elif cem == 5:
        l0 = v[0] | ((v[1] & 0x80) << 1)
        a0 = v[2] | ((v[3] & 0x80) << 1)
        l1 = v[1] & 0x7F
        a1 = v[3] & 0x7F
        if l1 & 0x40:
            l1 -= 0x80
        if a1 & 0x40:
            a1 -= 0x80
        l0 >>= 1
        l1 >>= 1
        a0 >>= 1
        a1 >>= 1
        l1 = max(0, min(255, l0 + l1))
        a1 = max(0, min(255, a0 + a1))
        ep0 = [l0, l0, l0, a0]
        ep1 = [l1, l1, l1, a1]
    elif cem == 6:
        sc = v[3]
        ep1 = [v[0], v[1], v[2], 255]
        ep0 = [(v[0] * sc) >> 8, (v[1] * sc) >> 8, (v[2] * sc) >> 8, 255]
    elif cem == 8:
        in0 = [v[0], v[2], v[4], 255]
        in1 = [v[1], v[3], v[5], 255]
        if (in0[0] + in0[1] + in0[2]) > (in1[0] + in1[1] + in1[2]):
            in0 = _uncontract(in0)
            in1 = _uncontract(in1)
            in0, in1 = in1, in0
        in0[3] = 255
        in1[3] = 255
        ep0, ep1 = in0, in1
    elif cem == 9:
        in0 = [v[0], v[2], v[4], 0]
        in1 = [v[1], v[3], v[5], 0]
        for k in range(3):
            in1[k], in0[k] = _bit_transfer_signed(in1[k], in0[k])
        rgb_sum = in1[0] + in1[1] + in1[2]
        in1 = [in1[k] + in0[k] for k in range(4)]
        if rgb_sum < 0:
            in0 = _uncontract(in0)
            in1 = _uncontract(in1)
            in0, in1 = in1, in0
        ep0 = [max(0, min(255, x)) for x in in0[:3]] + [255]
        ep1 = [max(0, min(255, x)) for x in in1[:3]] + [255]
    elif cem == 10:
        sc = v[3]
        ep1 = [v[0], v[1], v[2], v[5]]
        ep0 = [(v[0] * sc) >> 8, (v[1] * sc) >> 8, (v[2] * sc) >> 8, v[4]]
    elif cem == 12:
        in0 = [v[0], v[2], v[4], v[6]]
        in1 = [v[1], v[3], v[5], v[7]]
        if (in0[0] + in0[1] + in0[2]) > (in1[0] + in1[1] + in1[2]):
            in0 = _uncontract(in0)
            in1 = _uncontract(in1)
            in0, in1 = in1, in0
        ep0, ep1 = in0, in1
    elif cem == 13:
        in0 = [v[0], v[2], v[4], v[6]]
        in1 = [v[1], v[3], v[5], v[7]]
        for k in range(4):
            in1[k], in0[k] = _bit_transfer_signed(in1[k], in0[k])
        rgb_sum = in1[0] + in1[1] + in1[2]
        in1 = [in1[k] + in0[k] for k in range(4)]
        if rgb_sum < 0:
            in0 = _uncontract(in0)
            in1 = _uncontract(in1)
            in0, in1 = in1, in0
        ep0 = [max(0, min(255, x)) for x in in0]
        ep1 = [max(0, min(255, x)) for x in in1]
    else:
        # Fallback for HDR CEMs if ever encountered in LDR mode
        ep0 = [255, 0, 255, 255]
        ep1 = [255, 0, 255, 255]

    return (ep0[0], ep0[1], ep0[2], ep0[3]), (ep1[0], ep1[1], ep1[2], ep1[3])


@dataclass
class DecodedASTCBlockInfo:
    bx: int
    by: int
    block_x_idx: int
    block_y_idx: int
    is_error: bool
    is_void_extent: bool
    is_fp16_void_extent: bool
    block_mode: int
    partition_count: int
    partition_index: int
    is_dual_plane: bool
    plane2_component: int
    x_weights: int
    y_weights: int
    weight_quant_levels: int
    color_quant_levels: int
    cem_list: List[int]
    endpoints_u8: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]
    weights_p1_grid: Optional[np.ndarray] = None
    weights_p2_grid: Optional[np.ndarray] = None
    partition_map: Optional[np.ndarray] = None
    decoded_rgba_u8: Optional[np.ndarray] = None

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "bx": self.bx,
            "by": self.by,
            "block_x_idx": self.block_x_idx,
            "block_y_idx": self.block_y_idx,
            "is_error": self.is_error,
            "is_void_extent": self.is_void_extent,
            "block_mode": self.block_mode,
            "partition_count": self.partition_count,
            "partition_index": self.partition_index,
            "is_dual_plane": self.is_dual_plane,
            "plane2_component": self.plane2_component,
            "x_weights": self.x_weights,
            "y_weights": self.y_weights,
            "weight_quant_levels": self.weight_quant_levels,
            "color_quant_levels": self.color_quant_levels,
            "cem_list": list(self.cem_list),
            "cem_names": [CEM_NAMES.get(c, f"CEM_{c}") for c in self.cem_list],
            "endpoints_u8": [
                {"ep0": list(p0), "ep1": list(p1)} for (p0, p1) in self.endpoints_u8
            ],
        }


def parse_astc_block_128bit(
    pcb: bytes,
    bx: int,
    by: int,
    *,
    block_x_idx: int = 0,
    block_y_idx: int = 0,
    decode_pixels: bool = True,
) -> DecodedASTCBlockInfo:
    """Parse and optionally decode one 16-byte ASTC 2D block per Khronos spec / astcenc v5.3.0."""
    if len(pcb) != 16:
        raise ValueError(f"ASTC physical block must be 16 bytes, got {len(pcb)}")
    block_mode = _read_bits(pcb, 11, 0)

    # 1. Constant-color / void-extent block
    if (block_mode & 0x1FF) == 0x1FC:
        is_fp16 = bool(block_mode & 0x200)
        c_u16 = [pcb[8 + 2 * i] | (pcb[9 + 2 * i] << 8) for i in range(4)]
        rsv = _read_bits(2, 10, pcb) if False else _read_bits(pcb, 2, 10)
        vx_ls = _read_bits(pcb, 13, 12)
        vx_hs = _read_bits(pcb, 13, 25)
        vx_lt = _read_bits(pcb, 13, 38)
        vx_ht = _read_bits(pcb, 13, 51)
        all_ones = (vx_ls == 0x1FFF and vx_hs == 0x1FFF and vx_lt == 0x1FFF and vx_ht == 0x1FFF)
        is_err = (rsv != 3) or ((vx_ls >= vx_hs or vx_lt >= vx_ht) and not all_ones)
        c_u8 = tuple((x >> 8) & 0xFF for x in c_u16)
        dec_arr = None
        if decode_pixels:
            dec_arr = np.empty((by, bx, 4), dtype=np.uint8)
            if is_err or is_fp16:
                dec_arr[..., :] = np.array([255, 0, 255, 255], dtype=np.uint8)
            else:
                dec_arr[..., :] = np.array(c_u8, dtype=np.uint8)
        return DecodedASTCBlockInfo(
            bx=bx, by=by, block_x_idx=block_x_idx, block_y_idx=block_y_idx,
            is_error=is_err, is_void_extent=True, is_fp16_void_extent=is_fp16,
            block_mode=block_mode, partition_count=0, partition_index=0,
            is_dual_plane=False, plane2_component=-1,
            x_weights=0, y_weights=0, weight_quant_levels=0, color_quant_levels=256,
            cem_list=[], endpoints_u8=[(c_u8, c_u8)],
            partition_map=np.zeros((by, bx), dtype=np.uint8) if decode_pixels else None,
            decoded_rgba_u8=dec_arr,
        )

    bm = decode_block_mode_2d(block_mode)
    if bm is None:
        return DecodedASTCBlockInfo(
            bx=bx, by=by, block_x_idx=block_x_idx, block_y_idx=block_y_idx,
            is_error=True, is_void_extent=False, is_fp16_void_extent=False,
            block_mode=block_mode, partition_count=0, partition_index=0,
            is_dual_plane=False, plane2_component=-1,
            x_weights=0, y_weights=0, weight_quant_levels=0, color_quant_levels=0,
            cem_list=[], endpoints_u8=[],
        )

    xw = bm["x_weights"]
    yw = bm["y_weights"]
    is_dp = bm["is_dual_plane"]
    w_qm = bm["weight_quant_method"]
    w_count = bm["weight_count"]
    real_w_count = 2 * w_count if is_dp else w_count
    w_bits = bm["weight_bits"]

    part_count = _read_bits(pcb, 2, 11) + 1
    if is_dp and part_count == 4:
        return DecodedASTCBlockInfo(
            bx=bx, by=by, block_x_idx=block_x_idx, block_y_idx=block_y_idx,
            is_error=True, is_void_extent=False, is_fp16_void_extent=False,
            block_mode=block_mode, partition_count=part_count, partition_index=0,
            is_dual_plane=True, plane2_component=-1,
            x_weights=xw, y_weights=yw, weight_quant_levels=bm["weight_quant_levels"],
            color_quant_levels=0, cem_list=[], endpoints_u8=[],
        )

    below_weights_pos = 128 - w_bits
    cems: List[int] = [0] * part_count
    if part_count == 1:
        cems[0] = _read_bits(pcb, 4, 13)
        part_idx = 0
        encoded_type_high_sz = 0
    else:
        encoded_type_high_sz = 3 * part_count - 4
        below_weights_pos -= encoded_type_high_sz
        encoded_type = _read_bits(pcb, 6, 23) | (_read_bits(pcb, encoded_type_high_sz, below_weights_pos) << 6)
        baseclass = encoded_type & 0x3
        if baseclass == 0:
            cem_val = (encoded_type >> 2) & 0xF
            for i in range(part_count):
                cems[i] = cem_val
            below_weights_pos += encoded_type_high_sz
            encoded_type_high_sz = 0
        else:
            bitpos = 2
            bc = baseclass - 1
            for i in range(part_count):
                cems[i] = (((encoded_type >> bitpos) & 1) + bc) << 2
                bitpos += 1
            for i in range(part_count):
                cems[i] |= (encoded_type >> bitpos) & 3
                bitpos += 2
        part_idx = _read_bits(pcb, 10, 13)

    plane2_comp = -1
    if is_dp:
        plane2_comp = _read_bits(pcb, 2, below_weights_pos - 2)

    color_int_count = sum(((c >> 2) + 1) * 2 for c in cems)
    if color_int_count > 18:
        return DecodedASTCBlockInfo(
            bx=bx, by=by, block_x_idx=block_x_idx, block_y_idx=block_y_idx,
            is_error=True, is_void_extent=False, is_fp16_void_extent=False,
            block_mode=block_mode, partition_count=part_count, partition_index=part_idx,
            is_dual_plane=is_dp, plane2_component=plane2_comp,
            x_weights=xw, y_weights=yw, weight_quant_levels=bm["weight_quant_levels"],
            color_quant_levels=0, cem_list=cems, endpoints_u8=[],
        )

    base_bits = 111 if part_count == 1 else 99
    color_bits = base_bits - w_bits - encoded_type_high_sz - (2 if is_dp else 0)
    if color_bits < 0:
        color_bits = 0
    color_qm = _QUANT_MODE_TABLE[color_int_count >> 1][color_bits]
    if color_qm < 4:
        return DecodedASTCBlockInfo(
            bx=bx, by=by, block_x_idx=block_x_idx, block_y_idx=block_y_idx,
            is_error=True, is_void_extent=False, is_fp16_void_extent=False,
            block_mode=block_mode, partition_count=part_count, partition_index=part_idx,
            is_dual_plane=is_dp, plane2_component=plane2_comp,
            x_weights=xw, y_weights=yw, weight_quant_levels=bm["weight_quant_levels"],
            color_quant_levels=0, cem_list=cems, endpoints_u8=[],
        )

    # Decode color endpoints
    color_bit_off = 17 if part_count == 1 else 29
    raw_cvals = decode_ise(color_qm, color_int_count, pcb, color_bit_off)
    uquant_tab = _COLOR_UNQUANT_TABLES[color_qm]
    unquant_cvals = [uquant_tab[v] for v in raw_cvals]

    endpoints_u8: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
    c_off = 0
    for cem in cems:
        n_v = 2 * (cem >> 2) + 2
        ep0, ep1 = unpack_ldr_endpoints(cem, unquant_cvals[c_off : c_off + n_v])
        endpoints_u8.append((ep0, ep1))
        c_off += n_v

    w1_grid = None
    w2_grid = None
    pmap = None
    dec_arr = None
    if decode_pixels:
        bswapped = bytes(_BITREV8[pcb[15 - i]] for i in range(16))
        w_indices = decode_ise(w_qm, real_w_count, bswapped, 0)
        wt_tab = _WEIGHT_UNSCRAMBLE_UNQUANT[w_qm]
        if is_dp:
            w1_vals = [wt_tab[w_indices[2 * i]] for i in range(w_count)]
            w2_vals = [wt_tab[w_indices[2 * i + 1]] for i in range(w_count)]
            w1_grid = np.array(w1_vals, dtype=np.int32).reshape(yw, xw)
            w2_grid = np.array(w2_vals, dtype=np.int32).reshape(yw, xw)
        else:
            w1_vals = [wt_tab[w_indices[i]] for i in range(w_count)]
            w1_grid = np.array(w1_vals, dtype=np.int32).reshape(yw, xw)

        idx_arr, wt_arr, cnt_arr = get_decimation_table_2d(bx, by, xw, yw)
        w1_flat = w1_grid.reshape(-1)
        p1_tex = np.empty(bx * by, dtype=np.int32)
        for tix in range(bx * by):
            s = 8
            for k in range(int(cnt_arr[tix])):
                s += int(w1_flat[idx_arr[tix, k]]) * int(wt_arr[tix, k])
            p1_tex[tix] = s >> 4

        p2_tex = None
        if is_dp and w2_grid is not None:
            w2_flat = w2_grid.reshape(-1)
            p2_tex = np.empty(bx * by, dtype=np.int32)
            for tix in range(bx * by):
                s = 8
                for k in range(int(cnt_arr[tix])):
                    s += int(w2_flat[idx_arr[tix, k]]) * int(wt_arr[tix, k])
                p2_tex[tix] = s >> 4

        pmap = get_partition_map_2d(bx, by, part_count, part_idx)
        dec_arr = np.empty((by, bx, 4), dtype=np.uint8)
        for y in range(by):
            for x in range(bx):
                tix = y * bx + x
                p_id = int(pmap[y, x])
                ep0, ep1 = endpoints_u8[p_id]
                w_base = int(p1_tex[tix])
                for ch in range(4):
                    wt = int(p2_tex[tix]) if (is_dp and ch == plane2_comp and p2_tex is not None) else w_base
                    c0 = ep0[ch] * 257
                    c1 = ep1[ch] * 257
                    col16 = ((c0 * (64 - wt)) + (c1 * wt) + 32) >> 6
                    # Standard LDR unorm8 output (top 8 bits / nearest byte)
                    dec_arr[y, x, ch] = (col16 >> 8) & 0xFF

    return DecodedASTCBlockInfo(
        bx=bx, by=by, block_x_idx=block_x_idx, block_y_idx=block_y_idx,
        is_error=False, is_void_extent=False, is_fp16_void_extent=False,
        block_mode=block_mode, partition_count=part_count, partition_index=part_idx,
        is_dual_plane=is_dp, plane2_component=plane2_comp,
        x_weights=xw, y_weights=yw,
        weight_quant_levels=bm["weight_quant_levels"],
        color_quant_levels=QUANT_LEVELS[color_qm],
        cem_list=cems, endpoints_u8=endpoints_u8,
        weights_p1_grid=w1_grid, weights_p2_grid=w2_grid,
        partition_map=pmap, decoded_rgba_u8=dec_arr,
    )


def decode_astc_bytes_python(astc_bytes: bytes) -> Tuple[np.ndarray, ASTCHeader, List[DecodedASTCBlockInfo]]:
    """Decode a full 2D LDR `.astc` stream purely in Python and return `(rgba_u8, hdr, blocks)`."""
    hdr = parse_astc_header(astc_bytes)
    bx, by = hdr.block_x, hdr.block_y
    nbx = math.ceil(hdr.width / bx)
    nby = math.ceil(hdr.height / by)
    img = np.zeros((nby * by, nbx * bx, 4), dtype=np.uint8)
    blocks: List[DecodedASTCBlockInfo] = []
    payload = memoryview(astc_bytes)[ASTC_HEADER_BYTES:]
    idx = 0
    for byi in range(nby):
        for bxi in range(nbx):
            pcb = bytes(payload[idx * 16 : (idx + 1) * 16])
            idx += 1
            info = parse_astc_block_128bit(pcb, bx, by, block_x_idx=bxi, block_y_idx=byi, decode_pixels=True)
            blocks.append(info)
            if info.decoded_rgba_u8 is not None:
                img[byi * by : (byi + 1) * by, bxi * bx : (bxi + 1) * bx] = info.decoded_rgba_u8
    return img[: hdr.height, : hdr.width].copy(), hdr, blocks


def inspect_astc_stream_headers(astc_bytes: bytes, *, decode_pixels: bool = False) -> Tuple[ASTCHeader, List[DecodedASTCBlockInfo]]:
    """Parse block metadata for every 128-bit block in an `.astc` file."""
    hdr = parse_astc_header(astc_bytes)
    bx, by = hdr.block_x, hdr.block_y
    nbx = math.ceil(hdr.width / bx)
    nby = math.ceil(hdr.height / by)
    payload = memoryview(astc_bytes)[ASTC_HEADER_BYTES:]
    blocks: List[DecodedASTCBlockInfo] = []
    idx = 0
    for byi in range(nby):
        for bxi in range(nbx):
            pcb = bytes(payload[idx * 16 : (idx + 1) * 16])
            idx += 1
            blocks.append(parse_astc_block_128bit(pcb, bx, by, block_x_idx=bxi, block_y_idx=byi, decode_pixels=decode_pixels))
    return hdr, blocks


def summarize_astc_block_modes(blocks: Sequence[DecodedASTCBlockInfo]) -> Dict[str, Any]:
    """Summarize physical encoding statistics (partitions, dual-plane, CEMs, weight quant)."""
    n = max(1, len(blocks))
    n_err = sum(1 for b in blocks if b.is_error)
    n_void = sum(1 for b in blocks if b.is_void_extent)
    n_dp = sum(1 for b in blocks if b.is_dual_plane)
    part_hist: Dict[int, int] = {}
    cem_hist: Dict[str, int] = {}
    wq_hist: Dict[int, int] = {}
    cq_hist: Dict[int, int] = {}
    dp_comp_hist: Dict[int, int] = {}
    wgrid_hist: Dict[str, int] = {}
    for b in blocks:
        part_hist[b.partition_count] = part_hist.get(b.partition_count, 0) + 1
        if b.is_dual_plane:
            dp_comp_hist[b.plane2_component] = dp_comp_hist.get(b.plane2_component, 0) + 1
        if not b.is_void_extent and not b.is_error:
            wq_hist[b.weight_quant_levels] = wq_hist.get(b.weight_quant_levels, 0) + 1
            cq_hist[b.color_quant_levels] = cq_hist.get(b.color_quant_levels, 0) + 1
            wg_k = f"{b.x_weights}x{b.y_weights}"
            wgrid_hist[wg_k] = wgrid_hist.get(wg_k, 0) + 1
        for c in b.cem_list:
            cn = CEM_NAMES.get(c, str(c))
            cem_hist[cn] = cem_hist.get(cn, 0) + 1
    mean_wq = float(np.mean([b.weight_quant_levels for b in blocks if not b.is_void_extent and not b.is_error] or [0]))
    mean_cq = float(np.mean([b.color_quant_levels for b in blocks if not b.is_void_extent and not b.is_error] or [0]))
    mean_w_texels = float(np.mean([b.x_weights * b.y_weights for b in blocks if not b.is_void_extent and not b.is_error] or [0]))
    return {
        "num_blocks": len(blocks),
        "error_blocks": n_err,
        "void_extent_frac": float(n_void / n),
        "dual_plane_frac": float(n_dp / n),
        "dual_plane_comp_hist": dp_comp_hist,
        "partition_count_hist": part_hist,
        "partition_fracs": {str(k): float(v / n) for k, v in sorted(part_hist.items())},
        "cem_hist": cem_hist,
        "weight_quant_hist": wq_hist,
        "color_quant_hist": cq_hist,
        "weight_grid_hist": wgrid_hist,
        "mean_weight_quant_levels": mean_wq,
        "mean_color_quant_levels": mean_cq,
        "mean_weight_grid_texels": mean_w_texels,
    }


def extract_astc_block_payloads(astc_bytes: bytes) -> Tuple[ASTCHeader, np.ndarray]:
    """Return `(header, blocks_u8[nby, nbx, 16])`."""
    hdr = parse_astc_header(astc_bytes)
    nbx = math.ceil(hdr.width / hdr.block_x)
    nby = math.ceil(hdr.height / hdr.block_y)
    arr = np.frombuffer(astc_bytes[ASTC_HEADER_BYTES:], dtype=np.uint8).reshape(nby, nbx, 16).copy()
    return hdr, arr


def assemble_astc_bytes(hdr: ASTCHeader, blocks_u8: np.ndarray) -> bytes:
    """Reassemble a valid 16-byte ASTC header + `[nby, nbx, 16]` block payloads."""
    nbx = math.ceil(hdr.width / hdr.block_x)
    nby = math.ceil(hdr.height / hdr.block_y)
    arr = np.asarray(blocks_u8, dtype=np.uint8)
    if arr.shape != (nby, nbx, 16):
        raise ValueError(f"Expected block payload shape {(nby, nbx, 16)}, got {arr.shape}")
    header = (
        ASTC_MAGIC
        + bytes([hdr.block_x, hdr.block_y, hdr.block_z])
        + int(hdr.width).to_bytes(3, "little")
        + int(hdr.height).to_bytes(3, "little")
        + int(hdr.depth).to_bytes(3, "little")
    )
    out = header + arr.tobytes()
    parse_astc_header(out)
    return out


# --------------------------------------------------------------------------------------
# 2. Task 2: Mathematical Compressibility Diagnostics of Real Feature & PBR Blocks
# --------------------------------------------------------------------------------------

def _exact_pca_line_residual(X: np.ndarray) -> float:
    """Best 1-line segment orthogonal MSE of points `X [N, C]`."""
    Xc = X - X.mean(axis=0, keepdims=True)
    tot = float(np.mean(np.sum(Xc * Xc, axis=1)))
    if Xc.shape[0] <= 1 or tot <= 1e-12:
        return 0.0
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    # 1D line explains s[0]^2 / N of sum-of-squares across C dims
    lam1 = float(s[0] ** 2) / float(Xc.shape[0])
    return max(0.0, (tot - lam1) / float(X.shape[1]))


def _two_partition_line_residual(X: np.ndarray) -> float:
    """Approximate 2-partition line residual via 2-means along dominant PCA axis."""
    if X.shape[0] <= 2:
        return 0.0
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ vt[0]
    m0 = proj <= float(np.median(proj))
    if np.all(m0) or not np.any(m0):
        return _exact_pca_line_residual(X)
    # 3 quick alternating line-k-means refinement steps
    for _ in range(3):
        errs = []
        for mask in (m0, ~m0):
            sub = X[mask]
            if sub.shape[0] <= 1:
                errs.append(np.zeros(X.shape[0]))
                continue
            mu = sub.mean(axis=0, keepdims=True)
            _, _, vsub = np.linalg.svd(sub - mu, full_matrices=False)
            d = vsub[0]
            diff = X - mu
            perp = diff - np.outer(diff @ d, d)
            errs.append(np.sum(perp * perp, axis=1))
        m0_new = errs[0] <= errs[1]
        if np.array_equal(m0_new, m0) or np.all(m0_new) or not np.any(m0_new):
            break
        m0 = m0_new
    mse0 = _exact_pca_line_residual(X[m0]) * float(np.sum(m0))
    mse1 = _exact_pca_line_residual(X[~m0]) * float(np.sum(~m0))
    return float((mse0 + mse1) / float(X.shape[0]))


def _weight_grid_decimation_residual(
    block_4d: np.ndarray,
    bx: int,
    by: int,
    xw: int,
    yw: int,
) -> float:
    """Measure MSE caused solely by ASTC's weight-grid decimation `(bx,by)->(xw,yw)->(bx,by)`."""
    X = block_4d.reshape(-1, block_4d.shape[-1])
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    if float(np.sum(Xc * Xc)) <= 1e-12:
        return 0.0
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    axis = vt[0]
    t = Xc @ axis
    tmin, tmax = float(t.min()), float(t.max())
    span = tmax - tmin
    if span <= 1e-9:
        return 0.0
    w_ideal = np.clip((t - tmin) / span, 0.0, 1.0)
    idx_arr, wt_arr, cnt_arr = get_decimation_table_2d(bx, by, xw, yw)
    # Build [n_tex, xw*yw] interpolation matrix A and solve ridge least squares for decimated weights
    n_tex = bx * by
    n_w = xw * yw
    A = np.zeros((n_tex, n_w), dtype=np.float64)
    for tix in range(n_tex):
        for k in range(int(cnt_arr[tix])):
            A[tix, idx_arr[tix, k]] = float(wt_arr[tix, k]) / 16.0
    w_dec, *_ = np.linalg.lstsq(A, w_ideal, rcond=1e-6)
    w_dec = np.clip(w_dec, 0.0, 1.0)
    w_rec = A @ w_dec
    t_rec = tmin + w_rec * span
    X_rec = mu + np.outer(t_rec, axis)
    # Compare weight-decimated reconstruction vs full-resolution 1-line projection
    X_line = mu + np.outer(t, axis)
    return float(np.mean((X_line - X_rec) ** 2))


def analyze_rgba_astc_compressibility(
    orig_01: np.ndarray,
    astc_dec_01: np.ndarray,
    astc_bytes: bytes,
    *,
    label: str = "grid",
    max_blocks_detailed: int = 2048,
) -> Dict[str, Any]:
    """Compute comprehensive Task 2 block-aligned statistics and ASTC error predictors."""
    hdr, block_infos = inspect_astc_stream_headers(astc_bytes, decode_pixels=False)
    bx, by = hdr.block_x, hdr.block_y
    h, w, c = orig_01.shape
    if c != 4:
        raise ValueError(f"Expected 4 channels, got {c}")
    nbx = w // bx
    nby = h // by
    orig = orig_01[: nby * by, : nbx * bx].astype(np.float64)
    dec = astc_dec_01[: nby * by, : nbx * bx].astype(np.float64)

    # Global channel correlation & marginal stats
    flat = orig.reshape(-1, 4)
    ch_mean = flat.mean(axis=0)
    ch_std = flat.std(axis=0)
    cov_global = np.cov(flat, rowvar=False)
    corr_global = np.corrcoef(flat, rowvar=False)

    # Extract block arrays [n_blocks, by, bx, 4]
    b_orig = orig.reshape(nby, by, nbx, bx, 4).transpose(0, 2, 1, 3, 4).reshape(-1, by, bx, 4)
    b_dec = dec.reshape(nby, by, nbx, bx, 4).transpose(0, 2, 1, 3, 4).reshape(-1, by, bx, 4)
    n_total = b_orig.shape[0]
    step = max(1, n_total // max_blocks_detailed) if n_total > max_blocks_detailed else 1
    sel_idx = np.arange(0, n_total, step, dtype=np.int64)

    # Representative decimated weight grid for block size (astcenc 6x6 typical ~4x4/5x5; 8x8 ~5x5/6x6)
    wg_xw = min(bx, max(2, round(bx * 0.7)))
    wg_yw = min(by, max(2, round(by * 0.7)))

    rows: List[Dict[str, float]] = []
    block_cov_sum = np.zeros((4, 4), dtype=np.float64)
    for bi in sel_idx:
        bo = b_orig[bi]
        bd = b_dec[bi]
        info = block_infos[int(bi)] if int(bi) < len(block_infos) else None
        X = bo.reshape(-1, 4)
        Xc = X - X.mean(axis=0, keepdims=True)
        block_cov_sum += (Xc.T @ Xc) / float(X.shape[0])

        _, svals, _ = np.linalg.svd(Xc, full_matrices=False)
        s_pad = np.zeros(4, dtype=np.float64)
        s_pad[: len(svals)] = svals
        eigs = (s_pad ** 2) / float(X.shape[0])
        etot = float(np.sum(eigs))
        if etot > 1e-12:
            p = eigs / etot
            p_nz = p[p > 1e-12]
            eff_rank = float(math.exp(-np.sum(p_nz * np.log(p_nz))))
            s1_ratio = float(eigs[0] / etot)
            s12_ratio = float((eigs[0] + eigs[1]) / etot)
        else:
            eff_rank = 1.0
            s1_ratio = 1.0
            s12_ratio = 1.0

        dx = np.abs(bo[:, 1:, :] - bo[:, :-1, :]).mean() if bx > 1 else 0.0
        dy = np.abs(bo[1:, :, :] - bo[:-1, :, :]).mean() if by > 1 else 0.0
        tv = float(0.5 * (dx + dy))
        grad_l2 = float(
            0.5 * (
                (np.mean((bo[:, 1:, :] - bo[:, :-1, :]) ** 2) if bx > 1 else 0.0)
                + (np.mean((bo[1:, :, :] - bo[:-1, :, :]) ** 2) if by > 1 else 0.0)
            )
        )

        # 2D FFT high-frequency energy fraction inside block (excluding DC + lowest radius <=1)
        fft_mag2 = np.abs(np.fft.fft2(bo - bo.mean(axis=(0, 1), keepdims=True), axes=(0, 1))) ** 2
        fy = np.fft.fftfreq(by)[:, None] * by
        fx = np.fft.fftfreq(bx)[None, :] * bx
        r2 = fx * fx + fy * fy
        hf_mask = r2 >= 2.0
        fft_tot = float(np.sum(fft_mag2))
        hf_ratio = float(np.sum(fft_mag2[hf_mask]) / fft_tot) if fft_tot > 1e-12 else 0.0

        line1_res = _exact_pca_line_residual(X)
        part2_res = _two_partition_line_residual(X)
        wgrid_res = _weight_grid_decimation_residual(bo, bx, by, wg_xw, wg_yw)
        astc_mse = float(np.mean((bo - bd) ** 2))
        ch_range = float(np.mean(X.max(axis=0) - X.min(axis=0)))

        rows.append(
            {
                "block_idx": int(bi),
                "astc_mse": astc_mse,
                "block_var": float(np.mean(np.var(X, axis=0))),
                "channel_range_mean": ch_range,
                "sv1": float(s_pad[0]),
                "sv2": float(s_pad[1]),
                "sv3": float(s_pad[2]),
                "sv4": float(s_pad[3]),
                "s1_energy_ratio": s1_ratio,
                "s12_energy_ratio": s12_ratio,
                "effective_rank": eff_rank,
                "spatial_tv": tv,
                "spatial_grad_l2": grad_l2,
                "fft_hf_ratio": hf_ratio,
                "line1_residual": line1_res,
                "part2_residual": part2_res,
                "wgrid_decim_residual": wgrid_res,
                "partition_count": float(info.partition_count) if info else 1.0,
                "is_dual_plane": float(1.0 if (info and info.is_dual_plane) else 0.0),
                "weight_quant_levels": float(info.weight_quant_levels) if info else 0.0,
                "color_quant_levels": float(info.color_quant_levels) if info else 0.0,
            }
        )

    # Correlation between local predictors and actual astc_mse
    y_mse = np.array([r["astc_mse"] for r in rows], dtype=np.float64)
    predictor_keys = (
        "block_var", "channel_range_mean", "effective_rank", "s1_energy_ratio",
        "spatial_tv", "spatial_grad_l2", "fft_hf_ratio",
        "line1_residual", "part2_residual", "wgrid_decim_residual",
    )
    correlations: Dict[str, Dict[str, float]] = {}
    for pk in predictor_keys:
        x_p = np.array([r[pk] for r in rows], dtype=np.float64)
        if np.std(x_p) > 1e-12 and np.std(y_mse) > 1e-12:
            pear = float(np.corrcoef(x_p, y_mse)[0, 1])
            rx = np.argsort(np.argsort(x_p)).astype(np.float64)
            ry = np.argsort(np.argsort(y_mse)).astype(np.float64)
            spear = float(np.corrcoef(rx, ry)[0, 1])
        else:
            pear, spear = 0.0, 0.0
        correlations[pk] = {"pearson_r": pear, "spearman_rho": spear}

    # Linear regression R^2 of combined structural predictors -> astc_mse
    X_reg = np.column_stack([
        np.ones(len(rows)),
        np.array([r["line1_residual"] for r in rows]),
        np.array([r["part2_residual"] for r in rows]),
        np.array([r["wgrid_decim_residual"] for r in rows]),
        np.array([r["spatial_grad_l2"] for r in rows]),
    ])
    beta, *_ = np.linalg.lstsq(X_reg, y_mse, rcond=None)
    y_hat = X_reg @ beta
    ss_tot = float(np.sum((y_mse - y_mse.mean()) ** 2))
    r2_combined = float(1.0 - np.sum((y_mse - y_hat) ** 2) / ss_tot) if ss_tot > 1e-15 else 0.0

    mode_summary = summarize_astc_block_modes(block_infos)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "block_idx"}
    agg["full_image_astc_mse"] = float(np.mean((orig - dec) ** 2))
    agg["full_image_astc_psnr"] = (
        float("inf")
        if agg["full_image_astc_mse"] <= 0.0
        else float(10.0 * math.log10(1.0 / agg["full_image_astc_mse"]))
    )
    agg["combined_predictor_r2"] = r2_combined

    return {
        "label": label,
        "block": f"{bx}x{by}",
        "shape": [int(h), int(w), int(c)],
        "num_blocks_total": int(n_total),
        "num_blocks_sampled": int(len(rows)),
        "channel_mean": ch_mean.tolist(),
        "channel_std": ch_std.tolist(),
        "global_corr_matrix": np.nan_to_num(corr_global, nan=0.0).tolist(),
        "mean_within_block_cov": (block_cov_sum / float(len(rows))).tolist(),
        "aggregate_stats": agg,
        "astc_mode_summary": mode_summary,
        "predictor_correlations": correlations,
        "sample_block_rows": rows[:128],
    }
