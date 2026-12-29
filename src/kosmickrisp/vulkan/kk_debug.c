/*
 * Copyright 2025 LunarG, Inc.
 * SPDX-License-Identifier: MIT
 */
#include "kk_debug.h"
#include "util/u_debug.h"

enum kk_debug kk_mesa_debug_flags = 0;

const struct debug_named_value debug_flags[] = {
   {"nir", KK_DEBUG_NIR},
   {"msl", KK_DEBUG_MSL},
   {"force_robustness", KK_DEBUG_FORCE_ROBUSTNESS},
   {"force_per_vertex_buffer", KK_DEBUG_FORCE_PER_VERTEX_BUFFER},
   {NULL, 0},
};

DEBUG_GET_ONCE_FLAGS_OPTION(mesa_kk_debug, "MESA_KK_DEBUG", debug_flags, 0);

enum kk_experimental kk_mesa_experimental_flags = 0;

const struct debug_named_value experimental_flags[] = {
   {"all", UINT64_MAX},
   {"custom_border", KK_EXPERIMENTAL_CUSTOM_BORDER},
   {"image_view_min_lod", KK_EXPERIMENTAL_IMAGE_VIEW_MIN_LOD},
   {"optimize_e5b9g9r9", KK_EXPERIMENTAL_OPTIMIZE_E5B9G9R9},
   {"opaque_sync", KK_EXPERIMENTAL_OPAQUE_SYNC},
   {"fdm", KK_EXPERIMENTAL_FDM},
   {"fdm_rate", KK_EXPERIMENTAL_FDM_RATE},
   {"tile_resolve", KK_EXPERIMENTAL_TILE_RESOLVE},
   {"stitch_passes", KK_EXPERIMENTAL_STITCH_PASSES},
   {"ds_resolve", KK_EXPERIMENTAL_DS_RESOLVE},
   {"dxmt_gl_interop", KK_EXPERIMENTAL_DXMT_GL_INTEROP},
   {"merge_passes", KK_EXPERIMENTAL_MERGE_PASSES},
   {"hoist_unroll", KK_EXPERIMENTAL_HOIST_UNROLL},
   {"copy_views", KK_EXPERIMENTAL_COPY_VIEWS},
   {"compress_targets", KK_EXPERIMENTAL_COMPRESS_TARGETS},
   {"compress_general", KK_EXPERIMENTAL_COMPRESS_GENERAL},
   {"register_arrays", KK_EXPERIMENTAL_REGISTER_ARRAYS},
   {"hoist_tess", KK_EXPERIMENTAL_HOIST_TESS},
   {"direct_tess", KK_EXPERIMENTAL_DIRECT_TESS},
   {NULL, 0},
};

DEBUG_GET_ONCE_FLAGS_OPTION(mesa_kk_experimental, "MESA_KK_EXPERIMENTAL",
                            experimental_flags, KK_EXPERIMENTAL_CUSTOM_BORDER | KK_EXPERIMENTAL_IMAGE_VIEW_MIN_LOD);

void
kk_process_debug_variable(void)
{
   kk_mesa_debug_flags = debug_get_option_mesa_kk_debug();
   kk_mesa_experimental_flags = debug_get_option_mesa_kk_experimental();
}
