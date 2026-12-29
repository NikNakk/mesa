/*
 * Copyright 2025 LunarG, Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_DEBUG_H
#define KK_DEBUG_H 1

enum kk_debug {
   /* Print out the NIR from the compiler */
   KK_DEBUG_NIR = 1ull << 0,
   /* Print out the generated MSL source code from the compiler */
   KK_DEBUG_MSL = 1ull << 1,
   /* Forces robustness for all shaders */
   KK_DEBUG_FORCE_ROBUSTNESS = 1ull << 2,
   /* Passes the PerVertexKHR values of emulated shaders through memory, as
    * without enough varying slots */
   KK_DEBUG_FORCE_PER_VERTEX_BUFFER = 1ull << 3,
};

extern enum kk_debug kk_mesa_debug_flags;

#define KK_DEBUG(flag) unlikely(kk_mesa_debug_flags &KK_DEBUG_##flag)

enum kk_experimental {
   /* Advertise custom border features */
   KK_EXPERIMENTAL_CUSTOM_BORDER = 1ull << 0,
   /* Advertise image view min LOD feature */
   KK_EXPERIMENTAL_IMAGE_VIEW_MIN_LOD = 1ull << 1,
   /* Using allowGPUOptimizedContents for this format causes
    * vkCmdCopyImage() tests in CTS to fail, but it is otherwise usable */
   KK_EXPERIMENTAL_OPTIMIZE_E5B9G9R9 = 1ull << 2,
   /* Private same-process opaque semaphore path; properties stay unchanged. */
   KK_EXPERIMENTAL_OPAQUE_SYNC = 1ull << 3,
   KK_EXPERIMENTAL_FDM = 1ull << 4,
   KK_EXPERIMENTAL_FDM_RATE = 1ull << 5,
   /* Run custom colour resolves as tile dispatches in the pass they resolve */
   KK_EXPERIMENTAL_TILE_RESOLVE = 1ull << 6,
   /* Suspended and resumed rendering stays one Metal render pass across
    * command buffers */
   KK_EXPERIMENTAL_STITCH_PASSES = 1ull << 7,
   /* Resolve depth/stencil at the end of a stitched pass */
   KK_EXPERIMENTAL_DS_RESOLVE = 1ull << 8,
   KK_EXPERIMENTAL_DXMT_GL_INTEROP = 1ull << 9,
   /* Consecutive passes over the same images share one Metal encoder */
   KK_EXPERIMENTAL_MERGE_PASSES = 1ull << 10,
   /* Runs unroll kernels before the render pass, see kk_unroll_ahead.h. */
   KK_EXPERIMENTAL_HOIST_UNROLL = 1ull << 11,
   /* Copies between formats of one size use views, see kk_copy_views.h. */
   KK_EXPERIMENTAL_COPY_VIEWS = 1ull << 12,
   /* Attachments that may be read while they are drawn keep lossless
    * compression, see kk_feedback_loop.c. */
   KK_EXPERIMENTAL_COMPRESS_TARGETS = 1ull << 13,
   /* With compress_targets, loops may use GENERAL and the compressed image */
   KK_EXPERIMENTAL_COMPRESS_GENERAL = 1ull << 14,
   /* Short loops over local arrays are unrolled, see kk_register_arrays.h. */
   KK_EXPERIMENTAL_REGISTER_ARRAYS = 1ull << 15,
   /* Tessellation kernels run before the render pass, see kk_tess_ahead.c. */
   KK_EXPERIMENTAL_HOIST_TESS = 1ull << 16,
   /* Filled patches skip the captured line route, see kk_tess_fills_only. */
   KK_EXPERIMENTAL_DIRECT_TESS = 1ull << 17,
};

extern enum kk_experimental kk_mesa_experimental_flags;

#define KK_EXPERIMENTAL(flag)                                                  \
   unlikely(kk_mesa_experimental_flags &KK_EXPERIMENTAL_##flag)

extern void kk_process_debug_variable(void);
extern void kk_pass_trace_init(void);

/* KK_STITCH_LOG=1: say once per call site why a custom resolve cannot be a
 * tile kernel. */
#define kk_tile_reject(...)                                                    \
   do {                                                                        \
      static bool said;                                                        \
      if (!said && debug_get_bool_option("KK_STITCH_LOG", false)) {            \
         said = true;                                                          \
         mesa_logi("kk-tile: " __VA_ARGS__);                                   \
      }                                                                        \
   } while (0)

#endif /* KK_DEBUG_H */
