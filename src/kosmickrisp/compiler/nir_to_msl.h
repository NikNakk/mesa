/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "nir.h"
#include "kosmickrisp/libkk/kk_argument_table.h"

#define MSL_MAX_SAMPLERS 4096

enum pipe_format;
struct vk_input_attachment_location_state;
struct vk_color_attachment_location_state;
struct vk_render_pass_state;

/* Facing of the triangle a Mesh point-mode point comes from: a per-primitive
 * fragment input, user(polygon_front_face). Vulkan never uses this legacy
 * back-face color slot. */
#define KK_MESH_POINT_FRONT_SLOT VARYING_SLOT_BFC0

struct kk_mesh_msl_options {
   bool queries;
   uint32_t *retained_strides, *retained_fields;
   uint32_t view_mask, view_index_offset;
   bool flat_heap, projected_basis;
   unsigned flat_heap_offset;
   /* Static last-vertex provoking: each triangle's indices rotate and each
    * line's swap so the provoking vertex comes first, as Metal takes flat
    * values from it. */
   bool provoking_last;
   /* Dynamic provoking mode: the same order is selected at draw time from
    * the per-draw word at provoking_offset. */
   bool provoking_dynamic;
   unsigned provoking_offset;
   /* Triangle output that can be drawn in VK_POLYGON_MODE_POINT carries the
    * point reader entry. */
   bool point_reader;
};

/* Exact linked producer types for native pre-raster triangle attributes.
 * Retain this interface through independent late store/load shrinking. */
struct msl_per_vertex_inputs {
   uint64_t locations;
   nir_alu_type type[32];
   uint8_t components[32];
};

enum msl_raster_module {
   MSL_RASTER_ENTRY,
   MSL_RASTER_BODY,
   MSL_RASTER_WRAPPER,
   MSL_RASTER_VERTEX_FETCH,
};

struct nir_to_msl_options {
   /* Body and wrapper use one structured parameter ABI. Native linking must
    * include the body descriptor in its source/dependency cache identity. */
   enum msl_raster_module raster_module;
   const char *raster_body_name;
   /* Raw uint4 attributes cross the vertex body/fetch boundary. The fetch
    * module owns API format conversion; body loads reinterpret their bits.
    * A zero mask preserves the ordinary raster module ABI. */
   uint32_t raster_vertex_inputs;
   const char *raster_vertex_fetch_name;
   /* A body retains point size while thin entries select the native topology
    * interface. This does not infer IA state at library creation. */
   bool raster_vertex_topology_wrapper;
   bool raster_vertex_point_size;
   void *mem_ctx;
   uint64_t disabled_workarounds;
   bool native_sampler_lod_bias;
   bool native_query_texture_lod;
   /* Independently compiled native raster stages keep a full vector at each
    * user location, even when either stage reads/writes fewer components. */
   bool independent_interface;
   const struct msl_per_vertex_inputs *per_vertex_inputs;
   /* Output: the emitted source uses a Metal 4.1 operation. */
   bool requires_msl41;
   /* Output: an emitted FP8 matrix load/store consumes the coordinate ramp. */
   bool uses_matrix_coordinates;
   /* Outputs from the surviving operations in this translation. */
   bool uses_pipeline_statistics;
   uint8_t uses_sampler_emulation; /* KK_SAMPLER_EMULATION_* domain mask. */
   bool requires_sampler_emulation;
   bool uses_atomic64_locks;

   /* Required to correctly declare fragment outputs. Shader may contain
    * shrinked writes which can lead to writting less components than the ones
    * the render target has. This leads to an incorrect calculation of the
    * component count for the render target formats. */
   /* Fragment uses counts; Task/Mesh borrows settings for this translation. */
   union {
      uint8_t rts_component_count[MAX_DRAW_BUFFERS];
      const struct kk_mesh_msl_options *mesh;
   };

   /* Emit a fragment shader without varyings as a tile kernel. It reads
    * colour attachments with load_imageblock_sample_kk and writes output i to
    * the texture whose resource ID is at tile_outputs_offset + 8 * i in the
    * root table. Kinds of attachment i: 0 unused, 1 float, 2 uint, 3 int. */
   bool tile_function;
   uint32_t tile_outputs_offset;
   uint8_t tile_rt_kind[MAX_DRAW_BUFFERS];

   /* Public ulong min/max is available on Apple8 macOS and later. */
   bool native_atomic64_minmax;
};

/* Assumes nir_shader_gather_info has been called beforehand. */
char *nir_to_msl(nir_shader *shader, struct nir_to_msl_options *options);

/* Call this after all API-specific lowerings. It will bring the NIR out of SSA
 * at the end */
bool msl_optimize_nir(struct nir_shader *nir);

/* Call this before all API-speicific lowerings, it will */
void msl_preprocess_nir_with(struct nir_shader *nir, bool register_arrays);

static inline void
msl_preprocess_nir(struct nir_shader *nir)
{
   msl_preprocess_nir_with(nir, false);
}

/* Call this before all API-specific lowerings. It will pre-process with
 * instruction workarounds based on the disabled workarounds bitmask. */
void msl_preprocess_nir_workarounds(struct nir_shader *nir,
                                    uint64_t disabled_workarounds);

enum msl_tex_access_flag {
   MSL_ACCESS_SAMPLE = 0,
   MSL_ACCESS_READ,
   MSL_ACCESS_WRITE,
   MSL_ACCESS_READ_WRITE,
};

static inline enum msl_tex_access_flag
msl_convert_access_flag(enum gl_access_qualifier qual)
{
   enum gl_access_qualifier readwrite =
      (ACCESS_NON_WRITEABLE | ACCESS_NON_READABLE);
   if ((qual & readwrite) == readwrite)
      return MSL_ACCESS_READ_WRITE;
   if (qual & ACCESS_NON_WRITEABLE)
      return MSL_ACCESS_READ;
   if (qual & ACCESS_NON_READABLE)
      return MSL_ACCESS_WRITE;
   return MSL_ACCESS_READ_WRITE;
}

bool msl_nir_fs_force_output_signedness(
   nir_shader *nir, enum pipe_format render_target_formats[MAX_DRAW_BUFFERS]);

bool msl_nir_vs_remove_point_size_write(nir_builder *b,
                                        nir_intrinsic_instr *intrin,
                                        void *data);

bool msl_nir_fs_remove_depth_write(nir_shader *s);

/* Needs to be called before msl_lower_texture since it will generate texture
 * loads for depth/stencil and multisample. */
void msl_nir_lower_input_attachments(
   nir_shader *nir, const struct vk_input_attachment_location_state *ial,
   const struct vk_color_attachment_location_state *cal,
   const struct vk_render_pass_state *rp, bool interlock_shadow_samples, bool mesh_shadow, bool depth_bounds_shadow);
bool msl_lower_textures(nir_shader *s, bool lower_lod_bias);

bool msl_lower_robustness2_images(nir_shader *s);

bool msl_lower_static_sample_mask(nir_shader *nir, uint32_t sample_mask);
bool msl_lower_sample_mask(nir_shader *nir, nir_def *sample_mask);
bool msl_nir_lower_multisample_alpha_dynamic(nir_shader *nir, bool coverage,
                                            bool one, nir_def *enable);
bool msl_disable_triangle_merge(nir_shader *nir);
bool msl_ensure_depth_write(nir_shader *nir);
bool msl_ensure_vertex_position_output(nir_shader *nir);
bool msl_ensure_vertex_point_size_output(nir_shader *nir);
bool msl_nir_fs_io_types(nir_shader *nir);
bool msl_nir_vs_io_types(nir_shader *nir);
bool msl_nir_fake_guard_for_discards(struct nir_shader *nir);
bool msl_nir_lower_sample_shading(nir_shader *nir);
void msl_nir_lower_clip_cull_distance(nir_shader *nir,
                                      unsigned num_cull_distances);
bool msl_nir_lower_instance_id(nir_shader *nir);
bool msl_nir_widen_16bit_varyings(nir_shader *nir);
bool msl_nir_lower_vs_disabled_depth_clamp_clip(nir_shader *nir);
bool msl_nir_lower_fs_combined_depth_clamp_clip(nir_shader *nir);
bool msl_nir_lower_multisample_alpha(nir_shader *s, bool alpha_to_coverage,
                                     bool alpha_to_one);

bool msl_gather_uses_per_draw_data(nir_shader *nir);

static const nir_shader_compiler_options kk_nir_options = {
   /* Expose independent texture taps and constant offsets in short loops.
    * Keep NIR's cost bound small to limit MSL growth. */
   .max_unroll_iterations = 4,
   .preserve_clip_cull_io = true,
   .lower_fdph = true,
   .has_fsub = true,
   .has_isub = true,
   .float_mul_add16 = nir_float_muladd_support_has_ffma,
   .float_mul_add32 = nir_float_muladd_support_has_ffma,
   .lower_extract_word = true,
   .lower_extract_byte = true,
   .lower_insert_word = true,
   .lower_insert_byte = true,
   .lower_fmod = true,
   .discard_is_demote = true,
   .lower_device_index_to_zero = true,
   .lower_pack_64_2x32_split = true,
   .lower_unpack_64_2x32_split = true,
   .lower_pack_64_2x32 = true,
   .lower_pack_64_4x16 = true,
   .lower_pack_half_2x16 = true,
   .lower_pack_split = true,
   .lower_unpack_half_2x16 = true,
   .has_cs_global_id = true,
   .lower_fquantize2f16 = true,
   .lower_scmp = true,
   .lower_ifind_msb = true,
   .lower_ufind_msb = true,
   .lower_find_lsb = true,
   .has_uclz = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   /* Metal does not support double. */
   .lower_doubles_options = (nir_lower_doubles_options)(~0),
   .lower_int64_options = nir_lower_ufind_msb64 | nir_lower_subgroup_shuffle64,
   .io_options = nir_io_mediump_is_32bit | nir_io_non_interpolated_as_uint,
};
