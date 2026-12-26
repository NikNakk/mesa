/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"
#include "kk_async_compute.h"
#include "util/hash_table.h"
#include "kk_depth_bias_control.h"
#include "kk_atomic64.h"
#include "kosmickrisp-rt-shader.h"
#include "kosmickrisp-rt-cps.h"
#include "kosmickrisp-rt-pipeline.h"
#include "kosmickrisp-rt-commands.h"
#include "kosmickrisp-rt-groups.h"
#include "kk_ray_tracing.h"

#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_fdm.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_perf.h"
#include "kk_format.h"
#include "kk_instance.h"
#include "kk_nir_lower_per_vertex.h"
#include "kk_nir_lower_vbo.h"
#include "kk_physical_device.h"
#include "kk_sampler.h"
#include "kk_embedded_sampler_runtime.h"
#include "kk_sampler_emulation.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/ns_process_info.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "nir_builder.h"
#include "kk_sliced_3d.h"
#include "nir_lower_blend.h"

#include "poly/nir/poly_nir.h"
#include "kosmickrisp/compiler/msl_compute_derivatives.h"
#include "poly/geometry.h"
#include "kk_multiview_nir.h"
#include "kk_statistics_nir.h"

#include "vk_blend.h"
#include "kk_image.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"
#include "kk_image_view.h"
#include "kk_dgc.h"
#include "kk_unused_attachments.h"
#include "kk_nir_lower_fsr.h"
#include "kosmickrisp/compiler/kk_fragment_shading_rate.h"
#include "kk_dgc_pipeline.h"

static const nir_shader_compiler_options *
kk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs)
{
   return &kk_nir_options;
}

static const struct vk_pipeline_robustness_state rs_all_supported = {
   .uniform_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .storage_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

static struct spirv_to_nir_options
kk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     UNUSED mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;
   return (struct spirv_to_nir_options){
      .environment = NIR_SPIRV_VULKAN,
      .separate_clip_cull_distance_arrays = true,
      .ssbo_addr_format = kk_buffer_addr_format(rs->storage_buffers),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = kk_buffer_addr_format(rs->uniform_buffers),
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = KK_MIN_SSBO_ALIGNMENT,
      .min_ubo_alignment = KK_MIN_UBO_ALIGNMENT,
   };
}

static void
kk_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                  UNUSED const struct vk_pipeline_robustness_state *rs)
{
   struct kk_physical_device *pdev =
      container_of(vk_pdev, struct kk_physical_device, vk);
   struct kk_instance *instance = kk_physical_device_instance(pdev);

   /* Gather info before preprocess_nir but after some general lowering, so
    * inputs_read and system_values_read are accurately set.
    */
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   msl_preprocess_nir(nir);

   if (instance->drirc.misc.position_always_invariant)
      NIR_PASS(_, nir, nir_propagate_invariant, true);

   /* Cannot be part of msl_preprocess_nir since clc does not expose
    * has_base_workgroup_id */
   nir_lower_compute_system_values_options csv_options = {
      .has_base_global_invocation_id = 0,
      .has_base_workgroup_id = nir->info.stage == MESA_SHADER_COMPUTE,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
}

static bool
has_static_depth_stencil_state(const struct vk_graphics_pipeline_state *state)
{
   if (!state->ds)
      return false;

   return !(
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK));
}

static bool
kk_vi_is_static(const struct vk_graphics_pipeline_state *state)
{
   return state && state->vi &&
          !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI);
}

#include "kk_barycentric_shader.h"
#include "kk_interlock_select.h"
static void kk_msl_copy(struct msl_compile_data *, const struct msl_compile_data *);
#include "kk_interlock_layers_nir.h"

static bool kk_conservative_possible(const struct vk_graphics_pipeline_state *state);
static bool kk_wide_line_possible(const struct vk_graphics_pipeline_state *state);
static bool kk_poly_layer_alias_possible(const struct vk_graphics_pipeline_state *state,
                                         const struct vk_features *features);

enum kk_vs_assembly_flags {
   KK_VS_STRIP_FAN_OR_ADJACENCY = BITFIELD_BIT(0),
   KK_VS_DYNAMIC_TOPOLOGY = BITFIELD_BIT(1),
   KK_VS_DYNAMIC_PROVOKING = BITFIELD_BIT(2),
   KK_VS_RESTART_TOPOLOGY = BITFIELD_BIT(3),
};

struct kk_vs_key {
   bool is_points;
   bool dynamic_vi;
   uint8_t assembly_flags;
   bool provoking_last;
   struct vk_vertex_input_state vi;
};

static void
kk_populate_vs_key(struct kk_vs_key *key,
                   const struct vk_graphics_pipeline_state *state,
                   bool barycentric)
{
   memset(key, 0, sizeof(*key));
   key->is_points = state->ia && state->ia->primitive_topology ==
                                    VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   key->dynamic_vi = !kk_vi_is_static(state);
   if (barycentric) {
      if (kk_state_strip_fan_or_adjacency(state))
         key->assembly_flags |= KK_VS_STRIP_FAN_OR_ADJACENCY;
      key->provoking_last = kk_state_provoking_last(state);
      /* Static assembly is folded only for the barycentric corner path.
       * Keep dynamic state distinct from an identical placeholder value. */
      if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY))
         key->assembly_flags |= KK_VS_DYNAMIC_TOPOLOGY;
      if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX))
         key->assembly_flags |= KK_VS_DYNAMIC_PROVOKING;
      if (state->ia) {
         VkPrimitiveTopology topology = state->ia->primitive_topology;
         if ((topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
             topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
             topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) &&
            (state->ia->primitive_restart_enable ||
             BITSET_TEST(state->dynamic,
                          MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE)))
            key->assembly_flags |= KK_VS_RESTART_TOPOLOGY;
      }
   }
   if (!key->dynamic_vi)
      key->vi = *state->vi;
}

#include "kk_native_blend.h"

struct kk_fs_key {
   VkFormat color_formats[MESA_VK_MAX_COLOR_ATTACHMENTS];
   struct vk_color_blend_state color_blend;
   struct vk_depth_stencil_state ds;
   uint32_t rasterization_samples;
   uint16_t static_sample_mask;
   bool sample_shading_enable;
   bool alpha_to_coverage_enable;
   bool alpha_to_one_enable;
   uint8_t dynamic_multisample;
   bool has_depth;
   bool has_stencil;
   bool dynamic_input_attachment_map;
   uint8_t depth_input_att;
   uint8_t stencil_input_att;
   /* Native color input reads are lowered to the color attachments this map
    * selects, so shaders with different static maps differ. */
   uint8_t input_color_map[MESA_VK_MAX_COLOR_ATTACHMENTS];
   uint8_t input_color_attachment_count;
   bool custom_resolve;
   bool tile_resolve;
   bool ms_input_fetch;
   bool native_blend;
   bool native_multisample_alpha;
   /* gather_graphics_pipeline_create_info builds the native pipeline's
    * attachment formats from these, so equal keys need equal attachments,
    * not only the presence of depth and stencil. */
   VkFormat depth_format;
   VkFormat stencil_format;
   uint32_t color_attachment_count;
   uint8_t color_map[MESA_VK_MAX_COLOR_ATTACHMENTS];
   bool fdm_frag_coord;
};

static inline uint8_t
kk_get_logical_color_att_index(const struct vk_graphics_pipeline_state *state,
                               uint8_t i);
static bool
kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled);

static void
kk_populate_fs_key(struct kk_fs_key *key,
                   const struct vk_graphics_pipeline_state *state)
{
   memset(key, 0, sizeof(*key));

   /* Required since we [de]serialize blend, and render target swizzle for
    * non-native formats */
   if (state->rp)
      memcpy(key->color_formats, state->rp->color_attachment_formats,
             sizeof(key->color_formats));

   if (has_static_depth_stencil_state(state))
      key->ds = *(state->ds);

   /* Blend state gets [de]serialized, so we need to hash it */
   if (state->cb)
      key->color_blend = *(state->cb);

   if (state->ms) {
      key->rasterization_samples = state->ms->rasterization_samples;
      key->static_sample_mask = state->ms->sample_mask;
      key->sample_shading_enable = state->ms->sample_shading_enable;
      key->alpha_to_coverage_enable = state->ms->alpha_to_coverage_enable;
      key->alpha_to_one_enable = state->ms->alpha_to_one_enable;
   }

   key->dynamic_multisample =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) |
      (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) << 1) |
      (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) << 2);

   /* Depth writes are removed unless there's an actual attachment */
   key->has_depth = state->rp &&
      state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   key->has_stencil = state->rp &&
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;

   /* Values that modify if a forced depth is present or not */
   key->depth_input_att =
      state->ial ? state->ial->depth_att : MESA_VK_ATTACHMENT_NO_INDEX;
   key->stencil_input_att =
      state->ial ? state->ial->stencil_att : MESA_VK_ATTACHMENT_NO_INDEX;
   key->dynamic_input_attachment_map =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);
   key->custom_resolve = state->rp && state->rp->custom_resolve;
   key->tile_resolve = key->custom_resolve && KK_EXPERIMENTAL(TILE_RESOLVE);
   key->ms_input_fetch = KK_EXPERIMENTAL(MS_INPUT_FETCH);
   key->native_blend = kk_native_blend_supported(state);
   key->native_multisample_alpha =
      kk_native_multisample_alpha(state, UINT64_MAX);
   if (state->ial) {
      memcpy(key->input_color_map, state->ial->color_map,
             sizeof(key->input_color_map));
      key->input_color_attachment_count = state->ial->color_attachment_count;
   }
   key->fdm_frag_coord =
      debug_get_bool_option("KK_METAL_FOVEATION", false) ||
      (KK_EXPERIMENTAL(FDM_RATE) &&
       ((state->pipeline_flags &
         VK_PIPELINE_CREATE_2_RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_BIT_EXT) ||
        (kk_implicit_fdm_enabled() &&
         !debug_get_bool_option("KK_IMPLICIT_NO_FRAGCOORD", false))));

   if (state->rp) {
      key->depth_format = state->rp->depth_attachment_format;
      key->stencil_format = state->rp->stencil_attachment_format;
      key->color_attachment_count = state->rp->color_attachment_count;
   }
   for (uint8_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++)
      key->color_map[i] = kk_get_logical_color_att_index(state, i);
}

static kk_feature_key
kk_make_feature_key(const struct vk_features *feats,
                    const struct kk_physical_device *pdev)
{
   kk_feature_key key = 0;
   if (feats->deviceGeneratedCommands || feats->drawIndirectCount)
      key |= BITFIELD_BIT(KK_FEAT_DGC_REPLAY);
   if (feats->depthBounds)
      key |= BITFIELD_BIT(KK_FEAT_DEPTH_BOUNDS);
   if (feats->fragmentShaderPixelInterlock)
      key |= BITFIELD_BIT(KK_FEAT_PIXEL_ENVELOPE);
   if (feats->pipelineFragmentShadingRate || feats->primitiveFragmentShadingRate ||
       feats->attachmentFragmentShadingRate)
      key |= BITFIELD_BIT(KK_FEAT_FRAGMENT_SHADING_RATE);
   if (feats->customBorderColors)
      key |= BITFIELD_BIT(KK_FEAT_CUSTOM_BORDER);
   /* Cache entries with a replay input cannot alias entries without it.
    * This bit changes serialization only; the guard bit is selected on use. */
   if (feats->shaderOutputLayer || feats->multiview)
      key |= BITFIELD_BIT(KK_FEAT_POLY_LAYER_REPLAY);
   if (feats->sparseResidencyBuffer || feats->sparseResidencyImage3D) key |= BITFIELD_BIT(KK_FEAT_SPARSE_REPLAY);
   if (feats->shaderStorageImageMultisample)
      key |= BITFIELD_BIT(KK_FEAT_WRITABLE_MSAA);
   if (feats->nullDescriptor)
      key |= BITFIELD_BIT(KK_FEAT_NULL_DESCRIPTOR);
   if (feats->nonSeamlessCubeMap)
      key |= BITFIELD_BIT(KK_FEAT_NON_SEAMLESS_CUBE);
   if (feats->samplerFilterMinmax)
      key |= BITFIELD_BIT(KK_FEAT_SAMPLER_MINMAX);
   /* Emulated in shader on M5 and below */
   if (feats->minLod && pdev->info.gpu_apple_family < 11)
      key |= BITFIELD_BIT(KK_FEAT_IMAGE_VIEW_MIN_LOD);
   if (feats->imageSlicedViewOf3D)
      key |= BITFIELD_BIT(KK_FEAT_SLICED_3D);
   /* Individual queried compressed formats remain usable without enabling
    * a family-wide guarantee. Actual shader types gate the preparation walks. */
   key |= BITFIELD_BIT(KK_FEAT_LAYERED_BLOCK_VIEWS);
   if (feats->maintenance11)
      key |= BITFIELD_BIT(KK_FEAT_IMAGE_ARRAY_ALIAS);
   if (feats->sparseBinding)
      key |= BITFIELD_BIT(KK_FEAT_SPARSE_IMAGE_QUERY);
   if (feats->pipelineStatisticsQuery)
      key |= BITFIELD_BIT(KK_FEAT_PIPELINE_STATISTICS);
   if (feats->transformFeedback || feats->primitivesGeneratedQuery ||
       feats->pipelineStatisticsQuery)
      key |= BITFIELD_BIT(KK_FEAT_GEOMETRY_REPORTS);
   if (feats->meshShaderQueries || feats->pipelineStatisticsQuery)
      key |= BITFIELD_BIT(KK_FEAT_MESH_QUERIES);
   return key;
}

/* Mesh MSL carries the point reader only when the pipeline's polygon mode can
 * be POINT: absent rasterization state, a static POINT or a dynamic mode. */
static bool
kk_mesh_point_possible(const struct vk_graphics_pipeline_state *state)
{
   return !state || !state->rs ||
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE) ||
          state->rs->polygon_mode == VK_POLYGON_MODE_POINT;
}

/* Dynamic or absent rasterization state keeps the first-vertex order.
 * Fragment barycentric and per-vertex users keep it as well (compile options). */
static bool
kk_mesh_static_provoking_last(const struct vk_graphics_pipeline_state *state)
{
   return state && state->rs &&
          !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX) &&
          state->rs->provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
}

static bool
kk_mesh_dynamic_provoking(const struct vk_graphics_pipeline_state *state)
{
   return state && BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX);
}

static void
kk_hash_graphics_state(struct vk_physical_device *device,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *enabled_features,
                       VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct kk_physical_device *pdev =
      container_of(device, struct kk_physical_device, vk);

   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

   if (stages & VK_SHADER_STAGE_VERTEX_BIT) {
      struct kk_vs_key key;
      kk_populate_vs_key(&key, state, enabled_features->fragmentShaderBarycentric);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
   }

   if (stages & VK_SHADER_STAGE_FRAGMENT_BIT) {
      struct kk_fs_key key;
      kk_populate_fs_key(&key, state);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));

      const uint32_t view_mask = state->mv ? state->mv->view_mask : 0;
      _mesa_blake3_update(&blake3_ctx, &view_mask, sizeof(view_mask));
   }

   /* Vertex and fragment lowering add depth clip and clamp emulation by
    * whether the rasterization state lets both be disabled or both be
    * enabled, so that answer is part of every graphics stage's key. */
   if (state && (stages & (VK_SHADER_STAGE_ALL_GRAPHICS |
                           VK_SHADER_STAGE_TASK_BIT_EXT |
                           VK_SHADER_STAGE_MESH_BIT_EXT))) {
      const uint32_t clip_clamp_key[] = {
         0x44434c50u,
         kk_is_possible_both_depth_clip_clamp(state, false),
         kk_is_possible_both_depth_clip_clamp(state, true),
      };
      _mesa_blake3_update(&blake3_ctx, clip_clamp_key, sizeof(clip_clamp_key));
   }

   /* An absent library substate is not an explicit zero-valued substate.
    * Tag only incomplete shader partitions; complete pipeline keys keep
    * their existing byte stream, including ordinary Mesh without VI/IA. */
   const bool partial_vertex = (stages & VK_SHADER_STAGE_VERTEX_BIT) &&
      state && !state->ia &&
      !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   const bool partial_fragment = (stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
      state && (!state->rp || !state->mv || !state->rs);
   if (partial_vertex || partial_fragment) {
      const uint32_t presence[] = {0x47504c31u,
         !!state->vi | (!!state->ia << 1) | (!!state->rs << 2) |
         (!!state->rp << 3) | (!!state->mv << 4) | (!!state->ms << 5) |
         (!!state->ds << 6) | (!!state->cb << 7)};
      _mesa_blake3_update(&blake3_ctx, presence, sizeof(presence));
   }

   /* Mesh index order follows a static last-vertex provoking mode, or is
    * selected at draw time for a dynamic one. Other keys are unchanged. */
   if ((stages & VK_SHADER_STAGE_MESH_BIT_EXT) && kk_mesh_static_provoking_last(state)) {
      const uint32_t mesh_provoking_key = 0x4d50564cu;
      _mesa_blake3_update(&blake3_ctx, &mesh_provoking_key, sizeof(mesh_provoking_key));
   }
   if ((stages & VK_SHADER_STAGE_MESH_BIT_EXT) && kk_mesh_dynamic_provoking(state)) {
      const uint32_t mesh_provoking_key = 0x4d505644u;
      _mesa_blake3_update(&blake3_ctx, &mesh_provoking_key, sizeof(mesh_provoking_key));
   }

   if ((stages & VK_SHADER_STAGE_MESH_BIT_EXT) && kk_mesh_point_possible(state)) {
      const uint32_t mesh_point_reader = 0x4d505452u;
      _mesa_blake3_update(&blake3_ctx, &mesh_point_reader, sizeof(mesh_point_reader));
   }

   if (state && state->mv && state->mv->view_mask &&
       (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT)) {
      const uint32_t mesh_view_transport = 0x4d565750u;
      _mesa_blake3_update(&blake3_ctx, &mesh_view_transport, sizeof(mesh_view_transport));
   }

   /* Pre-raster multiview also changes shaders without an FS. Keep
    * ordinary no-multiview keys unchanged. */
   if (!(stages & VK_SHADER_STAGE_FRAGMENT_BIT) && state && state->mv &&
       state->mv->view_mask)
      _mesa_blake3_update(&blake3_ctx, &state->mv->view_mask,
                          sizeof(state->mv->view_mask));

   /* Without a fragment stage the pipeline links an empty one, and its last
    * pre-raster shader holds the native render pipeline and depth/stencil
    * state built from the render pass, depth/stencil, blend and multisample
    * state. Key that state as for an application fragment stage, so pipelines
    * that share pre-raster code never share another pipeline's state. */
   if (!(stages & VK_SHADER_STAGE_FRAGMENT_BIT) && state && state->rp) {
      struct kk_fs_key key;
      kk_populate_fs_key(&key, state);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
   }

   const uint32_t feature_key[] = {
      (KK_SHADER_INFO_CACHE_VERSION << 16) | KK_FEAT_COUNT,
      sizeof(struct kk_shader_info),
      offsetof(struct kk_per_draw_data, geometry_statistics),
      KK_STATISTICS_SHADER_ABI,
      kk_make_feature_key(enabled_features, pdev),
   };
   _mesa_blake3_update(&blake3_ctx, &feature_key, sizeof(feature_key));
   const bool layer_alias = kk_poly_layer_alias_possible(state, enabled_features);
   _mesa_blake3_update(&blake3_ctx, &layer_alias, sizeof(layer_alias));
   if ((enabled_features->pipelineFragmentShadingRate ||
        enabled_features->primitiveFragmentShadingRate ||
        enabled_features->attachmentFragmentShadingRate) && state) {
      const uint32_t fsr_key[] = {
         0x46535231, state->fsr ? state->fsr->fragment_size.width : 0,
         state->fsr ? state->fsr->fragment_size.height : 0,
         state->fsr ? state->fsr->combiner_ops[0] : 0,
         state->fsr ? state->fsr->combiner_ops[1] : 0,
         BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_FSR),
         !!(state->pipeline_flags &
            VK_PIPELINE_CREATE_2_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR),
         state->shader_stages,
         state->rs ? state->rs->conservative_mode : 0,
         state->ms ? state->ms->sample_locations_enable : 0,
      };
      _mesa_blake3_update(&blake3_ctx, fsr_key, sizeof(fsr_key));
   }
   if (kk_conservative_possible(state)) {
      uint32_t conservative = BITFIELD_BIT(KK_FEAT_CONSERVATIVE_RASTER);
      _mesa_blake3_update(&blake3_ctx, &conservative, sizeof(conservative));
   }
   /* Dynamic depth/stencil state leaves the bounds enable out of the FS key;
    * a transaction pipeline must not alias its native sibling, and one with
    * a dynamic enable (which owns an ordinary route) must not alias one with
    * a static enable. */
   if (kk_depth_bounds_selected(container_of(device, struct kk_physical_device, vk),
                                enabled_features, state)) {
      const uint32_t bounds[] = {
         BITFIELD_BIT(KK_FEAT_DEPTH_BOUNDS),
         BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE),
      };
      _mesa_blake3_update(&blake3_ctx, bounds, sizeof(bounds));
   }

   /* Serialized producer topology is pipeline state, including when the
    * same shader body is reused by different raster classes. Mesh pipelines
    * have no input assembly, but their fragment variants follow the same
    * polygon and line modes; a Mesh marker takes the topology's place. */
   if (state && state->rs &&
       (state->ia || (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT))) {
      const uint32_t raster_key[] = {
         state->ia ? state->ia->primitive_topology : 0x4d455348u /* MESH */,
         state->rs->polygon_mode, state->rs->line.mode,
         BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE),
         BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_LINE_MODE),
      };
      _mesa_blake3_update(&blake3_ctx, raster_key, sizeof(raster_key));
      if (kk_wide_line_possible(state)) {
         bool dynamic_width = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_LINE_WIDTH);
         bool dynamic_stipple = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_LINE_STIPPLE_ENABLE);
         float width = dynamic_width ? 0 : kk_polygon_line_width(state->rs->line.width);
         const uint32_t line_key[] = {dynamic_width, dynamic_stipple,
            dynamic_stipple ? 0 : state->rs->line.stipple.enable};
         _mesa_blake3_update(&blake3_ctx, &width, sizeof(width));
         _mesa_blake3_update(&blake3_ctx, line_key, sizeof(line_key));
      }
   }

   /* Representation changes whether a Poly raster pipeline is required.
    * Keep ordinary pipeline cache keys while separating controlled pipelines. */
   uint8_t depth_bias_control = kk_depth_bias_control_flags(
      enabled_features->depthBiasControl,
      enabled_features->leastRepresentableValueForceUnormRepresentation ||
         enabled_features->floatRepresentation, state);
   if (depth_bias_control) {
      const uint32_t representation_key[] = {0x44424332, depth_bias_control};
      _mesa_blake3_update(&blake3_ctx, representation_key, sizeof(representation_key));
   }
   _mesa_blake3_final(&blake3_ctx, blake3_out);
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
   const struct vk_shader_compile_info *info;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state, uint32_t set, uint32_t binding,
                        uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   if (set == VK_NIR_YCBCR_SET_IMMUTABLE_SAMPLERS) {
      assert(state->info && binding < state->info->embedded_sampler_count);
      const struct vk_sampler_state *sampler = &state->info->embedded_samplers[binding];
      return sampler->has_ycbcr_conversion ? &sampler->ycbcr_conversion : NULL;
   }
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct kk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->array_size - 1);

   const struct kk_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   return sampler && sampler->vk.ycbcr_conversion
             ? &sampler->vk.ycbcr_conversion->state
             : NULL;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static bool
kk_nir_swizzle_fragment_output(nir_builder *b, nir_intrinsic_instr *intrin,
                               void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output &&
       intrin->intrinsic != nir_intrinsic_load_output &&
       intrin->intrinsic != nir_intrinsic_load_tile_image)
      return false;

   unsigned slot = nir_intrinsic_io_semantics(intrin).location;
   if (slot < FRAG_RESULT_DATA0)
      return false;

   const struct vk_graphics_pipeline_state *state =
      (const struct vk_graphics_pipeline_state *)data;
   VkFormat vk_format =
      state->rp->color_attachment_formats[slot - FRAG_RESULT_DATA0];
   if (vk_format == VK_FORMAT_UNDEFINED)
      return false;

   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const struct kk_va_format *supported_format = kk_get_va_format(format);

   /* Check if we have to apply any swizzle */
   if (!supported_format->is_native) {
      unsigned channel_unswizzle[] = {
         supported_format->unswizzle.red, supported_format->unswizzle.green,
         supported_format->unswizzle.blue, supported_format->unswizzle.alpha};

      if (intrin->intrinsic == nir_intrinsic_store_output) {
         unsigned channel_swizzle[4] = {0u};
         for (uint32_t i = 0u; i < 4; ++i)
            channel_swizzle[channel_unswizzle[i]] = i;

         b->cursor = nir_before_instr(&intrin->instr);
         nir_def *to_replace = intrin->src[0].ssa;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_swizzle,
                                         to_replace->num_components);
         nir_src_rewrite(&intrin->src[0], swizzled);
      } else {
         b->cursor = nir_after_instr(&intrin->instr);
         nir_def *to_replace = &intrin->def;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_unswizzle,
                                         to_replace->num_components);
         nir_def_rewrite_uses_after(to_replace, swizzled);
      }
      return true;
   }

   return false;
}

static bool
kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled)
{
   bool dyn_clamp =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);
   bool dyn_clip =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE);

   /* If rasterization state is null, clamp must be dynamic, and clip must be
    * inverted from clamp if not also dynamic. Thus, they cannot match unless
    * both are dynamic. */
   if (!state->rs)
      return dyn_clamp && dyn_clip;

   /* If clip is static and inverted from clamp, they can never be the same */
   if (!dyn_clip &&
       state->rs->depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP)
      return false;

   /* Need to account for:
    * - Both are dynamic
    * - Both are static and match the desired value
    * - One is dynamic and the other is static and matches the desired value
    */
   bool static_clamp_match = state->rs->depth_clamp_enable == enabled;
   bool static_clip_match =
      vk_rasterization_state_depth_clip_enable(state->rs) == enabled;
   return (dyn_clamp || static_clamp_match) && (dyn_clip || static_clip_match);
}

static bool
kk_native_vbo_input_slot(UNUSED nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   const uint64_t mask = *(const uint64_t *)data;
   const unsigned location = nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0;
   assert(location < KK_MAX_ATTRIBS && (mask & BITFIELD64_BIT(location)));
   const unsigned slot = util_bitcount64(mask & BITFIELD64_MASK(location));
   if (nir_intrinsic_base(intr) == slot)
      return false;
   nir_intrinsic_set_base(intr, slot);
   return true;
}

static void
kk_lower_vs_vbo_mask(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
                     const struct vk_pipeline_robustness_state *rs,
                     uint64_t attribs_read)
{
   assert(!(nir->info.inputs_read & BITFIELD64_MASK(VERT_ATTRIB_GENERIC0)) &&
          "Fixed-function attributes not used in Vulkan");
   NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
   /* the shader_out portion of this is load-bearing even for tess eval */
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   bool robustness2 =
      rs->vertex_inputs ==
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
   uint64_t stage_inputs = nir->info.inputs_read >> VERT_ATTRIB_GENERIC0;
   assert((stage_inputs & ~attribs_read) == 0);
   /* Root entries are packed using the owning linked shader's mask. A native
    * alternative can use fewer inputs, but must keep those same root slots. */
   if (stage_inputs != attribs_read)
      nir_shader_intrinsics_pass(nir, kk_native_vbo_input_slot,
                                 nir_metadata_all, &attribs_read);
   if (!kk_vi_is_static(state)) {
      NIR_PASS(_, nir, kk_nir_lower_vbo, NULL, robustness2);
      return;
   }

   struct kk_attribute attributes[KK_MAX_ATTRIBS] = {};
   u_foreach_bit(i, state->vi->attributes_valid & attribs_read) {
      const struct vk_vertex_attribute_state *attr = &state->vi->attributes[i];
      assert(state->vi->bindings_valid & BITFIELD_BIT(attr->binding));
      const struct vk_vertex_binding_state *binding =
         &state->vi->bindings[attr->binding];

      /* nir_assign_io_var_locations compacts vertex inputs, eliminating
       * unused inputs. We need to do the same here to match the locations.
       */
      unsigned slot = util_bitcount64(attribs_read & BITFIELD_MASK(i));
      attributes[slot].divisor = binding->divisor;
      attributes[slot].binding = attr->binding;
      attributes[slot].format = vk_format_to_pipe_format(attr->format);
      attributes[slot].buf = attr->binding;
      attributes[slot].instanced =
         binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   }
   NIR_PASS(_, nir, kk_nir_lower_vbo, attributes, robustness2);
}

static void
kk_lower_vs_vbo(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
                const struct vk_pipeline_robustness_state *rs)
{
   kk_lower_vs_vbo_mask(nir, state, rs,
      nir->info.inputs_read >> VERT_ATTRIB_GENERIC0);
}

/* Lowering for the stage which ends up as the vertex stage on hardware */
static void
kk_lower_hw_vs_position(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
               bool is_point)
{
   if (is_point)
      NIR_PASS(_, nir, msl_ensure_vertex_point_size_output);
   else
      nir_shader_intrinsics_pass(nir, msl_nir_vs_remove_point_size_write,
                                 nir_metadata_control_flow, NULL);

   NIR_PASS(_, nir, msl_ensure_vertex_position_output);
   NIR_PASS(_, nir, nir_lower_clip_halfz_dynamic);

   /* In any situation where both clip and clamp can be disabled, we need to
    * add viewport Z transform emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, false))
      NIR_PASS(_, nir, msl_nir_lower_vs_disabled_depth_clamp_clip);
}

static void
kk_lower_hw_vs(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
               bool is_point)
{
   kk_lower_hw_vs_position(nir, state, is_point);
   NIR_PASS(_, nir, msl_nir_vs_io_types);
}

static inline uint8_t
kk_get_logical_color_att_index(const struct vk_graphics_pipeline_state *state,
                               uint8_t i)
{
   return (state->cal) ? state->cal->color_map[i] : i;
}

static void
kk_lower_fs_blend(nir_shader *nir,
                  const struct vk_graphics_pipeline_state *state, bool native)
{
   nir_lower_blend_options opts = {
      .scalar_blend_const = false,
      .logicop_enable = state->cb->logic_op_enable,
      .logicop_func = vk_logic_op_to_pipe(state->cb->logic_op),
   };

   uint8_t unused_outputs = nir->info.outputs_written >> FRAG_RESULT_DATA0;
   static_assert(ARRAY_SIZE(opts.rt) == 8, "max RTs out of sync");
   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      opts.rt[i].format = PIPE_FORMAT_NONE;
   }

   /* Only declared physical attachments have formats to map. Identity
    * entries beyond this range may alias a live remapped output and must not
    * overwrite its format before unused-output removal. */
   for (unsigned i = 0; i < state->rp->color_attachment_count; ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
         continue;
      }

      nir_lower_blend_rt *rt = &opts.rt[logical_index];

      const struct vk_color_blend_attachment_state *att =
         &state->cb->attachments[i];
      rt->format =
         vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      /* Blend equations operate on logical RGBA. Trimming an A8 target to
       * one component would retain red and discard alpha. */
      if (rt->format == PIPE_FORMAT_A8_UNORM)
         rt->format = PIPE_FORMAT_R8G8B8A8_UNORM;
      if (rt->format != PIPE_FORMAT_NONE)
         unused_outputs &= ~BITFIELD_BIT(logical_index);
      rt->colormask = att->write_mask;

      if (!att->blend_enable) {
         rt->rgb.src_factor = rt->alpha.src_factor = PIPE_BLENDFACTOR_ONE;
         rt->rgb.dst_factor = rt->alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;
         rt->rgb.func = rt->alpha.func = PIPE_BLEND_ADD;
      } else if (att->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         rt->advanced_blend = true;
         rt->blend_mode = vk_advanced_blend_op_to_pipe(att->color_blend_op);
         rt->src_premultiplied = att->src_premultiplied;
         rt->dst_premultiplied = att->dst_premultiplied;
         rt->overlap = vk_blend_overlap_to_pipe(att->blend_overlap);

         /* Unused by runtime and not supported */
         assert(!att->clamp_results);
      } else {
         rt->rgb.src_factor =
            vk_blend_factor_to_pipe(att->src_color_blend_factor);
         rt->rgb.dst_factor =
            vk_blend_factor_to_pipe(att->dst_color_blend_factor);
         rt->rgb.func = vk_blend_op_to_pipe(att->color_blend_op);

         rt->alpha.src_factor =
            vk_blend_factor_to_pipe(att->src_alpha_blend_factor);
         rt->alpha.dst_factor =
            vk_blend_factor_to_pipe(att->dst_alpha_blend_factor);
         rt->alpha.func = vk_blend_op_to_pipe(att->alpha_blend_op);
      }
   }
   /* Undefined pipeline formats discard stores even when a pass binds a
    * real attachment there. Remove them before Metal types the outputs. */
   if (unused_outputs)
      nir_shader_intrinsics_pass(nir, kk_discard_unused_color,
                                 nir_metadata_control_flow, &opts);
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   if (native)
      nir_shader_intrinsics_pass(nir, kk_discard_second_source,
                                 nir_metadata_control_flow, NULL);
   else
      NIR_PASS(_, nir, nir_lower_blend, &opts);
}

static bool
lower_subpass_dim(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
   else
      return false;

   return true;
}

#include "kk_dynamic_multisample.h"

#include "kk_polygon_nir.h"
#include "kk_interlock_source_nir.h"
#include "kk_interlock_shader.h"

static void
kk_finish_fs_invocation_workarounds(struct kk_device *dev, nir_shader *nir)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   /* KK_WORKAROUND_5 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(5)))
      NIR_PASS(_, nir, msl_nir_fake_guard_for_discards);
   /* KK_WORKAROUND_4 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(4))) {
      NIR_PASS(_, nir, nir_lower_helper_writes, true);
   }
}

static bool
kk_lower_full_rate_fdm(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const uint32_t *invocations = data;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_frag_size:
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def_replace(&intrin->def, nir_imm_ivec2(b, 1, 1));
      return true;
   case nir_intrinsic_load_frag_invocation_count:
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def_replace(&intrin->def, nir_imm_int(b, *invocations));
      return true;
   default:
      return false;
   }
}

static bool
kk_is_frag_coord(const nir_instr *instr, UNUSED const void *data)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_frag_coord;
}

static nir_def *
kk_fdm_screen_position(nir_builder *b, nir_def *physical)
{
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *addr = nir_build_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, root,
                   offsetof(struct kk_root_descriptor_table, fdm_rate_params)),
      .align_mul = 8);

   nir_push_if(b, nir_ine_imm(b, addr, 0));
   nir_def *screen = nir_rate_map_physical_to_screen_kk(
      b, nir_iadd_imm(b, addr, KK_RATE_PARAMS_HEADER_B), physical,
      nir_load_layer_id(b));
   nir_pop_if(b, NULL);
   return nir_if_phi(b, screen, physical);
}

static nir_def *
kk_lower_fdm_frag_coord(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   nir_def *phys = &nir_instr_as_intrinsic(instr)->def;
   nir_def *screen = kk_fdm_screen_position(b, nir_channels(b, phys, 0x3));
   return nir_vec4(b, nir_channel(b, screen, 0), nir_channel(b, screen, 1),
                   nir_channel(b, phys, 2), nir_channel(b, phys, 3));
}

struct kk_implicit_sample_gradients {
   nir_function_impl *impl;
   nir_def *rate;
};

static bool
kk_lower_implicit_sample_gradients(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb) ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_shadow || tex->is_sparse)
      return false;

   struct kk_implicit_sample_gradients *ctx = data;
   if (ctx->impl != b->impl) {
      b->cursor = nir_before_impl(b->impl);
      nir_def *physical = nir_channels(b, nir_load_frag_coord(b), 0x3);
      nir_def *screen = kk_fdm_screen_position(b, physical);
      nir_def *span_x = nir_fabs(b, nir_ddx(b, nir_channel(b, screen, 0)));
      nir_def *span_y = nir_fabs(b, nir_ddy(b, nir_channel(b, screen, 1)));
      nir_def *span = nir_vec2(b, span_x, span_y);
      ctx->impl = b->impl;
      ctx->rate = nir_frcp(b, nir_fmax(b, span, nir_imm_float(b, 1.0f)));
   }

   b->cursor = nir_before_instr(&tex->instr);
   int coord_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   assert(coord_index >= 0);
   nir_def *coord = nir_f2f32(b, nir_channels(b, tex->src[coord_index].src.ssa, 0x3));
   nir_def *scale_x = nir_channel(b, ctx->rate, 0);
   nir_def *scale_y = nir_channel(b, ctx->rate, 1);
   nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
   if (bias) {
      nir_def *scale = nir_fexp2(b, nir_f2f32(b, bias));
      scale_x = nir_fmul(b, scale_x, scale);
      scale_y = nir_fmul(b, scale_y, scale);
   }

   tex->op = nir_texop_txd;
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, nir_fmul(b, nir_ddx(b, coord), scale_x));
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, nir_fmul(b, nir_ddy(b, coord), scale_y));
   return true;
}

static void
kk_lower_fs(struct kk_device *dev, nir_shader *nir,
            const struct vk_graphics_pipeline_state *state, bool depth_bounds)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   nir->info.fs.uses_sample_shading |=
      state->ms && state->ms->sample_shading_enable;

   uint32_t fdm_invocations = 1;
   if (nir->info.fs.uses_sample_shading && state->ms &&
       state->ms->rasterization_samples > 1)
      fdm_invocations = state->ms->rasterization_samples;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_lower_full_rate_fdm,
            nir_metadata_control_flow, &fdm_invocations);

   if ((kk_line_effects_possible(state) ||
        (state && state->rs && (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT))) &&
       (state->rs->line.mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH ||
        BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_LINE_MODE)))
      nir_shader_intrinsics_pass(nir, kk_line_alpha, nir_metadata_control_flow, NULL);

   kk_line_lower_pure_early(nir, state);

   const bool pixel_envelope = depth_bounds ||
      (dev->vk.enabled_features.fragmentShaderPixelInterlock &&
       kk_interlock_multisample_pipeline(state) && kk_interlock_pixel_shader(nir));
   /* Envelope output processing applies these shared passes per sample,
    * after the original pixel-frequency body has executed only once. */
   if (!pixel_envelope &&
       !kk_native_multisample_alpha(state, nir->info.outputs_written))
      kk_lower_multisample_alpha(nir, state);

   /* msl_nir_lower_sample_shading needs to go before blending since
    * nir_lower_blend will always set uses_sample_shading to true if there's any
    * output read. I believe we do not need to lower it always, that is why it
    * goes here but need to double check. */
   if (nir->info.fs.uses_sample_shading)
      NIR_PASS(_, nir, msl_nir_lower_sample_shading);

   if (!pixel_envelope && state->cb)
      kk_lower_fs_blend(nir, state, kk_native_blend_supported(state));

   enum pipe_format rts[MAX_DRAW_BUFFERS] = {PIPE_FORMAT_NONE};
   const struct vk_render_pass_state *rp = state->rp;
   for (uint32_t i = 0u; i < rp->color_attachment_count; ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         rts[logical_index] =
            vk_format_to_pipe_format(rp->color_attachment_formats[i]);
      }
   }

   NIR_PASS(_, nir, msl_nir_fs_force_output_signedness, rts);

   if (state->rp->depth_attachment_format == VK_FORMAT_UNDEFINED ||
       nir->info.fs.early_fragment_tests) {
      NIR_PASS(_, nir, msl_nir_fs_remove_depth_write);
   }

   /* In any situation where both clip and clamp can be enabled, we need to
    * add clamp emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, true))
      NIR_PASS(_, nir, msl_nir_lower_fs_combined_depth_clamp_clip);

   /* Input attachments are treated as 2D textures. Fixes sampler dimension */
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_subpass_dim, nir_metadata_all,
            NULL);

   /* Swizzle non-native formats' outputs */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_nir_swizzle_fragment_output,
            nir_metadata_control_flow, (void *)state);

   if (!pixel_envelope && kk_fs_has_sample_mask(state)) {

      /* KK_WORKAROUND_7 */
      if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(7))) {
         if (!nir->info.fs.early_fragment_tests) {
            nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
            nir_builder b = nir_builder_at(nir_after_impl(entrypoint));

            nir_def *sample_id = nir_load_sample_id(&b);
            nir_def *sample_bit = nir_ishl(&b, nir_imm_int(&b, 1), sample_id);
            nir_def *sample_mask_bit =
               nir_iand(&b, nir_load_sample_mask_in(&b), sample_bit);
            nir_discard_if(&b, nir_ieq_imm(&b, sample_mask_bit, 0u));
         }
      }
      kk_lower_sample_mask(nir, state);
   }
   /* Check https://github.com/KhronosGroup/Vulkan-Portability/issues/54 for
    * explanation on why we need this. */
   else if (nir->info.fs.needs_full_quad_helper_invocations ||
            nir->info.fs.needs_coarse_quad_helper_invocations ||
            (dev->vk.enabled_features.fragmentShaderBarycentric &&
             fs_needs_unmerged_triangles(nir))) {
      struct kk_physical_device *pdev = kk_device_physical(dev);

      /* Metal by default merges triangles which results in incorrect edges, see
       * mentioned issue above. The issue is that if we disable them through
       * writing to the sample mask, then derivatives are broken for multisample
       * rendering in M1 and M2 with macOS 26. This bug is fixed in macOS 27.
       *
       * This is why we are choosing the lesser evil which is incorrect edges
       * for multisampled rendering. Since CTS does not have tests for the edge
       * case with multisample, we get a clean run. This does not mean we are
       * Vulkan conformant with macOS26 for M1 and M2.
       */
      bool ms_bug_present = !ns_is_os_version_at_least(27, 0, 0) &&
                            (pdev->info.gpu_apple_family == 7 ||
                             pdev->info.gpu_apple_family == 8) &&
                            state->ms && state->ms->rasterization_samples > 1;
      if (!ms_bug_present)
         NIR_PASS(_, nir, msl_disable_triangle_merge);
   }

   kk_finish_fs_invocation_workarounds(dev, nir);
}

static bool
kk_fs_reads_ds_input_attachment(const nir_shader *nir, uint32_t depth_att,
                                uint32_t stencil_att, bool indices_known)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_image_deref_depth_input_attachment_load:
            case nir_intrinsic_image_deref_stencil_input_attachment_load:
               return true;
            case nir_intrinsic_image_deref_input_attachment_load: {
               if (!indices_known || !nir_src_is_const(intr->src[3]))
                  return true;
               const uint32_t idx =
                  nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[3]);
               if (idx == depth_att || idx == stencil_att)
                  return true;
               break;
            }
            default:
               break;
            }
         }
      }
   }

   return false;
}

static bool
kk_fs_needs_forced_depth_write(const nir_shader *nir,
                               const struct vk_graphics_pipeline_state *state)
{
   const struct vk_input_attachment_location_state *ial = state->ial;
   if (ial == NULL)
      return false;

   const bool has_depth_ia =
      state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->depth_att != MESA_VK_ATTACHMENT_NO_INDEX;
   const bool has_stencil_ia =
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->stencil_att != MESA_VK_ATTACHMENT_NO_INDEX;

   if (!has_depth_ia && !has_stencil_ia)
      return false;

   if (has_static_depth_stencil_state(state)) {
      const struct vk_depth_stencil_state *ds = state->ds;

      const bool writes_depth =
         has_depth_ia && ds->depth.test_enable && ds->depth.write_enable;
      const bool writes_stencil =
         has_stencil_ia && ds->stencil.test_enable &&
         ds->stencil.write_enable &&
         (ds->stencil.front.write_mask | ds->stencil.back.write_mask);

      if (!writes_depth && !writes_stencil)
         return false;
   }

   const uint32_t depth_att =
      has_depth_ia ? ial->depth_att : NIR_VARIABLE_NO_INDEX;
   const uint32_t stencil_att =
      has_stencil_ia ? ial->stencil_att : NIR_VARIABLE_NO_INDEX;

   const bool indices_known =
      !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);

   return kk_fs_reads_ds_input_attachment(nir, depth_att, stencil_att,
                                          indices_known);
}

/* The attachment an input attachment index names in a custom resolve: a colour
 * attachment, KK_MAX_RTS for depth, KK_MAX_RTS + 1 for stencil, or -1. */
static int
kk_custom_resolve_input_slot(const struct vk_input_attachment_location_state *ial,
                             uint32_t index)
{
   if (ial == NULL)
      return index < KK_MAX_RTS ? (int)index : -1;

   if (ial->depth_att == index)
      return KK_MAX_RTS;
   if (ial->stencil_att == index)
      return KK_MAX_RTS + 1;

   if (ial->color_attachment_count == MESA_VK_COLOR_ATTACHMENT_COUNT_UNKNOWN)
      return index < KK_MAX_RTS ? (int)index : -1;

   for (uint32_t i = 0; i < ial->color_attachment_count && i < KK_MAX_RTS; i++) {
      if (ial->color_map[i] == index)
         return i;
   }
   return -1;
}

/* Texture backend flags that tell the tile variant which attachment a custom
 * resolve reads: its slot plus one. KK_SAMPLE_* stays below these bits. */
#define KK_TILE_SLOT_SHIFT 24
#define KK_TILE_SLOT_MASK (0xfu << KK_TILE_SLOT_SHIFT)

/* VK_EXT_custom_resolve: input attachment reads in a resolving shader read the
 * multisampled attachments, whatever the application bound to the descriptor.
 * vkCmdBeginCustomResolveEXT puts their textures in the root table. */
static bool
kk_lower_custom_resolve_input(nir_builder *b, nir_tex_instr *tex, void *data)
{
   int src = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (src < 0)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(tex->src[src].src);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (var == NULL)
      return false;

   enum glsl_sampler_dim dim =
      glsl_get_sampler_dim(glsl_without_array(var->type));
   if (dim != GLSL_SAMPLER_DIM_SUBPASS && dim != GLSL_SAMPLER_DIM_SUBPASS_MS)
      return false;

   uint32_t index = var->data.index;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return false;
      index += nir_src_as_uint(deref->arr.index);
   }

   int slot = kk_custom_resolve_input_slot(data, index);
   if (slot < 0)
      return false;
   if (KK_EXPERIMENTAL(TILE_RESOLVE))
      tex->backend_flags |= (slot + 1u) << KK_TILE_SLOT_SHIFT;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *addr = nir_iadd_imm(b, root,
      offsetof(struct kk_root_descriptor_table, custom_resolve_inputs) +
         slot * sizeof(uint64_t));
   /* As lower_subpass_dim() does later, which the handle would miss. */
   tex->sampler_dim = dim == GLSL_SAMPLER_DIM_SUBPASS_MS ?
      GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
   nir_def *handle = nir_load_texture_handle_kk(b, 1, 64, addr,
      .dest_type = tex->dest_type, .image_dim = tex->sampler_dim,
      .image_array = tex->is_array);

   nir_tex_instr_remove_src(tex, src);
   nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
   return true;
}

#include "kk_mesh_nir.h"
static void kk_poly_layer_lower_fs(nir_shader *nir);

static void
kk_finish_nir(struct kk_device *dev, nir_shader *nir,
              const struct vk_pipeline_robustness_state *rs,
              uint32_t set_layout_count,
              struct vk_descriptor_set_layout *const *set_layouts,
              kk_feature_key features, VkShaderCreateFlagsEXT binding_flags)
{
   const bool descriptor_heap = binding_flags & VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT;
   const bool raw_texel = binding_flags & (VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT |
                                         VK_SHADER_CREATE_DESCRIPTOR_BUFFER_BIT_MESA);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (descriptor_heap && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, kk_nir_finish_heap_image_loads);
   if (features & BITFIELD_BIT(KK_FEAT_IMAGE_VIEW_MIN_LOD))
      NIR_PASS(_, nir, kk_nir_lower_image_view_min_lod);

   if (features & BITFIELD_BIT(KK_FEAT_LAYERED_BLOCK_VIEWS))
      NIR_PASS(_, nir, kk_nir_prepare_layered_bc, rs, set_layout_count, set_layouts, descriptor_heap);
   if (features & (BITFIELD_BIT(KK_FEAT_STANDARD_3D) | BITFIELD_BIT(KK_FEAT_STANDARD_2D)))
      NIR_PASS(_, nir, kk_nir_lower_standard_3d_samples, set_layout_count, set_layouts,
         features & BITFIELD_BIT(KK_FEAT_STANDARD_3D),
         features & BITFIELD_BIT(KK_FEAT_STANDARD_2D));

   NIR_PASS(_, nir, kk_nir_lower_sampler_helpers, set_layout_count, set_layouts,
      features & BITFIELD_BIT(KK_FEAT_SAMPLER_MINMAX),
      features & BITFIELD_BIT(KK_FEAT_CUSTOM_BORDER));
   /* Sparse image opcodes require shaderResourceResidency. Normal and
    * generated non-sparse operations need neither status-plumbing walk. */
   const bool sparse_instructions = dev->vk.enabled_features.shaderResourceResidency;
   if (sparse_instructions)
      NIR_PASS(_, nir, kk_nir_lower_sparse_sample_views, set_layout_count, set_layouts,
         (features & BITFIELD_BIT(KK_FEAT_SAMPLER_MINMAX)) && pdev->info.gpu_apple_family < 10);


   /* Descriptor lowering needs to happen after lowering blend since we will
    * generate a nir_intrinsic_load_blend_const_color_rgba which gets lowered by
    * the lower descriptor pass
    */
   NIR_PASS(_, nir, kk_nir_lower_descriptors_for_binding_model, features, rs,
            set_layout_count, set_layouts, raw_texel);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       KK_EXPERIMENTAL(FDM_RATE) && kk_implicit_fdm_enabled() &&
       debug_get_bool_option("KK_IMPLICIT_SAMPLE_GRADIENTS", false)) {
      struct kk_implicit_sample_gradients gradients = {0};
      NIR_PASS(_, nir, nir_shader_tex_pass, kk_lower_implicit_sample_gradients,
               nir_metadata_none, &gradients);
   }

   if (features & BITFIELD_BIT(KK_FEAT_SLICED_3D))
      NIR_PASS(_, nir, kk_nir_lower_sliced_3d);

   /* KK_WORKAROUND_16 - must be called after kk_nir_lower_descriptors(), which
    * lowers all image intrinsics to be bindless */
   if (rs->images ==
          VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2 &&
       !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(16)))
      NIR_PASS(_, nir, msl_lower_robustness2_images);

   /* KK_WORKAROUND_18 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(18)))
      NIR_PASS(_, nir, kk_nir_add_device_barrier_workaround);

   NIR_PASS(_, nir, kk_nir_lower_textures);

   if (features & BITFIELD_BIT(KK_FEAT_NULL_DESCRIPTOR))
      NIR_PASS(_, nir, kk_nir_lower_null_images);

   if (sparse_instructions)
      NIR_PASS(_, nir, kk_nir_lower_sparse);

   kk_lower_compute_derivatives(nir);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
}

static bool
kk_fsr_device(const struct kk_device *dev)
{
   const struct vk_features *f = &dev->vk.enabled_features;
   return f->pipelineFragmentShadingRate || f->primitiveFragmentShadingRate ||
          f->attachmentFragmentShadingRate;
}

static unsigned
kk_fsr_log2(uint32_t size)
{
   return size >= 4 ? 2 : size >= 2 ? 1 : 0;
}

static bool
kk_fsr_pipeline_can_coarsen(const struct vk_graphics_pipeline_state *state,
                            bool primitive_rate, bool attachment_rate)
{
   /* Incomplete library state and dynamic combiners may select later rates.
    * An unavailable input contributes 1x1; MIN with 1x1 always stays fine. */
   if (!state || BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_FSR) || !state->fsr)
      return true;
   const struct vk_fragment_shading_rate_state *fsr = state->fsr;
   bool fine = fsr->fragment_size.width == 1 && fsr->fragment_size.height == 1;
   fine = kk_fsr_combiner_is_fine(fine, !primitive_rate, fsr->combiner_ops[0]);
   fine = kk_fsr_combiner_is_fine(fine, !attachment_rate, fsr->combiner_ops[1]);
   return !fine;
}

/* A 1x1 fragment still shares side effects across its covered samples.
 * Metal executes memory-writing multisampled shaders per sample, so these
 * shaders need the slot exchange even when coarse pixels are impossible. */
static bool
kk_fsr_needs_sample_exchange(nir_shader *nir,
                             const struct vk_graphics_pipeline_state *state)
{
   if (state && (!state->ms ||
       (state->ms->rasterization_samples <= 1 &&
        !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES))))
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_intrinsic_writes_external_memory(nir_instr_as_intrinsic(instr)))
            return true;
      }
   }
   return false;
}

/* Quad lowering supplies coarse coordinates or shared multisample effects.
 * Conditions the reported properties exclude keep the ordinary fine path. */
static bool
kk_lower_fs_rate(struct kk_device *dev, nir_shader *nir,
                 const struct vk_graphics_pipeline_state *state, bool coarse_allowed)
{
   kk_nir_fsr_prepare(nir);
   const struct vk_features *f = &dev->vk.enabled_features;
   const bool dynamic = !state || !state->fsr ||
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_FSR);
   const bool attachment = f->attachmentFragmentShadingRate &&
      (!state || (state->pipeline_flags &
                  VK_PIPELINE_CREATE_2_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR));
   /* Every last vertex, tessellation, geometry or mesh stage writes the rate. */
   const bool primitive = f->primitiveFragmentShadingRate;
   const bool sample_exchange = kk_fsr_needs_sample_exchange(nir, state);
   bool force_fine = false;
   bool coarse = coarse_allowed &&
      (sample_exchange || kk_fsr_pipeline_can_coarsen(state, primitive, attachment));
   if (coarse && state && state->ms) {
      const struct vk_multisample_state *ms = state->ms;
      uint32_t samples = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES)
         ? KK_MAX_SAMPLES : MAX2(ms->rasterization_samples, 1);
      uint32_t full = BITFIELD_MASK(samples);
      coarse &= !ms->sample_shading_enable;
      const bool partial_mask =
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) &&
         (ms->sample_mask & full) != full;
      /* A partial API mask forces fine pixels, but surviving samples still
       * share a memory-writing invocation. Do not bypass their exchange. */
      force_fine = partial_mask;
      coarse &= !partial_mask || sample_exchange;
      const bool sample_locations = ms->sample_locations_enable &&
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_LOCATIONS_ENABLE);
      force_fine |= sample_locations;
      coarse &= !sample_locations || sample_exchange;
   }
   if (coarse && state && state->rs &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_CONSERVATIVE_MODE)) {
      const bool conservative = state->rs->conservative_mode !=
         VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
      force_fine |= conservative;
      coarse &= !conservative || sample_exchange;
   }
   /* These properties require fine pixels, not separate memory side effects
    * for every covered sample. Retain the sample exchange at a forced 1x1
    * rate, including the depth, stencil and coverage outputs it publishes. */
   if (sample_exchange &&
       ((nir->info.outputs_written & (BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                      BITFIELD64_BIT(FRAG_RESULT_STENCIL) |
                                      BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK))) ||
        BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN)))
      force_fine = true;
   if (coarse)
      coarse = kk_nir_fsr_supported(nir, force_fine);
   if (!coarse) {
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      kk_nir_vrs_lower_fine_rate(nir);
      return false;
   }

   struct kk_fsr_lower_options opts = {
      .dynamic_state = dynamic,
      .attachment_rate = attachment,
      .primitive_rate_per_primitive = state &&
         (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT),
      .multisampled = !state || (state->ms &&
         (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
          state->ms->rasterization_samples > 1)),
      .view_mask = state && state->mv ? state->mv->view_mask : 0,
      .full_sample_mask = 0xff,
      .force_fine = force_fine,
   };
   if (state && state->ms && BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK)) {
      opts.dynamic_sample_mask = true;
      if (!BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES))
         opts.full_sample_mask = (uint8_t)BITFIELD_MASK(MAX2(state->ms->rasterization_samples, 1));
   }
   if (!dynamic) {
      const struct vk_fragment_shading_rate_state *fsr = state->fsr;
      opts.static_state = (kk_fsr_log2(fsr->fragment_size.width) << 2) |
                          kk_fsr_log2(fsr->fragment_size.height) |
                          (fsr->combiner_ops[0] << 4) | (fsr->combiner_ops[1] << 8);
      opts.primitive_rate = primitive &&
         fsr->combiner_ops[0] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
      opts.attachment_rate &=
         fsr->combiner_ops[1] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
   } else {
      opts.primitive_rate = primitive;
   }
   NIR_PASS(_, nir, kk_nir_lower_fsr, &opts);
   /* The sample exchange introduces its own ViewIndex after application
    * multiview lowering. Use the same native/replayed view transport. */
   if (opts.view_mask) {
      if (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT)
         NIR_PASS(_, nir, kk_nir_lower_poly_multiview, true, false);
      else
         NIR_PASS(_, nir, kk_nir_lower_fs_multiview, opts.view_mask);
   }
   return true;
}

static void
kk_store_default_primitive_rate(nir_builder *b)
{
   nir_io_semantics io = {.location = VARYING_SLOT_PRIMITIVE_SHADING_RATE,
                          .num_slots = 1};
   nir_store_output(b, nir_imm_int(b, 0), nir_imm_int(b, 0), .base = 0,
                    .write_mask = 1, .component = 0, .src_type = nir_type_int32,
                    .io_semantics = io);
}

/* PrimitiveShadingRateKHR is 1x1 when the last vertex stage does not write
 * it: at the end of a vertex or tessellation evaluation shader, before each
 * vertex a geometry shader emits, and for every primitive a mesh shader can
 * output. */
static bool
kk_lower_primitive_rate_default(nir_shader *nir)
{
   if (nir->info.outputs_written & VARYING_BIT_PRIMITIVE_SHADING_RATE)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   if (nir->info.stage == MESA_SHADER_MESH) {
      b.cursor = nir_after_impl(impl);
      unsigned size = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                      nir->info.workgroup_size[2];
      nir_io_semantics io = {.location = VARYING_SLOT_PRIMITIVE_SHADING_RATE,
                             .num_slots = 1};
      nir_def *index = nir_load_local_invocation_index(&b);
      for (unsigned p = 0; p < nir->info.mesh.max_primitives_out; p += MAX2(size, 1)) {
         nir_def *primitive = nir_iadd_imm(&b, index, p);
         nir_push_if(&b, nir_ult_imm(&b, primitive, nir->info.mesh.max_primitives_out));
         nir_store_per_primitive_output(&b, nir_imm_int(&b, 0), primitive, nir_imm_int(&b, 0),
                                        .base = 0, .write_mask = 1, .component = 0,
                                        .src_type = nir_type_int32, .io_semantics = io);
         nir_pop_if(&b, NULL);
      }
      nir->info.per_primitive_outputs |= VARYING_BIT_PRIMITIVE_SHADING_RATE;
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_emit_vertex &&
                intr->intrinsic != nir_intrinsic_emit_vertex_with_counter)
               continue;
            if (nir_intrinsic_stream_id(intr) != 0)
               continue;
            b.cursor = nir_before_instr(instr);
            kk_store_default_primitive_rate(&b);
         }
      }
   } else {
      b.cursor = nir_after_impl(impl);
      kk_store_default_primitive_rate(&b);
   }
   nir->info.outputs_written |= VARYING_BIT_PRIMITIVE_SHADING_RATE;
   return nir_progress(true, impl, nir->info.stage == MESA_SHADER_MESH
                                   ? nir_metadata_none : nir_metadata_control_flow);
}

static bool
kk_last_vertex_stage(const nir_shader *nir, const struct vk_graphics_pipeline_state *state,
                     const struct vk_shader_compile_info *info)
{
   VkShaderStageFlags later;
   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX:
      later = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_GEOMETRY_BIT;
      break;
   case MESA_SHADER_TESS_EVAL:
      later = VK_SHADER_STAGE_GEOMETRY_BIT;
      break;
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_MESH:
      return true;
   default:
      return false;
   }
   if (state)
      return !(state->shader_stages & later);
   /* A shader object may be followed by the fragment stage directly. */
   return !info || (info->next_stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) ||
          !(info->next_stage_mask & later);
}

static void
kk_lower_nir_untracked(struct kk_device *dev, nir_shader *nir, bool emulated_stage,
             const struct vk_pipeline_robustness_state *rs,
             uint32_t set_layout_count,
             struct vk_descriptor_set_layout *const *set_layouts,
             const struct vk_graphics_pipeline_state *state,
             kk_feature_key features,
             const struct vk_shader_compile_info *compile_info,
             const uint64_t *embedded, bool depth_bounds, bool primitive_rate_output,
             bool defer_fs_rate)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (nir->info.io_lowered)
      return;

   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   if (nir->info.hit_objects)
      NIR_PASS(_, nir, kk_nir_lower_hit_objects);
   if (nir->info.ray_queries)
      NIR_PASS(_, nir, kk_nir_lower_ray_queries);

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
      .info = compile_info,
   };
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion,
            &ycbcr_state);

   const bool descriptor_heap = compile_info &&
      (compile_info->flags & VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT);
   if (descriptor_heap)
      NIR_PASS(_, nir, kk_nir_prepare_descriptor_heaps,
               compile_info->embedded_sampler_count, embedded, features & BITFIELD_BIT(KK_FEAT_SPARSE_BUFFER));

   bool poly_preraster = state &&
      (state->shader_stages & (VK_SHADER_STAGE_GEOMETRY_BIT |
                              VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT));
   bool poly_multiview = poly_preraster && state->mv->view_mask;
   bool last_preraster = nir->info.stage == MESA_SHADER_GEOMETRY ||
      (nir->info.stage == MESA_SHADER_TESS_EVAL &&
       !(state->shader_stages & VK_SHADER_STAGE_GEOMETRY_BIT));
   /* Only active multiview needs a separate Layer/EmitVertex pass. The
    * ordinary descriptor pass folds remaining ViewIndex loads to zero. */
   if (poly_multiview && nir->info.stage != MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, kk_nir_lower_poly_multiview, poly_multiview,
               last_preraster);

   /* Mesh replay supplies one original view through per-draw data. Fragment
    * ViewIndex must not depend on an application Layer output that is only
    * synthesized later by the Mesh MSL emitter. */
   if ((nir->info.stage == MESA_SHADER_TASK || nir->info.stage == MESA_SHADER_MESH ||
        (nir->info.stage == MESA_SHADER_FRAGMENT && state &&
         (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT))) &&
       state && state->mv && state->mv->view_mask)
      NIR_PASS(_, nir, kk_nir_lower_poly_multiview, true, false);

   /* Massage IO related variables to please Metal */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      if (!poly_multiview)
         NIR_PASS(_, nir, kk_nir_lower_vs_multiview, state->mv->view_mask);

      /* kk_nir_lower_vs_multiview may create a temporary array to assign the
       * correct view index. Since we don't handle derefs, we need to get rid of
       * them. */
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, kk_nir_lower_fs_multiview, state->mv->view_mask);

      if (debug_get_bool_option("KK_METAL_FOVEATION", false) ||
          (KK_EXPERIMENTAL(FDM_RATE) && state && state->rp &&
           ((state->pipeline_flags &
             VK_PIPELINE_CREATE_2_RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_BIT_EXT) ||
            (kk_implicit_fdm_enabled() &&
             !debug_get_bool_option("KK_IMPLICIT_NO_FRAGCOORD", false)))))
         NIR_PASS(_, nir, nir_shader_lower_instructions, kk_is_frag_coord,
                  kk_lower_fdm_frag_coord, NULL);

      /* Run before nir_lower_input_attachments() below, which rewrites the
       * subpass loads it looks for. */
      if (state->rp) {
         if (kk_fs_needs_forced_depth_write(nir, state))
            NIR_PASS(_, nir, msl_ensure_depth_write);

         msl_nir_lower_input_attachments(nir, state->ial, state->cal,
            state->rp, depth_bounds ||
               (dev->vk.enabled_features.fragmentShaderPixelInterlock &&
                kk_interlock_multisample_pipeline(state) && kk_interlock_pixel_shader(nir)),
            state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT,
            depth_bounds, KK_EXPERIMENTAL(MS_INPUT_FETCH));
      }
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT))
      kk_poly_layer_lower_fs(nir);

   /* Common msl texture lowering needs to happen after ycbcr lowering and
    * before descriptor lowering. */
   if (features & BITFIELD_BIT(KK_FEAT_LAYERED_BLOCK_VIEWS))
      NIR_PASS(_, nir, kk_nir_prepare_layered_bc_cubes, rs, set_layout_count, set_layouts, descriptor_heap);
   if (features & BITFIELD_BIT(KK_FEAT_NON_SEAMLESS_CUBE))
      NIR_PASS(_, nir, kk_nir_lower_non_seamless_cube, set_layout_count, set_layouts);

   NIR_PASS(_, nir, msl_lower_textures, pdev->info.gpu_apple_family < 10);

   /* Lower push constants before lower_descriptors */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_memory_model);

   if (features & BITFIELD_BIT(KK_FEAT_SPARSE_BUFFER)) {
      NIR_PASS(_, nir, kk_nir_lower_sparse_buffer_io, rs, set_layout_count, set_layouts);
      if (descriptor_heap)
         NIR_PASS(_, nir, kk_nir_finish_sparse_heap_buffers);
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            kk_buffer_addr_format(rs->storage_buffers));
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            kk_buffer_addr_format(rs->uniform_buffers));

   /* Mesh and tessellation control outputs are shared between invocations,
    * so SPIR-V component accesses reach them as array derefs of a vector;
    * nir_lower_io would read those indices as slot offsets. */
   if (nir->info.stage == MESA_SHADER_MESH ||
       nir->info.stage == MESA_SHADER_TESS_CTRL)
      NIR_PASS(_, nir, nir_lower_array_deref_of_vec, nir_var_shader_out, NULL,
               nir_lower_direct_array_deref_of_vec_load |
                  nir_lower_indirect_array_deref_of_vec_load |
                  nir_lower_direct_array_deref_of_vec_store |
                  nir_lower_indirect_array_deref_of_vec_store);

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   kk_lower_task_payload(nir);

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
      /* QMD::SHARED_MEMORY_SIZE requires an alignment of 256B so it's safe to
       * align everything up to 16B so we can write whole vec4s.
       */
      nir->info.shared_size = align(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size,
               16);

      /* We need to call lower_compute_system_values again because
       * nir_zero_initialize_shared_memory generates load_invocation_id which
       * has to be lowered to load_invocation_index.
       */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   }

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~nir_var_function_temp);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value,
            NULL);
   nir->info.io_lowered = true;

   /* Required before kk_nir_lower_vbo so load_input intrinsics' parents are
    * load_const, otherwise the pass will complain */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   if (dev->vk.enabled_features.primitiveFragmentShadingRate && primitive_rate_output &&
       kk_last_vertex_stage(nir, state, compile_info))
      NIR_PASS(_, nir, kk_lower_primitive_rate_default);

   /* These passes operate on lowered IO. */
   if ((nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_TESS_EVAL) &&
       !emulated_stage) {
      bool is_point =
         nir->info.stage == MESA_SHADER_TESS_EVAL
            ? nir->info.tess.point_mode
            /* Without IA, preserve point size for the eventual topology.
             * Native rasterization ignores this output for non-point draws. */
            : !state->ia ||
              state->ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      kk_lower_hw_vs(nir, state, is_point);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, msl_nir_fs_io_types);
      /* Before kk_finish_nir() lowers the remaining texture derefs. */
      if (state && state->rp && state->rp->custom_resolve)
         NIR_PASS(_, nir, nir_shader_tex_pass, kk_lower_custom_resolve_input,
                  nir_metadata_control_flow, (void *)state->ial);
      /* The pass-through fragment has no compile info and no observable
       * per-fragment work. */
      if (kk_fsr_device(dev) && !defer_fs_rate)
         kk_lower_fs_rate(dev, nir, state, compile_info != NULL);
   }

   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      kk_finish_nir(dev, nir, rs, set_layout_count, set_layouts, features,
         compile_info ? compile_info->flags : 0);
}

static void
kk_lower_nir(struct kk_device *dev, nir_shader *nir, bool emulated_stage,
             const struct vk_pipeline_robustness_state *rs,
             uint32_t set_layout_count,
             struct vk_descriptor_set_layout *const *set_layouts,
             const struct vk_graphics_pipeline_state *state,
             kk_feature_key features,
             const struct vk_shader_compile_info *compile_info,
             const uint64_t *embedded, bool depth_bounds, bool primitive_rate_output,
             bool defer_fs_rate)
{
   KK_PERF_VOID(dev, KK_PERF_NIR,
      kk_lower_nir_untracked(dev, nir, emulated_stage, rs, set_layout_count,
                            set_layouts, state, features, compile_info, embedded, depth_bounds,
                            primitive_rate_output, defer_fs_rate));
}

static const struct vk_shader_ops kk_shader_ops;

/* Set while a lazily translated compute shader's deferred build translates
 * it: compilation and restoration produce MSL and metadata only, and the
 * build then compiles the native pipeline itself. */
static _Thread_local bool kk_translate_only;

static void kk_gpl_shader_finish(struct kk_device *dev, struct kk_shader *shader,
                                 const VkAllocationCallbacks *alloc);
static bool kk_gpl_shader_serialize(const struct kk_shader *shader, struct blob *blob);
static VkResult kk_gpl_shader_deserialize(struct kk_device *dev, struct kk_shader *shader,
   struct blob_reader *blob, const VkAllocationCallbacks *alloc);
static VkResult kk_compile_graphics_library_shaders(struct vk_device *device, uint32_t count,
   struct vk_shader_compile_info *infos, const struct vk_graphics_pipeline_state *state,
   const struct vk_features *features, const VkAllocationCallbacks *alloc, struct vk_shader **out);

static bool kk_try_link_graphics_libraries(struct vk_device *device, uint32_t count,
   struct vk_shader_compile_info *infos, const struct vk_graphics_pipeline_state *state,
   const struct vk_features *features, const VkAllocationCallbacks *alloc,
   struct vk_shader **out, VkResult *result);

static void kk_interlock_shader_finish(struct kk_interlock_shader *);
void kk_interlock_pipeline_finish(struct kk_interlock_pipeline *);

/* Fold already-produced metadata once before executable publication. No IR
 * walk, descriptor inspection or mutable sampler snapshot is involved. */
static void
kk_shader_sampler_info(struct kk_shader *shader)
{
   uint8_t uses = shader->gs_main.uses_sampler_emulation |
               shader->polygon_native.uses_sampler_emulation |
               shader->polygon_native_fs.uses_sampler_emulation |
               shader->fsr_coarse[0].uses_sampler_emulation |
               shader->fsr_coarse[1].uses_sampler_emulation;
   for (unsigned i = 0; i < ARRAY_SIZE(shader->msl_data); ++i)
      uses |= shader->msl_data[i].uses_sampler_emulation;
   for (unsigned i = 0; i < ARRAY_SIZE(shader->polygon); ++i)
      uses |= shader->polygon[i].uses_sampler_emulation;
   for (unsigned i = 0; i < ARRAY_SIZE(shader->gs_aux); ++i)
      uses |= shader->gs_aux[i].uses_sampler_emulation;
   shader->info.uses_sampler_emulation = uses;
}

static void
kk_shader_destroy(struct vk_device *vk_dev, struct kk_shader *shader,
                  const VkAllocationCallbacks *pAllocator)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   /* A pending native build keeps the shader until the build retires; the
    * next drain on an API thread destroys it. Destruction does not wait. */
   if (shader->info.stage == MESA_SHADER_COMPUTE && shader->pipeline.compute.pending) {
      if (kk_async_compute_defer_destroy(shader, pAllocator, kk_shader_destroy))
         return;
      kk_async_compute_shader_finish(shader);
   }
   kk_gpl_shader_finish(dev, shader, pAllocator);
   if (shader->vk.stage == MESA_SHADER_VERTEX && shader->gs_mesh)
      kk_shader_destroy(vk_dev, shader->gs_mesh, pAllocator);
   if (shader->info.depth_bounds_emulation && shader->bounds_route)
      kk_shader_destroy(vk_dev, shader->bounds_route, pAllocator);
   kk_shader_embedded_samplers_finish(dev, shader);
   const bool mesh_stage = kk_shader_stage_has_mesh_info(shader->vk.stage);
   if (shader->lazy) {
      free(shader->lazy->own);
      free(shader->lazy);
      shader->lazy = NULL;
   }
   kk_sparse_shader_finish(shader);
   if (mesh_stage && shader->mesh && shader->mesh->runtime) {
      struct kk_mesh_shader_runtime *runtime = shader->mesh->runtime;
      for (unsigned i = 0; i < 2; ++i)
         if (runtime->retained[i])
            kk_mesh_release_pipeline(dev, shader, runtime->retained[i],
               i ? KK_PIPELINE_MESH_READER : KK_PIPELINE_MESH_CAPTURE);
      if (runtime->line)
         kk_mesh_release_pipeline(dev, shader, runtime->line, KK_PIPELINE_MESH_LINE);
      if (runtime->point)
         kk_mesh_release_pipeline(dev, shader, runtime->point, KK_PIPELINE_MESH_POINT);
      if (runtime->virtual)
         kk_mesh_release_pipeline(dev, shader, runtime->virtual, KK_PIPELINE_MESH_VIRTUAL);
      for (unsigned i = 0; i < 2; ++i)
         if (runtime->sliced[i])
            kk_mesh_release_pipeline(dev, shader, runtime->sliced[i],
               i ? KK_PIPELINE_MESH_VIRTUAL_SLICED : KK_PIPELINE_MESH_SLICED);
      free(runtime);
   }
   free(shader->lazy_polygon);
   free(shader->lazy_fsr_coarse);
   kk_attachment_pipelines_finish(shader);
   kk_interlock_pipeline_finish(shader->interlock_pipeline);
   kk_interlock_shader_finish(shader->interlock);
   struct kk_pipeline_handles *pipe = &shader->pipeline;

   if (shader->info.stage == MESA_SHADER_COMPUTE) {
      if (shader->dgc_compute)
         mtl_release(shader->dgc_compute);
      mtl_release(pipe->cs);
      pipe->cs = NULL;
   } else if ((shader->info.stage == MESA_SHADER_VERTEX || shader->info.stage == MESA_SHADER_MESH)) {
      /* Pre-render compute pipelines. */
      for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i) {
         mtl_release(pipe->gfx.pre_render[i]);
         pipe->gfx.pre_render[i] = NULL;
      }
      pipe->gfx.pre_render_count = 0u;

      /* Graphics pipeline. */
      mtl_release(pipe->gfx.render);
      if (pipe->gfx.ds_handle)
         mtl_release(pipe->gfx.ds_handle);
      pipe->gfx.render = NULL;
      pipe->gfx.ds_handle = NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(pipe->gfx.tile); ++i)
         for (unsigned j = 0; j < ARRAY_SIZE(pipe->gfx.tile[i]); ++j)
            mtl_release(pipe->gfx.tile[i][j]);

      for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i)
         mtl_release(pipe->gfx.pre_render[i]);

      /* Serialization data. */
      u_foreach_bit(i, shader->info.vs.additional_stages_bits) {
         struct msl_compile_data *data = &shader->msl_data[i];
         ralloc_free((void *)data->entrypoint_name);
         ralloc_free((void *)data->code);
      }
   }

   struct msl_compile_data *data = &shader->msl_data[shader->info.stage];
   ralloc_free((void *)data->entrypoint_name);
   ralloc_free((void *)data->code);

   u_foreach_bit(i, shader->info.gs_aux_mask) {
      if ((shader->info.stage == MESA_SHADER_VERTEX || shader->info.stage == MESA_SHADER_MESH))
         mtl_release(pipe->gfx.gs_aux[i]);
      ralloc_free(shader->gs_aux[i].entrypoint_name);
      ralloc_free(shader->gs_aux[i].code);
   }
   if ((shader->info.stage == MESA_SHADER_VERTEX || shader->info.stage == MESA_SHADER_MESH)) {
      mtl_release(pipe->gfx.polygon_render);
      mtl_release(pipe->gfx.conservative_render);
      mtl_release(pipe->gfx.fsr_coarse_render);
      mtl_release(pipe->gfx.polygon_capture);
      mtl_release(pipe->gfx.polygon_xfb);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(shader->polygon); ++i) {
      ralloc_free(shader->polygon[i].entrypoint_name);
      ralloc_free(shader->polygon[i].code);
   }
   ralloc_free((void *)shader->polygon_native.entrypoint_name);
   ralloc_free((void *)shader->polygon_native.code);
   ralloc_free((void *)shader->polygon_native_fs.entrypoint_name);
   ralloc_free((void *)shader->polygon_native_fs.code);
   for (unsigned i = 0; i < ARRAY_SIZE(shader->fsr_coarse); ++i) {
      ralloc_free(shader->fsr_coarse[i].entrypoint_name);
      ralloc_free(shader->fsr_coarse[i].code);
   }
   ralloc_free((void *)shader->gs_main.entrypoint_name);
   ralloc_free((void *)shader->gs_main.code);
   ralloc_free(shader->tile_msl.entrypoint_name);
   ralloc_free(shader->tile_msl.code);

   vk_shader_free(&dev->vk, pAllocator, &shader->vk);
}

static bool
gather_vs_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   BITSET_WORD *attribs_read = data;
   BITSET_SET(attribs_read, (io.location - VERT_ATTRIB_GENERIC0));
   return false;
}

static uint64_t
fs_flat_output_mask(nir_shader *nir)
{
   uint64_t result = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block_safe(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_input)
                  result |= BITFIELD64_BIT(nir_intrinsic_io_semantics(intr).location);
            }
         }
      }
   }
   return result;
}

/* Reading a multisampled texture may read the attachments being drawn to. */
static bool
kk_fs_reads_ms_texture(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               const nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->sampler_dim == GLSL_SAMPLER_DIM_MS ||
                   tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS ||
                   tex->op == nir_texop_txf_ms)
                  return true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (nir_intrinsic_has_image_dim(intr) &&
                   (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS ||
                    nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_SUBPASS_MS))
                  return true;
            }
         }
      }
   }
   return false;
}

static void
gather_shader_info(struct kk_shader *shader, nir_shader *nir,
                   const struct vk_graphics_pipeline_state *state)
{
   shader->info.stage = nir->info.stage;
   shader->info.uses_per_draw_data = msl_gather_uses_per_draw_data(nir);
   shader->info.num_cull_distances = nir->info.cull_distance_array_size;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_shader_intrinsics_pass(nir, gather_vs_inputs, nir_metadata_all,
                                 &shader->info.vs.attribs_read);
      shader->info.vs.dynamic_vi = !kk_vi_is_static(state);
      shader->info.outputs_written = nir->info.outputs_written;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      shader->info.outputs_written = nir->info.outputs_written;
      shader->info.reads_ms_texture = kk_fs_reads_ms_texture(nir);
      shader->info.fs.flat_outputs = fs_flat_output_mask(nir);
      shader->info.fs.uses_flat_varyings = shader->info.fs.flat_outputs != 0;
      shader->info.fs.fsr_slots = kk_nir_fsr_uses_slots(nir);
      shader->info.fs.fsr_root = kk_nir_fsr_reads_root(nir);
   } else if (nir->info.stage == MESA_SHADER_COMPUTE) {
      shader->info.cs.local_size.x = nir->info.workgroup_size[0];
      shader->info.cs.local_size.y = nir->info.workgroup_size[1];
      shader->info.cs.local_size.z = nir->info.workgroup_size[2];
   }
}

static void
modify_nir_info(nir_shader *nir)
{
   /* Fragment info was gathered at the last SSA point in msl_optimize_nir. */
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* Vertex attribute fetch is done in shader through argument buffers. */
      nir->info.inputs_read = 0u;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;

      /* These values are part of the declaration and go with IO. We only
       * require the instrunctions to understand interpolation mode. */
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);

      /* Perspective [[barycentric_coord]] returns wrong values unless
       * [[position]] is also declared. */
      if (BITSET_TEST(nir->info.system_values_read,
                      SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD))
         BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_FRAG_COORD);
   }
}

static bool
lower_vertex_id_zero_base(struct nir_builder *b, nir_intrinsic_instr *intrin,
                          void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def_rewrite_uses(&intrin->def, id);

   return true;
}

static bool
kk_nir_lower_vertex_id_zero_base(struct nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_vertex_id_zero_base,
                                              nir_metadata_control_flow, NULL);

   if (progress) {
      BITSET_SET(nir->info.system_values_read,
                 SYSTEM_VALUE_GLOBAL_INVOCATION_ID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   }
   return progress;
}

static void
kk_finish_msl_nir(nir_shader *nir, bool statistics)
{
   NIR_PASS(_, nir, kk_nir_lower_poly, statistics);
   msl_optimize_nir(nir);
   modify_nir_info(nir);
}

/* Consumes nir */
static void
kk_compile_msl_options(struct kk_device *dev, nir_shader *nir,
               const struct vk_graphics_pipeline_state *state,
               struct msl_compile_data *data,
               const struct kk_compile_options *opts,
               bool *has_framebuffer_reads, uint8_t *framebuffer_read_mask)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (nir->info.stage == MESA_SHADER_FRAGMENT && kk_fsr_device(dev))
      NIR_PASS(_, nir, kk_nir_lower_fsr_primitive);
   KK_PERF_VOID(dev, KK_PERF_NIR,
                kk_finish_msl_nir(nir, opts && opts->pipeline_statistics));
   /* Ray tracing parts can keep undefined values, including 64-bit addresses
    * on paths that pipeline flags exclude. MSL has no undefined literal of
    * every width, so they become zero. */
   if (mesa_shader_stage_is_rt(nir->info.stage))
      NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
   if (has_framebuffer_reads)
      *has_framebuffer_reads = nir->info.stage == MESA_SHADER_FRAGMENT &&
                               nir->info.outputs_read != 0;
   if (framebuffer_read_mask)
      *framebuffer_read_mask = nir->info.stage == MESA_SHADER_FRAGMENT
         ? nir->info.outputs_read >> FRAG_RESULT_DATA0 : 0;

   struct nir_to_msl_options translate_options = opts && opts->msl_custom
      ? *opts->msl_custom : (struct nir_to_msl_options){0};
   translate_options.mem_ctx = NULL;
   translate_options.disabled_workarounds = pdev->settings.disabled_workarounds;
   translate_options.native_sampler_lod_bias = pdev->info.gpu_apple_family >= 10;
   translate_options.native_query_texture_lod = pdev->info.supports_query_texture_lod;
   translate_options.independent_interface |= opts && opts->independent_interface;
   translate_options.per_vertex_inputs = opts ? opts->native_per_vertex : NULL;
   translate_options.native_atomic64_minmax = pdev->info.gpu_apple_family >= 8;
   struct kk_mesh_msl_options mesh_options;
   if (nir->info.stage == MESA_SHADER_TASK || nir->info.stage == MESA_SHADER_MESH) {
      mesh_options.queries = opts && opts->mesh_queries;
      mesh_options.retained_strides = opts ? opts->mesh_retained_strides : NULL;
      mesh_options.retained_fields = opts ? opts->mesh_retained_fields : NULL;
      mesh_options.view_mask = nir->info.stage == MESA_SHADER_MESH && state && state->mv ? state->mv->view_mask : 0;
      mesh_options.view_index_offset = offsetof(struct kk_per_draw_data, multiview_index);
      mesh_options.flat_heap = nir->info.stage == MESA_SHADER_MESH &&
         opts && opts->per_vertex_map && opts->per_vertex_map->active &&
         opts->per_vertex_map->canonical_heap;
      mesh_options.projected_basis = mesh_options.flat_heap &&
         opts->per_vertex_map->projected_basis;
      mesh_options.flat_heap_offset = mesh_options.flat_heap
         ? offsetof(struct kk_per_draw_data, per_vertex_heap) : 0;
      /* Flat-heap pipelines resolve the provoking vertex from per-draw data. */
      mesh_options.provoking_last = nir->info.stage == MESA_SHADER_MESH &&
         !mesh_options.flat_heap && opts && opts->mesh_provoking_last;
      mesh_options.provoking_dynamic = nir->info.stage == MESA_SHADER_MESH &&
         nir->info.mesh.primitive_type != MESA_PRIM_POINTS &&
         !mesh_options.flat_heap && opts && opts->mesh_provoking_dynamic;
      mesh_options.provoking_offset = offsetof(struct kk_per_draw_data, provoking_last);
      mesh_options.point_reader = nir->info.stage == MESA_SHADER_MESH &&
         nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES &&
         kk_mesh_point_possible(state);
      translate_options.mesh = &mesh_options;
   }

   if (!(opts && opts->apply_wa19 && nir->info.stage == MESA_SHADER_COMPUTE))
      translate_options.disabled_workarounds |= BITFIELD64_BIT(19);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         /* If the attachment is unused, default to 4 to avoid issues with alpha
          * to coverage with unused attachments. */
         translate_options.rts_component_count[i] = 4;
      }
      for (uint32_t i = 0u; state->rp && i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         enum pipe_format format =
            vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
         if (format != PIPE_FORMAT_NONE) {
            translate_options.rts_component_count[logical_index] =
               format == PIPE_FORMAT_A8_UNORM ||
                     kk_native_blend_supported(state) ? 4 :
               util_format_get_nr_components(format);
         }
      }
   }

   data->code = KK_PERF_CALL(dev, KK_PERF_MSL,
      nir_to_msl(nir, &translate_options));
   data->requires_msl41 = translate_options.requires_msl41;
   data->uses_atomic64_locks = translate_options.uses_atomic64_locks;
   data->uses_matrix_coordinates = translate_options.uses_matrix_coordinates;
   if (unlikely(dev->perf))
      kk_perf_msl_source(dev->perf, nir->info.stage, data->code);
   data->uses_pipeline_statistics = translate_options.uses_pipeline_statistics;
   data->uses_sampler_emulation = translate_options.uses_sampler_emulation;
   data->requires_sampler_emulation = translate_options.requires_sampler_emulation;
   const char *entrypoint_name = (translate_options.raster_module == MSL_RASTER_BODY ||
      translate_options.raster_module == MSL_RASTER_VERTEX_FETCH)
      ? ralloc_strdup(nir, translate_options.raster_body_name)
      : nir_shader_get_entrypoint(nir)->function->name;

   /* We need to steal so it doesn't get destroyed with the nir. Needs to happen
    * after nir_to_msl since that's where we rename the entrypoint.
    */
   ralloc_steal(NULL, (void *)entrypoint_name);
   data->entrypoint_name = (char *)entrypoint_name;

   if (KK_DEBUG(MSL)) {
      blake3_hash hash; char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_compute(data->code, strlen(data->code), hash);
      _mesa_blake3_format(hex, hash);
      mesa_logi("// KK_MSL blake3=%s stage=%u bytes=%zu\n%s\n", hex,
                nir->info.stage, strlen(data->code), data->code);
   }

   ralloc_free(nir);
}

void
kk_compile_msl(struct kk_device *dev, nir_shader *nir,
               const struct vk_graphics_pipeline_state *state,
               struct msl_compile_data *data)
{
   kk_compile_msl_options(dev, nir, state, data, NULL, NULL, NULL);
}

#include "kk_tile_resolve_shader.h"
#include "kk_conservative_nir.h"
#include "kk_polygon_scalar_io.h"
#include "kosmickrisp/libkk/kk_gs_mesh.h"
#include "kk_gs_mesh_nir.h"
#include "kk_poly_layer_replay_nir.h"
#include "kk_poly_retained_raster_types.h"
#include "kk_poly_layer_multiview_nir.h"

static void
kk_finish_captured_fragment(nir_shader *point_fs,
   const struct kk_shader *prev_stage, const struct vk_graphics_pipeline_state *state,
   const struct kk_compile_options *opts,
   const struct vk_pipeline_robustness_state *robustness, bool pixel_envelope)
{
      bool point_line_effects = kk_line_effects_for_primitive(state,
         prev_stage ? prev_stage->info.polygon.primitive_vertices : 0);
      if (!opts->poly_layer_replay || (prev_stage && prev_stage->info.polygon_point))
      if (!prev_stage || prev_stage->info.polygon.primitive_vertices != 1)
      nir_shader_intrinsics_pass(point_fs, kk_polygon_point_coord,
                                 nir_metadata_control_flow, point_line_effects ? (void *)1 : NULL);
      kk_line_fragment(point_fs, point_line_effects, state);
      if (opts->poly_layer_replay) kk_poly_layer_lower_fs(point_fs);
      if (pixel_envelope)
         nir_shader_intrinsics_pass(point_fs, kk_interlock_trim_native_output,
            nir_metadata_control_flow, (void *)state);
      NIR_PASS(_, point_fs, kk_nir_lower_descriptors, false, robustness, 0, NULL);
}

mtl_render_pipeline_descriptor *
kk_poly_retained_pipeline_descriptor(const struct kk_shader *shader, bool conservative)
{
   return shader && shader->attachment_pipelines ?
      shader->attachment_pipelines->descriptor[conservative ? 2 : 1] : NULL;
}

void
kk_poly_retained_lower_fragment(nir_shader *nir, const struct kk_shader_info *producer,
   const struct vk_graphics_pipeline_state *state)
{
   bool effects = kk_line_effects_for_primitive(state,
      producer->polygon.primitive_vertices);
   if (producer->polygon.primitive_vertices != 1)
      nir_shader_intrinsics_pass(nir, kk_polygon_point_coord,
         nir_metadata_control_flow, effects ? (void *)1 : NULL);
   kk_line_fragment(nir, effects, state);
   kk_poly_layer_lower_fs(nir);
}

static VkResult
kk_compile_shader(struct kk_device *dev, nir_shader *nir,
                  struct kk_shader *prev_stage,
                  const struct vk_pipeline_robustness_state *robustness,
                  const struct vk_graphics_pipeline_state *state,
                  const struct kk_compile_options *opts,
                  const VkAllocationCallbacks *pAllocator,
                  struct kk_shader **shader_out, bool apply_wa19)
{
   assert(nir->info.io_lowered && "nir must have lowered io");
   static const struct kk_compile_options defaults;
   if (!opts)
      opts = &defaults;
   /* KK_WORKAROUND_19: the stage feeding a geometry shader and the geometry
    * kernels run as indirect compute dispatches. */
   struct kk_compile_options stage_options = *opts;
   stage_options.apply_wa19 =
      apply_wa19 && nir->info.next_stage == MESA_SHADER_GEOMETRY;
   opts = &stage_options;
   struct kk_compile_options gs_options = *opts;
   gs_options.apply_wa19 = apply_wa19;
   const bool pixel_envelope = opts->pixel_envelope;
   const bool pixel_sample_shading = opts->pixel_sample_shading;
   const struct kk_per_vertex_map *per_vertex_map = opts->per_vertex_map;
   nir_shader *conservative_fs = nir->info.stage == MESA_SHADER_FRAGMENT ? opts->conservative_fs : NULL;
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct kk_shader *shader;
   VkResult result = VK_SUCCESS;

   mesa_shader_stage stage = nir->info.stage;
   mesa_shader_stage next_stage = nir->info.next_stage;
   /* Failure injection for checks of translation failure handling. */
   if (unlikely(dev->fail_compute_translation) && stage == MESA_SHADER_COMPUTE &&
       nir->info.workgroup_size[0] == dev->fail_compute_translation) {
      ralloc_free(nir);
      return kk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   shader = vk_shader_zalloc(&dev->vk, &kk_shader_ops, stage, pAllocator,
                             kk_shader_size(stage));
   if (shader == NULL) {
      ralloc_free(nir);
      return kk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   kk_shader_init_mesh_state(shader, stage);

   shader->info.conservative = kk_conservative_possible(state);
   shader->cache_uses_embedded_samplers = nir->info.uses_embedded_samplers;
   if (pixel_envelope && stage != MESA_SHADER_FRAGMENT && state->mv && state->mv->view_mask) {
      NIR_PASS(_, nir, kk_interlock_lower_source_views);
      NIR_PASS(_, nir, kk_nir_lower_descriptors, false, robustness, 0, NULL);
   }
   gather_shader_info(shader, nir, state);
   shader->info.interlock_envelope = pixel_envelope;
   shader->info.depth_bounds_emulation = opts->depth_bounds;
   shader->info.poly_layer_replay = opts->poly_layer_replay;
   if (stage == MESA_SHADER_FRAGMENT && state->rs)
      shader->info.fs.line_geometry_stipple = kk_line_geometry_stipple(nir, state);
   if (stage == MESA_SHADER_FRAGMENT) {
      shader->info.conservative_full_coverage =
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FULLY_COVERED);
      if (shader->info.conservative_full_coverage && !opts->independent_interface) {
         nir_shader_intrinsics_pass(nir, kk_conservative_disabled_inner,
                                    nir_metadata_control_flow, NULL);
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      }
   }
   if (stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) {
      shader->mesh->info.local_size = (struct mtl_size){
         nir->info.workgroup_size[0], nir->info.workgroup_size[1], nir->info.workgroup_size[2]};
      shader->mesh->info.payload_size = nir->info.task_payload_size;
      shader->mesh->info.queries = opts->mesh_queries;
      if (stage == MESA_SHADER_TASK) {
         shader->mesh->info.task_grid_bound = kk_task_grid_bound(nir);
      } else {
         shader->mesh->info.primitive = nir->info.mesh.primitive_type;
         shader->mesh->info.flat_heap = per_vertex_map && per_vertex_map->active &&
            per_vertex_map->canonical_heap;
         shader->mesh->info.projected_basis = shader->mesh->info.flat_heap &&
            per_vertex_map->projected_basis;
         shader->mesh->info.max_primitives = nir->info.mesh.max_primitives_out;
         shader->info.uses_per_draw_data |= shader->mesh->info.flat_heap;
         shader->mesh->info.dynamic_provoking =
            nir->info.mesh.primitive_type != MESA_PRIM_POINTS &&
            !shader->mesh->info.flat_heap && opts && opts->mesh_provoking_dynamic;
         shader->info.uses_per_draw_data |= shader->mesh->info.dynamic_provoking;
         shader->mesh->info.max_vertices = nir->info.mesh.max_vertices_out;
         shader->mesh->info.view_mask = state && state->mv ? state->mv->view_mask : 0;
         shader->info.uses_per_draw_data |= shader->mesh->info.view_mask != 0;
         shader->info.num_cull_distances = 0;
         if (prev_stage && prev_stage->info.stage == MESA_SHADER_TASK) {
            shader->mesh->info.has_task = true;
            shader->mesh->info.task_local_size = prev_stage->mesh->info.local_size;
            shader->mesh->info.task_payload_size = prev_stage->mesh->info.payload_size;
            shader->mesh->info.task_grid_bound = prev_stage->mesh->info.task_grid_bound;
         }
      }
   }
   kk_barycentric_shader_info(shader, per_vertex_map);
   if (stage == MESA_SHADER_FRAGMENT &&
       (pixel_envelope || opts->polygon_capture || opts->poly_layer_replay)) {
      shader->info.fs.noperspective_outputs = kk_polygon_noperspective_outputs(nir);
      nir_shader *point_fs = nir_shader_clone(NULL, nir);
      kk_finish_captured_fragment(point_fs, prev_stage, state, opts,
         robustness, pixel_envelope);
      shader->info.polygon_point = true;
      if (!shader->info.depth_bounds_emulation &&
          (pixel_envelope || opts->polygon_regular || opts->poly_layer_replay)) {
         kk_compile_msl(dev, point_fs, state, &shader->polygon[3]);
      } else {
         ralloc_free(point_fs);
      }
      if (conservative_fs) {
         kk_conservative_lower_fs(conservative_fs, &prev_stage->info.polygon);
         if (opts->poly_layer_replay) kk_poly_layer_lower_fs(conservative_fs);
         kk_compile_msl(dev, conservative_fs, state, &shader->polygon[5]);
      }
   }

   if (stage == MESA_SHADER_FRAGMENT && prev_stage &&
       prev_stage->info.stage == MESA_SHADER_MESH &&
       prev_stage->mesh->info.primitive == MESA_PRIM_LINES &&
       state && state->rs &&
       (state->rs->line.mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR ||
        state->rs->line.mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH ||
        BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_LINE_MODE))) {
      nir_shader *line_fs = nir_shader_clone(NULL, nir);
      kk_mesh_line_fragment(line_fs);
      NIR_PASS(_, line_fs, kk_nir_lower_descriptors, false, robustness, 0, NULL);
      kk_compile_msl(dev, line_fs, state, &shader->polygon[3]);
      shader->info.mesh_line = true;
   }

   if (stage == MESA_SHADER_FRAGMENT && prev_stage &&
       prev_stage->info.stage == MESA_SHADER_MESH &&
       prev_stage->mesh->info.primitive == MESA_PRIM_TRIANGLES &&
       kk_mesh_point_possible(state) &&
       BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FRONT_FACE)) {
      nir_shader *point_fs = nir_shader_clone(NULL, nir);
      kk_mesh_point_fragment(point_fs);
      NIR_PASS(_, point_fs, kk_nir_lower_descriptors, false, robustness, 0, NULL);
      kk_compile_msl(dev, point_fs, state, &shader->polygon[6]);
      shader->info.mesh_point_front = true;
   }

   if (stage == MESA_SHADER_FRAGMENT) {
      if (state && (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT)) {
         nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
         nir_shader_intrinsics_pass(nir, kk_line_resolve_coverage,
            nir_metadata_control_flow, nir_imm_float(&b, 1));
      } else if (state && state->rs) {
         kk_line_fragment(nir, false, state);
      }
   }

   unsigned num_cull_distances =
      prev_stage ? prev_stage->info.num_cull_distances : 0;
   /* A GS lowers clip and cull distances on its rasterization VS instead; the
    * stage feeding it has none after linking */
   if (stage == MESA_SHADER_FRAGMENT ||
       (stage == MESA_SHADER_VERTEX && nir->info.next_stage == MESA_SHADER_FRAGMENT) ||
       (stage == MESA_SHADER_TESS_EVAL && nir->info.next_stage == MESA_SHADER_FRAGMENT))
      msl_nir_lower_clip_cull_distance(nir, num_cull_distances);

   /* When using poly to emulate tessellation or GS, the VS and TCS are turned
    * to compute shaders that will be dispatched before the draw call. The TES
    * becomes a VS, or a compute shader when a GS follows. A GS becomes a
    * compute pass plus a VS that rasterizes its output. */
   if (stage == MESA_SHADER_VERTEX) {
      /* VBO lowering needs to go here otherwise, the linking step removes all
       * inputs since we read vertex attributes from UBOs. */
      /* A split body receives canonical attribute bits from its linked fetch
       * module. It must not bake this pipeline's VI state into those loads. */
      if (!(opts && opts->msl_custom && opts->msl_custom->raster_vertex_inputs))
         kk_lower_vs_vbo(nir, state, robustness);
      if (next_stage != MESA_SHADER_FRAGMENT) {
         /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
          * 32-bit, which we support. Lower vertex outputs to scalar. */
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL,
                  NULL);

         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         NIR_PASS(_, nir, kk_nir_lower_vertex_id_zero_base);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
         NIR_PASS(_, nir, poly_nir_lower_sw_vs);
      } else {
         /* Metal's instance_id contains base_instance. When the emulation path
          * is taken, since we launch compute, they correctly get translated.
          * For the non-emulated path we need to subtract base_instance... */
         NIR_PASS(_, nir, msl_nir_lower_instance_id);

         if (per_vertex_map &&
             (per_vertex_map->active || per_vertex_map->canonical_heap)) {
            bool progress = false;
            NIR_PASS(progress, nir, kk_nir_lower_vs_per_vertex_outputs_with_state,
                     per_vertex_map,
                     dev->vk.enabled_features.fragmentShaderBarycentric
                        ? state : NULL);
            if (progress)
               shader->info.uses_per_draw_data = true;
         }
      }
   } else if (stage == MESA_SHADER_TESS_CTRL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TCS inputs & outputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar,
               nir_var_shader_in | nir_var_shader_out, NULL, NULL);

      NIR_PASS(_, nir, poly_nir_lower_tcs, false);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      shader->info.tess.tcs_output_patch_size = nir->info.tess.tcs_vertices_out;
      shader->info.tess.tcs_per_vertex_outputs =
         poly_tcs_per_vertex_outputs(nir);
      shader->info.tess.tcs_nr_patch_outputs =
         util_last_bit(nir->info.patch_outputs_written);
      shader->info.tess.tcs_output_stride = poly_tcs_output_stride(nir);
   } else if (stage == MESA_SHADER_TESS_EVAL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TES inputs to scalar, and outputs too
       * when a GS reads them from memory. */
      nir_variable_mode modes = nir_var_shader_in;
      if (next_stage == MESA_SHADER_GEOMETRY)
         modes |= nir_var_shader_out;
      NIR_PASS(_, nir, nir_lower_io_to_scalar, modes, NULL, NULL);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      bool to_hw_vs = next_stage != MESA_SHADER_GEOMETRY;
      /* This destroys info so it needs to happen after the gather */
      NIR_PASS(_, nir, poly_nir_lower_tes, to_hw_vs);
      if (!to_hw_vs) {
         shader->info.outputs_written = nir->info.outputs_written;
         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
      } else {
         if (per_vertex_map &&
             (per_vertex_map->active || per_vertex_map->canonical_heap)) {
            bool progress = false;
            NIR_PASS(progress, nir, kk_nir_lower_vs_per_vertex_outputs,
                     per_vertex_map);
            if (progress)
               shader->info.uses_per_draw_data = true;
         }
      }
   } else if (stage == MESA_SHADER_GEOMETRY) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower GS inputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in, NULL, NULL);

      nir_shader *count = NULL, *rast = NULL, *pre_gs = NULL;
      nir_shader *capture = NULL, *capture_xfb = NULL;
      bool retained_points = opts->poly_layer_replay &&
         u_reduced_prim(nir->info.gs.output_primitive) == MESA_PRIM_POINTS;
      bool polygon = retained_points || ((opts->polygon_capture || opts->poly_layer_replay) &&
         (u_reduced_prim(nir->info.gs.output_primitive) == MESA_PRIM_TRIANGLES ||
          u_reduced_prim(nir->info.gs.output_primitive) == MESA_PRIM_LINES ||
          u_reduced_prim(nir->info.gs.output_primitive) == MESA_PRIM_POINTS));
      const bool reports = nir->xfb_info || opts->geometry_reports;
      NIR_PASS(_, nir, poly_nir_lower_gs_capture, reports ? &count : NULL, &rast,
               reports ? &pre_gs : NULL,
               &shader->info.gs, &shader->info.polygon,
               (polygon || pixel_envelope) ? &capture : NULL,
               (polygon || pixel_envelope) ? &capture_xfb : NULL,
               true, kk_nir_strip_unread_sparse_access);
      if (!shader->info.gs.side_effects_in_main)
         NIR_PASS(_, nir, kk_nir_strip_unread_sparse_access);
      if (polygon || pixel_envelope) {
         shader->info.polygon_point = polygon;
         nir_shader *point_vs = retained_points ?
            kk_polygon_retained_point_shader(&shader->info.polygon, nir->options) :
            pixel_envelope && mesa_vertices_per_prim(shader->info.gs.mode) < 3 ?
            kk_interlock_source_vertex_shader(&shader->info.polygon, nir->options,
               mesa_vertices_per_prim(shader->info.gs.mode)) :
            kk_polygon_vertex_shader(&shader->info.polygon, nir->options,
               kk_line_effects_for_primitive(state,
                  shader->info.polygon.primitive_vertices), state);
         if (opts->poly_layer_replay) kk_poly_layer_lower_vs(point_vs);
         /* This reader shares the already linked fragment interface with the
          * ordinary GS raster VS, including generated barycentric slots. */
         if (per_vertex_map &&
             (per_vertex_map->active || per_vertex_map->canonical_heap)) {
            bool progress = false;
            NIR_PASS(progress, point_vs, kk_nir_lower_vs_per_vertex_outputs,
                     per_vertex_map);
            if (progress)
               shader->info.uses_per_draw_data = true;
         }
         NIR_PASS(_, point_vs, kk_nir_lower_polygon_scalar_outputs,
                  shader->info.polygon.outputs);
         if (pixel_envelope)
            kk_interlock_source_resolved_cull(point_vs, &shader->info.polygon);
         NIR_PASS(_, point_vs, msl_nir_vs_io_types);
         NIR_PASS(_, point_vs, kk_nir_lower_descriptors, false, robustness, 0, NULL);
         if (pixel_envelope || opts->polygon_regular || opts->poly_layer_replay)
            kk_compile_msl(dev, point_vs, state, &shader->polygon[2]);
         else
            ralloc_free(point_vs);
         if (shader->info.conservative) {
            nir_shader *conservative_vs = kk_conservative_vertex_shader(nir->options);
            if (opts->poly_layer_replay) kk_poly_layer_lower_vs(conservative_vs);
            NIR_PASS(_, conservative_vs, msl_nir_vs_io_types);
            NIR_PASS(_, conservative_vs, kk_nir_lower_descriptors, false, robustness, 0, NULL);
            kk_compile_msl(dev, conservative_vs, state, &shader->polygon[4]);
         }
         nir_shader *programs[] = {capture, capture_xfb};
         for (unsigned i = 0; i < ARRAY_SIZE(programs); ++i) {
            if (!programs[i]) continue;
            programs[i]->info.stage = MESA_SHADER_COMPUTE;
            memset(&programs[i]->info.cs, 0, sizeof(programs[i]->info.cs));
            programs[i]->info.workgroup_size[0] = KK_POLY_WG_SIZE;
            programs[i]->info.workgroup_size[1] = programs[i]->info.workgroup_size[2] = 1;
            msl_preprocess_nir(programs[i]);
            kk_compile_msl_options(dev, programs[i], state, &shader->polygon[i],
                                   opts, NULL, NULL);
         }
      }

      shader->info.has_geometry = true;
      shader->info.geometry = shader->info.gs;
      nir_shader *aux[] = {count, pre_gs};
      for (unsigned i = 0; i < ARRAY_SIZE(aux); ++i) {
         if (!aux[i]) continue;
         shader->info.gs_aux_mask |= BITFIELD_BIT(i);
         aux[i]->info.stage = MESA_SHADER_COMPUTE;
         memset(&aux[i]->info.cs, 0, sizeof(aux[i]->info.cs));
         aux[i]->info.workgroup_size[0] = i ? 1 : KK_POLY_WG_SIZE;
         aux[i]->info.workgroup_size[1] = aux[i]->info.workgroup_size[2] = 1;
         msl_preprocess_nir(aux[i]);
         kk_compile_msl_options(dev, aux[i], state, &shader->gs_aux[i],
                                i == 0 ? &gs_options : opts, NULL, NULL);
      }
      shader->info.geometry_statistics =
         shader->gs_aux[1].uses_pipeline_statistics;

      nir->info.stage = MESA_SHADER_COMPUTE;
      memset(&nir->info.cs, 0, sizeof(nir->info.cs));
      nir->xfb_info = NULL;
      kk_compile_msl_options(dev, nir, state, &shader->gs_main, &gs_options, NULL, NULL);

      /* From here on, nir is the rasterization VS of the GS */
      nir = rast;
      /* Layered point output uses the retained reader compiled above.
       * Never clone this ordinary raster body for physical-layer replay. */

      /* poly selects the rasterized vertex through shader_temp variables,
       * localize them so msl_optimize_nir turns them into SSA */
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      kk_lower_hw_vs(nir, state, shader->info.gs.mode == MESA_PRIM_POINTS);
      msl_nir_lower_clip_cull_distance(nir, 0);

      if (per_vertex_map &&
          (per_vertex_map->active || per_vertex_map->canonical_heap)) {
         bool progress = false;
         NIR_PASS(progress, nir, kk_nir_lower_vs_per_vertex_outputs,
                  per_vertex_map);
         if (progress)
            shader->info.uses_per_draw_data = true;
      }
      /* Descriptors were lowered with the GS, this lowers the system values
       * the hardware vertex lowering added */
      NIR_PASS(_, nir, kk_nir_lower_descriptors, false, robustness, 0, NULL);
   }

   struct kk_compile_options mesh_options;
   if (stage == MESA_SHADER_MESH) {
      mesh_options = *opts;
      mesh_options.mesh_retained_strides = shader->mesh->info.retained_strides;
      mesh_options.mesh_retained_fields = (uint32_t *)shader->mesh->info.retained_fields;
      opts = &mesh_options;
   }
   if (pixel_envelope && stage == MESA_SHADER_FRAGMENT) {
      result = kk_interlock_compile_fragment(dev, shader, nir, prev_stage, state, robustness, pixel_sample_shading);
      if (result != VK_SUCCESS) {
         ralloc_free(nir);
         kk_shader_destroy(&dev->vk, shader, pAllocator);
         return result;
      }
   }
   if (pixel_envelope && stage == MESA_SHADER_FRAGMENT)
      nir_shader_intrinsics_pass(nir, kk_interlock_trim_native_output,
         nir_metadata_control_flow, (void *)state);
   if (shader->info.depth_bounds_emulation && stage == MESA_SHADER_FRAGMENT) {
      /* Every draw of this pipeline uses the transaction. A dynamic enable
       * also compiles the ordinary pipeline, which draws bind while the test
       * is off. Its native attachment executables capture coverage; only the
       * transaction executes the original application body. */
      const struct msl_compile_data *capture = &shader->interlock->program[KK_INTERLOCK_CAPTURE];
      kk_msl_copy(&shader->msl_data[stage], capture);
      kk_msl_copy(&shader->polygon[3], capture);
      ralloc_free(nir);
   } else {
      if (stage == MESA_SHADER_FRAGMENT && KK_EXPERIMENTAL(TILE_RESOLVE) &&
          !opts->msl_custom && !pixel_envelope && state && state->rp &&
          state->rp->custom_resolve)
         kk_compile_tile_variant(dev, shader, nir, state);
      kk_compile_msl_options(dev, nir, state, &shader->msl_data[stage], opts,
                             NULL, &shader->info.framebuffer_read_mask);
   }

   kk_shader_sampler_info(shader);
   *shader_out = shader;

   return result;
}

static const struct vk_pipeline_robustness_state rs_none = {
   .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

VkResult
kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                      const VkAllocationCallbacks *alloc,
                      struct kk_shader **shader_out)
{
   const struct kk_physical_device *pdev = kk_device_physical(dev);

   assert(nir->info.stage == MESA_SHADER_COMPUTE);
   if (nir->options == NULL)
      nir->options = kk_get_nir_options((struct vk_physical_device *)&pdev->vk,
                                        nir->info.stage, &rs_none);

   struct kk_shader *shader = NULL;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   VkResult result =
      kk_compile_shader(dev, nir, NULL, &rs_none, NULL, NULL, alloc, &shader, false);
   if (result != VK_SUCCESS)
      return result;

   *shader_out = shader;

   return VK_SUCCESS;
}

static void
nir_opts(nir_shader *nir, void *data)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);

      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_licm, NULL);

      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &(nir_opt_peephole_select_options){
                  .limit = 8,
                  .expensive_alu_ok = true,
                  .discard_ok = true,
               });

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static nir_shader *
get_empty_nir(struct kk_device *dev, mesa_shader_stage stage,
              const struct vk_graphics_pipeline_state *state,
              kk_feature_key features)
{
   nir_shader *nir = nir_shader_create(
      NULL, stage,
      kk_get_nir_options(&kk_device_physical(dev)->vk, stage, NULL));

   nir_function *function = nir_function_create(nir, "main_entrypoint");
   function->is_entrypoint = true;
   nir_function_impl_create(function);

   const struct vk_pipeline_robustness_state no_robustness = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED,
      .null_uniform_buffer_descriptor = false,
      .null_storage_buffer_descriptor = false,
   };
   kk_lower_nir(dev, nir, false, &no_robustness, 0u, NULL, state, features, NULL, NULL, false, false, false);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}

static VkResult
kk_compile_compute_with_library(struct kk_device *device, struct kk_shader *shader,
   const struct msl_compile_data *data, uint32_t local_size_threads,
   mtl_compute_pipeline_state **pipe, bool indirect,
   mtl_function_descriptor **retained_function, mtl_library *library)
{
   if (library == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   mtl_function_descriptor *function = NULL;
   VkResult result = kk_msl_function_sampler_base(device, data, library, data->entrypoint_name,
                                   &function);
   if (result != VK_SUCCESS) {
      mtl_release(library);
      return result;
   }

   mtl_compute_pipeline_state *pipeline = NULL;
   result = kk_sampler_create_compute(device, shader, function,
      data->uses_sampler_emulation, data->requires_sampler_emulation,
      local_size_threads, indirect, &pipeline, false);
   if (pipeline && retained_function)
      *retained_function = mtl_retain(function);
   mtl_release(function);
   mtl_release(library);

   if (result != VK_SUCCESS)
      return result;

   *pipe = pipeline;

   return VK_SUCCESS;
}

static VkResult
kk_compile_compute_pipeline_mode_body(struct kk_device *device, struct kk_shader *shader,
                            const struct msl_compile_data *data,
                            uint32_t local_size_threads,
                            mtl_compute_pipeline_state **pipe, bool indirect,
                            mtl_function_descriptor **retained_function)
{
   struct kk_physical_device *pdev = kk_device_physical(device);

   mtl_library *library = KK_PERF_CALL(device, KK_PERF_METAL_LIBRARY, mtl_new_library(
      device->mtl_compiler_handle, data->code, kk_msl_language_version(data, pdev->info.msl_version),
      MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST));
   return kk_compile_compute_with_library(device, shader, data, local_size_threads,
      pipe, indirect, retained_function, library);
}

static VkResult
kk_compile_compute_pipeline_mode(struct kk_device *device, struct kk_shader *shader,
                            const struct msl_compile_data *data,
                            uint32_t local_size_threads,
                            mtl_compute_pipeline_state **pipe, bool indirect,
                            mtl_function_descriptor **retained_function)
{
   void *foreground = mtl_compiler_foreground_begin(device->mtl_compiler_handle);
   VkResult result = kk_compile_compute_pipeline_mode_body(device, shader, data, local_size_threads, pipe, indirect, retained_function);
   mtl_compiler_foreground_end(foreground);
   return result;
}

static VkResult
kk_compile_compute_pipeline(struct kk_device *device, struct kk_shader *shader,
                            const struct msl_compile_data *data,
                            uint32_t threads, mtl_compute_pipeline_state **pipe)
{
   return kk_compile_compute_pipeline_mode(device, shader, data, threads, pipe, false, NULL);
}

static VkResult
kk_compile_async_compute(struct kk_device *device, struct kk_shader *shader)
{
   const struct msl_compile_data *data = &shader->msl_data[MESA_SHADER_COMPUTE];
   struct kk_physical_device *pdev = kk_device_physical(device);
   mtl_library *library = KK_PERF_CALL(device, KK_PERF_METAL_LIBRARY,
      mtl_new_library_async_wait(device->mtl_compiler_handle, data->code,
         kk_msl_language_version(data, pdev->info.msl_version), MTL_MATH_MODE_FAST,
         MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST));
   struct mtl_size local = shader->info.cs.local_size;
   return kk_compile_compute_with_library(device, shader, data, local.x * local.y * local.z,
                                          &shader->pipeline.cs, false, NULL, library);
}

VkResult
kk_compile_indirect_compute_pipeline(struct kk_device *device, struct kk_shader *shader,
   const struct msl_compile_data *data, uint32_t threads,
   mtl_compute_pipeline_state **pipe)
{
   return kk_compile_compute_pipeline_mode(device, shader, data, threads, pipe, true, NULL);
}

VkResult
kk_shader_get_statistics_pre_gs(struct kk_device *device, struct kk_shader *shader,
                               mtl_compute_pipeline_state **pipeline)
{
   struct kk_statistics_pre_gs *statistics = kk_statistics_pre_gs(shader);
   *pipeline = p_atomic_read(&statistics->pipeline);
   if (*pipeline)
      return kk_sampler_compute_pipeline(device, shader, *pipeline, pipeline);
   struct kk_attachment_pipelines *cache = shader->attachment_pipelines;
   simple_mtx_lock(&cache->mutex);
   mtl_compute_pipeline_state *compiled = statistics->pipeline;
   VkResult result = VK_SUCCESS;
   if (!compiled) {
      mtl_function_descriptor *function =
         mtl_specialize_pipeline_statistics(statistics->function);
      if (!function) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
      } else {
         result = kk_sampler_create_compute(device, shader, function,
            shader->gs_aux[1].uses_sampler_emulation,
            shader->gs_aux[1].requires_sampler_emulation,
            1, false, &compiled, true);
         mtl_release(function);
         if (compiled)
            p_atomic_set(&statistics->pipeline, compiled);
         else
            result = VK_ERROR_INVALID_SHADER_NV;
      }
   }
   *pipeline = compiled;
   simple_mtx_unlock(&cache->mutex);
   return result == VK_SUCCESS ?
      kk_sampler_compute_pipeline(device, shader, compiled, pipeline) : result;
}

static mtl_depth_stencil_state *
kk_create_ds_state(struct kk_device *device,
                   const struct kk_depth_stencil_key *key)
{
   mtl_stencil_descriptor *front = NULL;
   mtl_stencil_descriptor *back = NULL;
   mtl_depth_stencil_descriptor *descriptor =
      mtl_new_depth_stencil_descriptor();
   mtl_depth_stencil_descriptor_set_depth_write_enabled(
      descriptor, (key->ops >> 3) & 1);
   mtl_depth_stencil_descriptor_set_depth_compare_function(
      descriptor, key->ops & 7);

   if (key->ops & (1 << 4)) {
      back = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         back, (key->ops >> 20) & 7);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         back, (key->ops >> 17) & 7);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         back, (key->ops >> 23) & 7);
      mtl_stencil_descriptor_set_stencil_compare_function(
         back, (key->ops >> 26) & 7);
      mtl_stencil_descriptor_set_read_mask(back,
                                           key->back_read);
      mtl_stencil_descriptor_set_write_mask(back,
                                            key->back_write);
      mtl_depth_stencil_descriptor_set_back_face_stencil(descriptor, back);

      front = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         front, (key->ops >> 8) & 7);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         front, (key->ops >> 5) & 7);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         front, (key->ops >> 11) & 7);
      mtl_stencil_descriptor_set_stencil_compare_function(
         front, (key->ops >> 14) & 7);
      mtl_stencil_descriptor_set_read_mask(front,
                                           key->front_read);
      mtl_stencil_descriptor_set_write_mask(front,
                                            key->front_write);
      mtl_depth_stencil_descriptor_set_front_face_stencil(descriptor, front);
   }

   mtl_depth_stencil_state *state =
      KK_PERF_CALL(device, KK_PERF_METAL_PIPELINE,
         mtl_new_depth_stencil_state(device->mtl_handle, descriptor));

   if (front)
      mtl_release(front);
   if (back)
      mtl_release(back);
   mtl_release(descriptor);

   return state;
}

/* Native depth/stencil objects are immutable. Keep a bounded device cache,
 * shared by pipeline creation and dynamic state, with an independent reference
 * for every caller. Unused stencil fields do not distinguish native states. */
struct kk_ds_cache_entry {
   struct kk_depth_stencil_key key;
   mtl_depth_stencil_state *state;
};

static uint32_t
kk_ds_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct kk_depth_stencil_key));
}

static bool
kk_ds_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct kk_depth_stencil_key)) == 0;
}

static struct kk_depth_stencil_key
kk_ds_key_from_info(const struct kk_shader_info *info)
{
   struct kk_depth_stencil_key key = {
      .ops = info->vs.depth_compare_op | (info->vs.has_depth_write << 3) |
             (info->vs.has_stencil_test << 4),
   };
   if (info->vs.has_stencil_test) {
      key.ops |= (info->vs.stencil_front.fail << 5) |
                 (info->vs.stencil_front.depth_fail << 8) |
                 (info->vs.stencil_front.pass << 11) |
                 (info->vs.stencil_front.compare << 14) |
                 (info->vs.stencil_back.fail << 17) |
                 (info->vs.stencil_back.depth_fail << 20) |
                 (info->vs.stencil_back.pass << 23) |
                 (info->vs.stencil_back.compare << 26);
      key.front_read = info->vs.stencil_front.compare_mask;
      key.front_write = info->vs.stencil_front.write_mask;
      key.back_read = info->vs.stencil_back.compare_mask;
      key.back_write = info->vs.stencil_back.write_mask;
   }

   return key;
}

static mtl_depth_stencil_state *
kk_compile_ds_key(struct kk_device *device,
                  const struct kk_depth_stencil_key *key)
{
   simple_mtx_lock(&device->depth_stencil_cache_mutex);
   if (!device->depth_stencil_cache)
      device->depth_stencil_cache =
         _mesa_hash_table_create(NULL, kk_ds_key_hash, kk_ds_key_equal);
   struct hash_table *cache = device->depth_stencil_cache;
   struct hash_entry *found = cache ? _mesa_hash_table_search(cache, key) : NULL;
   if (found) {
      struct kk_ds_cache_entry *entry = found->data;
      mtl_depth_stencil_state *state = mtl_retain(entry->state);
      simple_mtx_unlock(&device->depth_stencil_cache_mutex);
      return state;
   }

   /* Creation is cheap native state setup, not shader compilation. Holding
    * this cache's mutex prevents duplicate objects on concurrent misses. */
   mtl_depth_stencil_state *state = kk_create_ds_state(device, key);
   if (state && cache && cache->entries < 1024) {
      struct kk_ds_cache_entry *entry = ralloc(cache, struct kk_ds_cache_entry);
      if (entry) {
         entry->key = *key;
         entry->state = state;
         if (_mesa_hash_table_insert(cache, &entry->key, entry))
            mtl_retain(state); /* Cache ownership; caller keeps creation ref. */
         else
            ralloc_free(entry);
      }
   }
   /* A full cache or host allocation failure preserves ordinary creation. */
   simple_mtx_unlock(&device->depth_stencil_cache_mutex);
   return state;
}

static mtl_depth_stencil_state *
kk_compile_ds_state(struct kk_device *device, struct kk_shader_info *info)
{
   struct kk_depth_stencil_key key = kk_ds_key_from_info(info);
   return kk_compile_ds_key(device, &key);
}

void
kk_depth_stencil_cache_finish(struct kk_device *device)
{
   if (device->depth_stencil_cache) {
      hash_table_foreach(device->depth_stencil_cache, entry) {
         struct kk_ds_cache_entry *ds = entry->data;
         mtl_release(ds->state);
      }
      _mesa_hash_table_destroy(device->depth_stencil_cache, NULL);
   }
   simple_mtx_destroy(&device->depth_stencil_cache_mutex);
}

static void
kk_gather_ds_info(const struct vk_depth_stencil_state *ds, bool has_depth,
                  bool has_stencil, struct kk_shader_info *info)
{
   /* Depth */
   if (has_depth && ds->depth.test_enable) {
      info->vs.has_depth_write = ds->depth.write_enable;
      info->vs.depth_compare_op = ds->depth.compare_op;
   } else {
      info->vs.has_depth_write = false;
      info->vs.depth_compare_op = VK_COMPARE_OP_ALWAYS;
   }

   /* Stencil */
   info->vs.has_stencil_test = has_stencil && ds->stencil.test_enable;
   if (info->vs.has_stencil_test) {
      info->vs.stencil_back.depth_fail = ds->stencil.back.op.depth_fail;
      info->vs.stencil_back.fail = ds->stencil.back.op.fail;
      info->vs.stencil_back.pass = ds->stencil.back.op.pass;
      info->vs.stencil_back.compare = ds->stencil.back.op.compare;
      info->vs.stencil_back.compare_mask = ds->stencil.back.compare_mask;
      info->vs.stencil_back.write_mask = ds->stencil.back.write_mask;

      info->vs.stencil_front.depth_fail = ds->stencil.front.op.depth_fail;
      info->vs.stencil_front.fail = ds->stencil.front.op.fail;
      info->vs.stencil_front.pass = ds->stencil.front.op.pass;
      info->vs.stencil_front.compare = ds->stencil.front.op.compare;
      info->vs.stencil_front.compare_mask = ds->stencil.front.compare_mask;
      info->vs.stencil_front.write_mask = ds->stencil.front.write_mask;
   }
}

static struct kk_depth_stencil_key
kk_ds_key_from_dynamic(const struct vk_depth_stencil_state *ds,
                       bool has_depth, bool has_stencil)
{
   struct kk_depth_stencil_key key = {
      .ops = has_depth && ds->depth.test_enable
                ? ds->depth.compare_op | (ds->depth.write_enable << 3)
                : VK_COMPARE_OP_ALWAYS,
   };
   if (has_stencil && ds->stencil.test_enable) {
      key.ops |= (1 << 4) |
                 (ds->stencil.front.op.fail << 5) |
                 (ds->stencil.front.op.depth_fail << 8) |
                 (ds->stencil.front.op.pass << 11) |
                 (ds->stencil.front.op.compare << 14) |
                 (ds->stencil.back.op.fail << 17) |
                 (ds->stencil.back.op.depth_fail << 20) |
                 (ds->stencil.back.op.pass << 23) |
                 (ds->stencil.back.op.compare << 26);
      key.front_read = ds->stencil.front.compare_mask;
      key.front_write = ds->stencil.front.write_mask;
      key.back_read = ds->stencil.back.compare_mask;
      key.back_write = ds->stencil.back.write_mask;
   }
   return key;
}

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                              bool has_depth, bool has_stencil)
{
   struct kk_depth_stencil_key key =
      kk_ds_key_from_dynamic(ds, has_depth, has_stencil);
   return kk_compile_ds_key(device, &key);
}

mtl_depth_stencil_state *
kk_update_dynamic_ds_state(struct kk_device *device,
                           const struct vk_depth_stencil_state *ds,
                           bool has_depth, bool has_stencil,
                           struct kk_depth_stencil_key *previous_key,
                           mtl_depth_stencil_state *previous_state)
{
   struct kk_depth_stencil_key key =
      kk_ds_key_from_dynamic(ds, has_depth, has_stencil);
   /* A new encoder needs the same native bind, not another shared-cache
    * lookup and reference transfer for the state this command already owns. */
   if (previous_state && kk_ds_key_equal(previous_key, &key))
      return previous_state;

   mtl_depth_stencil_state *state = kk_compile_ds_key(device, &key);
   mtl_release(previous_state);
   *previous_key = key;
   return state;
}

static void
kk_msl_copy(struct msl_compile_data *dst, const struct msl_compile_data *src)
{
   /* Requirements belong to the source, including stage specialization.
    * Copy them together so new compiler outputs survive graphics linking. */
   *dst = *src;
   dst->code = ralloc_strdup(NULL, src->code);
   dst->entrypoint_name = ralloc_strdup(NULL, src->entrypoint_name);
}

/* Copies all msl shader data to the vertex and gathers information for pipeline
 * compilation. */
static void
gather_graphics_pipeline_create_info(
   const struct vk_graphics_pipeline_state *state, struct kk_shader **shaders,
   uint32_t shader_count)
{
   assert(state && shader_count >= 2 &&
          "state, vertex and fragment shaders are a must");
   struct kk_shader *vs = shaders[shaders[0]->info.stage == MESA_SHADER_TASK ? 1 : 0];
   struct kk_shader_info *info = &vs->info;
   /* A shared pre-raster body did not know the final VI state. */
   info->vs.dynamic_vi = !kk_vi_is_static(state);

   /* Render pass data */
   const struct vk_render_pass_state *rp = state->rp;
   bool has_depth = rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   bool has_stencil = rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;
   {
      info->vs.color_attachment_count = rp->color_attachment_count;
      for (uint8_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         info->vs.rt_formats[i] = MTL_PIXEL_FORMAT_INVALID;
      }
      for (uint8_t i = 0u; i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         VkFormat format = state->rp->color_attachment_formats[i];
         info->vs.rt_formats[logical_index] =
            format == VK_FORMAT_UNDEFINED
               ? MTL_PIXEL_FORMAT_INVALID
               : vk_format_to_mtl_pixel_format(format);
      }
      info->vs.d_format =
         has_depth ? vk_format_to_mtl_pixel_format(rp->depth_attachment_format)
                   : MTL_PIXEL_FORMAT_INVALID;
      info->vs.s_format =
         has_stencil
            ? vk_format_to_mtl_pixel_format(rp->stencil_attachment_format)
            : MTL_PIXEL_FORMAT_INVALID;

      bool poly_multiview = state->mv->view_mask &&
         (state->shader_stages & (VK_SHADER_STAGE_GEOMETRY_BIT |
                                 VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT));
      /* Poly already replays the stages for one view at a time. */
      info->vs.view_mask = poly_multiview ? 1u : state->mv->view_mask;
   }

   info->vs.has_ds = has_static_depth_stencil_state(state);
   if (info->vs.has_ds)
      kk_gather_ds_info(state->ds, has_depth, has_stencil, info);

   info->vs.dynamic_multisample =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) ||
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE);
   info->vs.dynamic_rasterization_samples =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   info->vs.dynamic_write_masks =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_WRITE_MASKS) ||
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES);
   info->vs.has_ms = state->ms != NULL;
   info->vs.sample_count = 1u;
   if (info->vs.has_ms) {
      const struct vk_multisample_state *ms = state->ms;
      info->vs.sample_count = MAX2(ms->rasterization_samples, 1);
   }

   /* We need to store all other stage sources in the vertex too otherwise we
    * won't be able to create the whole pipeline correctly. */
   struct kk_shader *gs = NULL;
   for (uint32_t i = 0; i < shader_count; ++i) {
      struct kk_shader *s = shaders[i];
      if (s == vs) continue;
      mesa_shader_stage stage = s->info.stage;
      kk_msl_copy(&vs->msl_data[stage], &s->msl_data[stage]);
      if (stage == MESA_SHADER_FRAGMENT && s->interlock) {
         kk_interlock_shader_finish(vs->interlock);
         vs->interlock = kk_interlock_shader_ref(s->interlock);
         info->interlock_envelope = true;
         info->depth_bounds_emulation |= s->info.depth_bounds_emulation;
      }

      if (stage == MESA_SHADER_FRAGMENT)
      {
         info->framebuffer_read_mask = s->info.framebuffer_read_mask;
         info->reads_ms_texture = s->info.reads_ms_texture;
         kk_gather_native_blend(info, state, s);
      }
      if (stage == MESA_SHADER_FRAGMENT && s->info.has_tile) {
         info->has_tile = true;
         kk_msl_copy(&vs->tile_msl, &s->tile_msl);
      }
      info->vs.additional_stages_bits |= BITFIELD_BIT(stage);
      if (stage == MESA_SHADER_FRAGMENT && (info->polygon_point || info->poly_layer_replay || info->interlock_envelope))
         kk_msl_copy(&vs->polygon[3], &s->polygon[3]);
      if (stage == MESA_SHADER_FRAGMENT && s->info.mesh_line) {
         info->mesh_line = true;
         kk_msl_copy(&vs->polygon[3], &s->polygon[3]);
      }
      if (stage == MESA_SHADER_FRAGMENT && s->info.mesh_point_front) {
         info->mesh_point_front = true;
         kk_msl_copy(&vs->polygon[6], &s->polygon[6]);
      }
      if (stage == MESA_SHADER_FRAGMENT && info->conservative)
         kk_msl_copy(&vs->polygon[5], &s->polygon[5]);
      if (stage == MESA_SHADER_FRAGMENT)
         info->conservative_full_coverage |= s->info.conservative_full_coverage;

      if (s->info.stage == MESA_SHADER_TESS_CTRL)
         info->vs.tess_local_thread_size = s->info.tess.tcs_output_patch_size;

      if (s->info.stage == MESA_SHADER_GEOMETRY) {
         kk_msl_copy(&vs->gs_main, &s->gs_main);
         info->polygon_point = s->info.polygon_point;
         info->conservative = s->info.conservative;
         if (info->conservative) kk_msl_copy(&vs->polygon[4], &s->polygon[4]);
         info->polygon = s->info.polygon;
         if (info->polygon_point || info->poly_layer_replay || info->interlock_envelope) {
            for (unsigned j = 0; j < 3; ++j)
               if (s->polygon[j].code) kk_msl_copy(&vs->polygon[j], &s->polygon[j]);
         }
         info->has_geometry = true;
         info->geometry_statistics = s->info.geometry_statistics;
         info->geometry = s->info.gs;
         info->gs_aux_mask = s->info.gs_aux_mask;
         u_foreach_bit(i, info->gs_aux_mask)
            kk_msl_copy(&vs->gs_aux[i], &s->gs_aux[i]);
         gs = s;
      }
   }

   uint8_t topology;
   if (vs->info.stage == MESA_SHADER_MESH) {
      /* One executable owns every linked stage, including cache restores. */
      for (uint32_t i = 0; i < shader_count; ++i)
         info->uses_per_draw_data |= shaders[i]->info.uses_per_draw_data;
      topology = vs->mesh->info.primitive == MESA_PRIM_POINTS
         ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
         : vs->mesh->info.primitive == MESA_PRIM_LINES
            ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   } else {
      topology = state->ia->primitive_topology;
   }
   if (info->vs.additional_stages_bits & BITFIELD_BIT(MESA_SHADER_TESS_CTRL)) {
      /* TODO_KOSMICKRISP Hackity hack */
      struct kk_shader *tesc = shaders[1];
      struct kk_shader *tese = shaders[2];

      struct kk_tess_info info =
         kk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (info.points) {
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      } else if (info.mode == TESS_PRIMITIVE_ISOLINES) {
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      } else {
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      }
   }

   if (gs) {
      /* Only the topology class matters here */
      enum mesa_prim prim = u_reduced_prim(gs->info.gs.mode);
      if (prim == MESA_PRIM_POINTS)
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      else if (prim == MESA_PRIM_LINES)
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      else
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   }

   info->vs.topology =
      vk_primitive_topology_to_mtl_primitive_topology_class(topology);
   info->vs.polygon_topology = info->polygon_point ?
      kk_polygon_raster_topology(info->polygon.primitive_vertices,
         state->rs->polygon_mode, state->rs->line.mode) : info->vs.topology;
}

static void
kk_configure_render_pipeline(struct kk_device *device, struct kk_shader *vs,
                             struct kk_pipeline_handles *pipe,
                             mtl_render_pipeline_descriptor *pipeline_descriptor,
                             unsigned polygon)
{
   /* If color attachments are reordered there might be unused / invalid gaps
    * in the array so need to check them all, not just first
    * color_attachment_count entries.
    */
   for (uint8_t i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      if (vs->info.vs.rt_formats[i] != MTL_PIXEL_FORMAT_INVALID)
         mtl_render_pipeline_descriptor_set_color_attachment_format(
            pipeline_descriptor, i, vs->info.vs.rt_formats[i]);
   }

   kk_configure_native_blend(&vs->info, pipeline_descriptor);

   if (vs->info.vs.has_ds && !polygon) {
      pipe->gfx.ds_handle = kk_compile_ds_state(device, &vs->info);
   }

   if (vs->info.vs.view_mask && vs->info.stage != MESA_SHADER_MESH) {
      uint32_t max_amplification = util_bitcount(vs->info.vs.view_mask);
      mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
         pipeline_descriptor, max_amplification);
   }

   if (vs->info.vs.has_ms) {
      mtl_render_pipeline_descriptor_set_raster_sample_count(
         pipeline_descriptor, vs->info.vs.sample_count);
   }

}

static VkResult
kk_record_render_descriptor(struct kk_device *device, struct kk_shader *shader,
                             mtl_render_pipeline_descriptor *descriptor,
                             unsigned kind, bool statistics, uint32_t sampler_stages,
                             uint32_t sampler_required)
{
   if (!sampler_stages && !statistics && !shader->info.geometry_statistics &&
       !kk_attachment_dynamic_variants(device, shader))
      return VK_SUCCESS;
   VkResult result = kk_attachment_pipelines_create(device, shader);
   if (result != VK_SUCCESS)
      return result;
   struct kk_attachment_pipelines *cache = shader->attachment_pipelines;
   simple_mtx_lock(&cache->mutex);
   if (!cache->descriptor[kind]) {
      cache->descriptor[kind] = mtl_retain(descriptor);
      cache->statistics[kind] = statistics;
      cache->sampler_stages[kind] = sampler_stages;
      cache->sampler_required[kind] = sampler_required;
      if (sampler_stages) p_atomic_set(&cache->sampler_render, true);
      cache->topology[kind] = (kind == KK_PIPELINE_CONSERVATIVE ||
                               kind == KK_PIPELINE_MESH_LINE) ?
         MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE : kind == KK_PIPELINE_POLYGON ?
         shader->info.vs.polygon_topology : shader->info.vs.topology;
   }
   simple_mtx_unlock(&cache->mutex);
   return VK_SUCCESS;
}

#include "kk_mesh_pipeline.h"

#include "kk_geometry_reports.h"

struct kk_lazy_polygon {
   bool gs_mesh;
   bool fsr_coarse;
   /* Release-stored as the build's last write; see kk_lazy_polygon_run. */
   bool published;
   util_once_flag once;
   VkResult result;
   struct kk_device *device;
   struct kk_shader *shader;
};

static VkResult
kk_compile_graphics_prerender(struct kk_device *device, struct kk_shader *vs,
                             mesa_shader_stage *raster_stage)
{
   struct kk_pipeline_handles *pipe = &vs->pipeline;
   mesa_shader_stage vs_stage = MESA_SHADER_VERTEX;
   VkResult result = VK_SUCCESS;
   uint32_t stages_bits = vs->info.vs.additional_stages_bits;
   /* Built into locals and published whole, so the shader's pre-render slots
    * and count only ever hold a complete set (or the empty one on failure). */
   mtl_compute_pipeline_state *built[ARRAY_SIZE(pipe->gfx.pre_render)] = {0};
   uint32_t count = util_bitcount(stages_bits) - 1u;
   for (uint32_t i = 0u; i < count && result == VK_SUCCESS; ++i) {
      uint32_t local_thread_size = vs_stage == MESA_SHADER_TESS_CTRL
                                      ? vs->info.vs.tess_local_thread_size
                                      : KK_POLY_WG_SIZE;
      result = kk_compile_compute_pipeline(device, vs, &vs->msl_data[vs_stage],
                                           local_thread_size, &built[i]);
      vs_stage = u_bit_scan(&stages_bits);
   }

   /* The GS compute pass is the last pre-render pipeline, its rasterization VS
    * pairs with the FS. */
   if (result == VK_SUCCESS &&
       (vs->info.vs.additional_stages_bits & BITFIELD_BIT(MESA_SHADER_GEOMETRY)))
      result = kk_compile_compute_pipeline(device, vs, &vs->gs_main, KK_POLY_WG_SIZE,
                                           &built[count++]);

   if (result != VK_SUCCESS) {
      for (uint32_t i = 0u; i < ARRAY_SIZE(built); ++i)
         if (built[i]) mtl_release(built[i]);
      return VK_ERROR_INVALID_SHADER_NV;
   }
   for (uint32_t i = 0u; i < count; ++i)
      pipe->gfx.pre_render[i] = built[i];
   pipe->gfx.pre_render_count = count;
   *raster_stage = vs_stage;
   return VK_SUCCESS;
}

/* A library owns its function descriptor independently of a render PSO.
 * The descriptor retains its library, source identity and base constants. */
static VkResult
kk_compile_graphics_module(struct kk_device *device,
   const struct msl_compile_data *data, bool linkable,
   mtl_function_descriptor **function)
{
   struct kk_physical_device *pdev = kk_device_physical(device);
   *function = NULL;
   mtl_library *library = KK_PERF_CALL(device, KK_PERF_METAL_LIBRARY,
      (linkable ? mtl_new_linkable_library : mtl_new_library)(
         device->mtl_compiler_handle, data->code,
         kk_msl_language_version(data, pdev->info.msl_version),
         MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST));
   if (!library)
      return VK_ERROR_INVALID_SHADER_NV;
   VkResult result = kk_msl_function_sampler_base(device, data, library,
      data->entrypoint_name, function);
   mtl_release(library);
   return result;
}

VkResult
kk_compile_graphics_stage(struct kk_device *device,
   const struct msl_compile_data *data, mtl_function_descriptor **function)
{
   return kk_compile_graphics_module(device, data, false, function);
}

/* Borrow immutable compiled stage descriptors; this step creates the native
 * render PSO and never translates NIR or compiles an MSL library. Metal may
 * still run its PSO backend for a new pair or attachment configuration. */
VkResult
kk_link_graphics_stages_with_libraries(struct kk_device *device, struct kk_shader *vs,
   const struct msl_compile_data *vs_data, const struct msl_compile_data *fs_data,
   mtl_function_descriptor *vertex_function,
   mtl_function_descriptor *fragment_function, unsigned polygon,
   const struct kk_graphics_link_dependencies *dependencies)
{
   assert(vertex_function && fragment_function);
   struct kk_pipeline_handles *pipe = &vs->pipeline;
   const bool fsr_coarse = polygon == KK_PIPELINE_FSR_COARSE;
   VkResult result = VK_SUCCESS;
   mtl_render_pipeline_descriptor *pipeline_descriptor =
      mtl_new_render_pipeline_descriptor();
   mtl_render_pipeline_descriptor_set_vertex_shader(pipeline_descriptor,
                                                    vertex_function);
   mtl_render_pipeline_descriptor_set_fragment_shader(pipeline_descriptor,
                                                      fragment_function);

   if (dependencies) {
      mtl_render_pipeline_descriptor_set_private_functions(pipeline_descriptor,
         true, dependencies->vertex_count, dependencies->vertex);
      mtl_render_pipeline_descriptor_set_private_functions(pipeline_descriptor,
         false, dependencies->fragment_count, dependencies->fragment);
   }

   /* Layered rendering in Metal requires setting primitive topology class */
   mtl_render_pipeline_descriptor_set_input_primitive_topology(
      pipeline_descriptor, polygon == 2 ? MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE :
         polygon && !fsr_coarse ? vs->info.vs.polygon_topology : vs->info.vs.topology);

   kk_configure_render_pipeline(device, vs, pipe, pipeline_descriptor, polygon);

   uint32_t sampler_stages =
      (vs_data->uses_sampler_emulation ? MTL_SAMPLER_EMULATION_VERTEX : 0) |
      (fs_data->uses_sampler_emulation ? MTL_SAMPLER_EMULATION_FRAGMENT : 0);
   uint32_t sampler_required =
      (vs_data->requires_sampler_emulation ? MTL_SAMPLER_EMULATION_VERTEX : 0) |
      (fs_data->requires_sampler_emulation ? MTL_SAMPLER_EMULATION_FRAGMENT : 0);
   mtl_render_pipeline_state *render = kk_attachment_compile_pipeline(device, vs,
      pipeline_descriptor, sampler_stages, sampler_required);
   if (fsr_coarse) pipe->gfx.fsr_coarse_render = render;
   else if (polygon == 2) pipe->gfx.conservative_render = render;
   else if (polygon) pipe->gfx.polygon_render = render;
   else pipe->gfx.render = render;
   if (render == NULL)
      result = VK_ERROR_INVALID_SHADER_NV;

   if (render)
      result = kk_record_render_descriptor(device, vs, pipeline_descriptor,
                                          polygon, fs_data->uses_pipeline_statistics,
                                          sampler_stages, sampler_required);
   mtl_release(pipeline_descriptor);

   return result;
}

VkResult
kk_link_graphics_stages(struct kk_device *device, struct kk_shader *vs,
   const struct msl_compile_data *vs_data, const struct msl_compile_data *fs_data,
   mtl_function_descriptor *vertex_function,
   mtl_function_descriptor *fragment_function, unsigned polygon)
{
   return kk_link_graphics_stages_with_libraries(device, vs, vs_data, fs_data,
      vertex_function, fragment_function, polygon, NULL);
}

static VkResult
kk_compile_graphics_pipeline_native_body(struct kk_device *device, struct kk_shader *vs, unsigned polygon)
{
   struct kk_physical_device *pdev = kk_device_physical(device);
   VkResult result = VK_SUCCESS;
   mesa_shader_stage vs_stage = MESA_SHADER_VERTEX;
   /* A complete native pair does not consume the optional compute siblings. */
   if (!polygon && !vs->lazy_polygon) {
      result = kk_compile_graphics_prerender(device, vs, &vs_stage);
      if (result != VK_SUCCESS)
         return result;
   }
   const bool fsr_coarse = polygon == KK_PIPELINE_FSR_COARSE;
   const struct msl_compile_data *vs_data = fsr_coarse ? &vs->fsr_coarse[0] :
      polygon ? &vs->polygon[2 * polygon] :
      vs->info.polygon_native ? &vs->polygon_native : &vs->msl_data[vs_stage];
   const struct msl_compile_data *fs_data = fsr_coarse ? &vs->fsr_coarse[1] :
      polygon ? &vs->polygon[2 * polygon + 1] :
      vs->info.polygon_native ? &vs->polygon_native_fs : &vs->msl_data[MESA_SHADER_FRAGMENT];
   const struct mtl_library_source sources[2] = {
      {vs_data->code, kk_msl_language_version(vs_data, pdev->info.msl_version)},
      {fs_data->code, kk_msl_language_version(fs_data, pdev->info.msl_version)},
   };
   mtl_library *libraries[2];
   if (!KK_PERF_CALL(device, KK_PERF_METAL_LIBRARY_PAIR,
                    mtl_new_library_pair(device->mtl_compiler_handle, sources,
                       MTL_MATH_MODE_FAST,
                       MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST, libraries)))
      return VK_ERROR_INVALID_SHADER_NV;
   mtl_library *vertex_library = libraries[0];
   mtl_library *fragment_library = libraries[1];
   mtl_function_descriptor *vertex_function = NULL;
   result = kk_msl_function_sampler_base(device, vs_data, vertex_library,
                            vs_data->entrypoint_name, &vertex_function);
   if (result != VK_SUCCESS) {
      mtl_release(fragment_library);
      mtl_release(vertex_library);
      return result;
   }

   mtl_function_descriptor *fragment_function = NULL;
   result = kk_msl_function_sampler_base(device, fs_data, fragment_library,
                            fs_data->entrypoint_name, &fragment_function);
   if (result != VK_SUCCESS) {
      mtl_release(vertex_function);
      mtl_release(fragment_library);
      mtl_release(vertex_library);
      return result;
   }

   result = kk_link_graphics_stages(device, vs, vs_data, fs_data,
      vertex_function, fragment_function, polygon);
   mtl_release(fragment_function);
   mtl_release(fragment_library);
   mtl_release(vertex_function);
   mtl_release(vertex_library);
   return result;
}

static VkResult
kk_compile_graphics_pipeline_native(struct kk_device *device, struct kk_shader *vs, unsigned polygon)
{
   void *foreground = mtl_compiler_foreground_begin(device->mtl_compiler_handle);
   VkResult result = kk_compile_graphics_pipeline_native_body(device, vs, polygon);
   mtl_compiler_foreground_end(foreground);
   return result;
}

static VkResult
kk_compile_polygon_siblings(struct kk_device *device, struct kk_shader *vs)
{
   VkResult result = VK_SUCCESS;
   if (vs->lazy_polygon) {
      mesa_shader_stage unused;
      result = kk_compile_graphics_prerender(device, vs, &unused);
      if (result != VK_SUCCESS)
         return result;
   }
   if (vs->info.polygon_point || vs->info.interlock_envelope) {
   result = kk_compile_compute_pipeline(device, vs, &vs->polygon[0], KK_POLY_WG_SIZE,
                                        &vs->pipeline.gfx.polygon_capture);
   if (result != VK_SUCCESS) return result;
   if (vs->polygon[1].code) {
      result = kk_compile_compute_pipeline(device, vs, &vs->polygon[1], KK_POLY_WG_SIZE,
                                           &vs->pipeline.gfx.polygon_xfb);
      if (result != VK_SUCCESS) return result;
   }
   }
   if (vs->polygon[2].code)
      result = kk_compile_graphics_pipeline_native(device, vs, true);
   if (result == VK_SUCCESS && vs->info.conservative)
      result = kk_compile_graphics_pipeline_native(device, vs, 2);
   if (result == VK_SUCCESS && vs->interlock)
      result = kk_interlock_pipeline_compile(device, vs);
   return result;
}

static void
kk_compile_polygon_once(const void *data)
{
   struct kk_lazy_polygon *lazy = (struct kk_lazy_polygon *)data;
   if (lazy->fsr_coarse)
      lazy->result = kk_compile_graphics_pipeline_native(lazy->device, lazy->shader,
                                                         KK_PIPELINE_FSR_COARSE);
   else if (lazy->gs_mesh)
      lazy->result = kk_compile_mesh_pipeline(lazy->device, lazy->shader, false,
                                            &lazy->shader->pipeline);
   else
      lazy->result = kk_compile_polygon_siblings(lazy->device, lazy->shader);
   p_atomic_set(&lazy->published, true);
}

/* Command buffers on any thread run a shader's lazy build through its once
 * and then read the handles that build wrote. util_call_once_data's fast path
 * reads its flag with relaxed ordering, which on arm64 does not order those
 * later reads after the build's writes. The acquire load of published does;
 * reading it unset after the once is a stale read, and the C11 call_once on
 * the completed flag returns at once and synchronizes with the build. */
static VkResult
kk_lazy_polygon_run(struct kk_lazy_polygon *lazy)
{
   util_call_once_data(&lazy->once, kk_compile_polygon_once, lazy);
   if (unlikely(!p_atomic_read(&lazy->published)))
      util_call_once_data_slow(&lazy->once.flag, kk_compile_polygon_once, lazy);
   return lazy->result;
}

VkResult
kk_shader_ensure_fsr_coarse(struct kk_device *dev, struct kk_shader *shader)
{
   struct kk_lazy_polygon *lazy = shader->lazy_fsr_coarse;
   if (!lazy)
      return VK_ERROR_INVALID_SHADER_NV;
   assert(lazy->device == dev);
   return kk_lazy_polygon_run(lazy);
}

VkResult
kk_shader_ensure_polygon(struct kk_device *dev, struct kk_shader *shader)
{
   struct kk_lazy_polygon *lazy = shader->lazy_polygon;
   if (!lazy)
      return VK_SUCCESS;
   assert(lazy->device == dev);
   return kk_lazy_polygon_run(lazy);
}

static VkResult
kk_compile_graphics_pipeline(struct kk_device *device, struct kk_shader *vs)
{
   kk_shader_sampler_info(vs);
   u_foreach_bit(i, vs->info.gs_aux_mask)
      vs->pipeline.gfx.gs_aux_once[i] = (util_once_flag)UTIL_ONCE_FLAG_INIT;
   if (vs->info.conservative) {
      VkResult result = kk_device_init_conservative_lib(device);
      if (result != VK_SUCCESS)
         return result;
   }
   if (vs->info.stage == MESA_SHADER_MESH) {
      if (!vs->info.api_geometry) {
         /* A Mesh producer of a depth/stencil transaction also needs its
          * load, transaction and replay executables. */
         VkResult result = kk_compile_mesh_pipeline(device, vs, false, &vs->pipeline);
         if (result == VK_SUCCESS && vs->interlock)
            result = kk_interlock_pipeline_compile(device, vs);
         return result;
      }
      vs->lazy_polygon = calloc(1, sizeof(*vs->lazy_polygon));
      if (!vs->lazy_polygon)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      vs->lazy_polygon->once = (util_once_flag)UTIL_ONCE_FLAG_INIT;
      vs->lazy_polygon->device = device;
      vs->lazy_polygon->shader = vs;
      vs->lazy_polygon->gs_mesh = true;
      return VK_SUCCESS;
   }
   const bool siblings = vs->info.polygon_point || vs->info.poly_layer_replay ||
                         vs->info.interlock_envelope;
   /* Other routes consume pre-render programs as part of their ordinary
    * pipeline. Keep their existing readiness and indirect-link contracts. */
   if (siblings && vs->info.polygon_native && !vs->interlock &&
       !vs->info.interlock_envelope && !vs->info.indirect_bindable &&
       !device->vk.enabled_features.deviceGeneratedCommands) {
      vs->lazy_polygon = calloc(1, sizeof(*vs->lazy_polygon));
      if (!vs->lazy_polygon)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      vs->lazy_polygon->once = (util_once_flag)UTIL_ONCE_FLAG_INIT;
      vs->lazy_polygon->device = device;
      vs->lazy_polygon->shader = vs;
   }
   VkResult result = kk_compile_graphics_pipeline_native(device, vs, false);
   if (result != VK_SUCCESS)
      return result;
   if (vs->info.vs.fsr_coarse) {
      /* The coarse variant compiles on the first draw that selects it. */
      vs->lazy_fsr_coarse = calloc(1, sizeof(*vs->lazy_fsr_coarse));
      if (!vs->lazy_fsr_coarse)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      vs->lazy_fsr_coarse->once = (util_once_flag)UTIL_ONCE_FLAG_INIT;
      vs->lazy_fsr_coarse->device = device;
      vs->lazy_fsr_coarse->shader = vs;
      vs->lazy_fsr_coarse->fsr_coarse = true;
   }
   if (siblings && !vs->lazy_polygon) {
      result = kk_compile_polygon_siblings(device, vs);
      if (result != VK_SUCCESS)
         return result;
   }
   return kk_dgc_eager_graphics_pipeline(device, vs);
}

/* Build only from the already linked original stages. This alternative owns
 * its native handles/source; recording may still select the compute parent. */
static VkResult
kk_compile_gs_mesh(struct kk_device *dev, nir_shader *vs, nir_shader *gs,
                   nir_shader *fs,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_pipeline_robustness_state *robustness,
                   const struct kk_per_vertex_map *map,
                   const VkAllocationCallbacks *alloc, struct kk_shader **out)
{
   *out = NULL;
   struct kk_gs_mesh_layout layout;
   enum mesa_prim input = vk_topology_to_mesa(state->ia->primitive_topology);
   if (mesa_prim_has_adjacency(input) || input == MESA_PRIM_PATCHES ||
       input == MESA_PRIM_LINE_LOOP ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) ||
       !kk_gs_mesh_layout(vs, gs, fs,
                          kk_device_physical(dev)->info.gpu_apple_family, map,
                          &layout))
      return VK_SUCCESS;
   nir_shader *n[3] = {nir_shader_clone(NULL, vs), nir_shader_clone(NULL, gs),
                       nir_shader_clone(NULL, fs)};
   kk_gs_mesh_lower_gs(n[1], &layout, state);
   if (!kk_gs_mesh_writes_primitive(n[1])) {
      for (unsigned i = 0; i < 3; i++)
         ralloc_free(n[i]);
      return VK_SUCCESS;
   }
   kk_lower_vs_vbo(n[0], state, robustness);
   kk_gs_mesh_lower_vs(n[0], &layout, input);
   for (unsigned i = 0; i < 2; i++) {
      NIR_PASS(_, n[i], nir_opt_dce);
      NIR_PASS(_, n[i], kk_nir_lower_descriptors, false, robustness, 0, NULL);
   }
   struct kk_shader *s[3] = {NULL, NULL, NULL};
   const struct kk_compile_options options = {0};
   VkResult result = VK_SUCCESS;
   for (unsigned i = 0; i < 3; i++) {
      result = kk_compile_shader(dev, n[i], i ? s[i - 1] : NULL, robustness,
                                 state, &options, alloc, &s[i], false);
      n[i] = NULL;
      if (result != VK_SUCCESS)
         goto done;
   }
   gather_graphics_pipeline_create_info(state, s, 3);
   s[1]->info.api_geometry = true;
   s[1]->mesh->info.gs_max_objects = layout.max_objects;
   result = kk_compile_graphics_pipeline(dev, s[1]);
   if (result == VK_SUCCESS) {
      *out = s[1];
      s[1] = NULL;
   }
done:
   for (unsigned i = 0; i < 3; i++) {
      ralloc_free(n[i]);
      if (s[i])
         kk_shader_destroy(&dev->vk, s[i], alloc);
   }
   return result;
}

struct kk_forwarded_primitive_id {
   unsigned slot;
   bool per_primitive;
};

static bool
move_primitive_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct kk_forwarded_primitive_id *forward = data;
   const unsigned *slot = &forward->slot;

   /* Metal requires the vertex output and fragment input types to match.
    * A Mesh producer stores the value per primitive; the fragment load is
    * per primitive too, so varying linking never packs it with per-vertex
    * flat inputs. */
   if (intr->intrinsic == nir_intrinsic_load_primitive_id &&
       b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *id = forward->per_primitive ?
         nir_load_per_primitive_input(b, 1, 32, nir_imm_int(b, 0),
                                      .dest_type = nir_type_uint32,
                                      .io_semantics.location = *slot) :
         nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                        .dest_type = nir_type_uint32,
                        .io_semantics.location = *slot);
      nir_def_replace(&intr->def, id);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_store_output &&
       intr->intrinsic != nir_intrinsic_store_per_primitive_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_PRIMITIVE_ID)
      return false;

   sem.location = *slot;
   nir_intrinsic_set_io_semantics(intr, sem);
   nir_intrinsic_set_src_type(intr, nir_type_uint32);
   return true;
}

/* Metal's primitive_id attribute numbers the primitives the GS rasterization
 * pass draws, not the value the GS writes. Pass that value as a flat varying
 * in a slot neither shader uses instead. */
static void
kk_forward_gs_primitive_id(nir_shader *gs, nir_shader *fs)
{
   assert(gs->info.io_lowered && fs->info.io_lowered);

   uint64_t used = gs->info.outputs_written | fs->info.inputs_read;
   unsigned slot = VARYING_SLOT_VAR31;
   while (slot >= VARYING_SLOT_VAR0 && (used & BITFIELD64_BIT(slot)))
      --slot;

   if (!(gs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) ||
       slot < VARYING_SLOT_VAR0)
      return;

   const struct kk_forwarded_primitive_id forward = {
      .slot = slot,
      .per_primitive = gs->info.stage == MESA_SHADER_MESH,
   };
   /* Makes progress only if the FS reads the primitive ID */
   if (!nir_shader_intrinsics_pass(fs, move_primitive_id,
                                   nir_metadata_control_flow, (void *)&forward))
      return;

   nir_shader_intrinsics_pass(gs, move_primitive_id, nir_metadata_all, (void *)&forward);

   BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
   fs->info.inputs_read |= BITFIELD64_BIT(slot);
   gs->info.outputs_written &= ~VARYING_BIT_PRIMITIVE_ID;
   gs->info.outputs_written |= BITFIELD64_BIT(slot);
   if (gs->info.stage == MESA_SHADER_MESH) {
      gs->info.per_primitive_outputs &= ~VARYING_BIT_PRIMITIVE_ID;
      gs->info.per_primitive_outputs |= BITFIELD64_BIT(slot);
      fs->info.per_primitive_inputs |= BITFIELD64_BIT(slot);
   }
}

#include "kk_sparse_pipeline.h"

static void
kk_finish_fragment_nir_untracked(struct kk_device *dev, nir_shader *fs,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_shader_compile_info *info,
                       kk_feature_key features, bool depth_bounds)
{
   kk_lower_fs(dev, fs, state, depth_bounds);
   kk_finish_nir(dev, fs, info ? info->robustness : &rs_none,
      info ? info->set_layout_count : 0, info ? info->set_layouts : NULL, features,
      info ? info->flags : 0);
   if (kk_fsr_device(dev))
      NIR_PASS(_, fs, kk_nir_lower_fsr_late);
   nir_opts(fs, NULL);
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
}

static void
kk_finish_fragment_nir(struct kk_device *dev, nir_shader *fs,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_shader_compile_info *info,
                       kk_feature_key features, bool depth_bounds)
{
   KK_PERF_VOID(dev, KK_PERF_NIR,
      kk_finish_fragment_nir_untracked(dev, fs, state, info, features, depth_bounds));
}

void
kk_native_raster_stage_finish(struct kk_device *dev,
   struct kk_native_raster_stage *stage, const VkAllocationCallbacks *alloc)
{
   mtl_release(stage->function);
   if (stage->shader)
      kk_shader_destroy(&dev->vk, stage->shader, alloc);
   memset(stage, 0, sizeof(*stage));
}

VkResult
kk_compile_unlinked_native_stage(struct kk_device *dev,
   const struct vk_shader_compile_info *info,
   const struct vk_graphics_pipeline_state *state,
   const struct vk_features *enabled, const VkAllocationCallbacks *alloc,
   struct kk_native_raster_stage *stage)
{
   memset(stage, 0, sizeof(*stage));
   nir_shader *nir = info->nir;
   const bool vertex = info->stage == MESA_SHADER_VERTEX;
   /* Coupled producer/fragment routes keep their original joint compiler.
    * This primitive never guesses a missing library substate or discards
    * source merely because a native stage cannot yet be compiled alone. */
   const uint8_t bias = kk_depth_bias_control_flags(enabled->depthBiasControl,
      enabled->leastRepresentableValueForceUnormRepresentation ||
         enabled->floatRepresentation, state);
   bool native = state && state->ia && state->rs && state->mv && state->rp &&
      vk_render_pass_state_has_attachment_info(state->rp) &&
      (state->vi || BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI)) &&
      (vertex || (info->stage == MESA_SHADER_FRAGMENT && state->ms && state->cb)) &&
      !(state->shader_stages & ~(VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)) &&
      !(info->flags & (VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT |
                       VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT)) &&
      !nir->xfb_info && !nir->info.clip_distance_array_size &&
      !nir->info.cull_distance_array_size && !state->mv->view_mask &&
      !kk_polygon_regular_possible(state, bias) && !kk_conservative_possible(state) &&
      !kk_depth_bounds_pipeline(dev, state) &&
      (!vertex || !(nir->info.outputs_written &
         (VARYING_BIT_LAYER | VARYING_BIT_PRIMITIVE_SHADING_RATE))) &&
      !((enabled->deviceGeneratedCommands || enabled->drawIndirectCount) &&
        kk_dgc_shader_needs_replay(nir));
   if (native && state->fsr)
      native = state->fsr->fragment_size.width <= 1 &&
         state->fsr->fragment_size.height <= 1 &&
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_FSR) &&
         !(state->pipeline_flags &
            VK_PIPELINE_CREATE_2_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR);
   if (native && !vertex) {
      native = !nir->info.fs.pixel_interlock_ordered &&
         !nir->info.fs.pixel_interlock_unordered &&
         !nir->info.fs.sample_interlock_ordered &&
         !nir->info.fs.sample_interlock_unordered &&
         !BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FULLY_COVERED) &&
         !(kk_barycentric_input_flags(nir) &
            (KK_BARYCENTRIC_INPUT_COORD | KK_BARYCENTRIC_INPUT_PER_VERTEX));
   }
   if (!native) {
      ralloc_free(nir);
      return VK_PIPELINE_COMPILE_REQUIRED;
   }

   if (vertex)
      nir->info.next_stage = MESA_SHADER_FRAGMENT;
   kk_feature_key features = kk_make_feature_key(enabled, kk_device_physical(dev));
   struct kk_physical_device *pdev = kk_device_physical(dev);
   msl_preprocess_nir_workarounds(nir, pdev->settings.disabled_workarounds);
   kk_lower_nir(dev, nir, false, info->robustness, info->set_layout_count,
      info->set_layouts, state, features, info, NULL, false, false, false);
   if (!vertex)
      kk_finish_fragment_nir(dev, nir, state, info, features, false);

   const struct kk_compile_options options = {
      .independent_interface = true,
      .pipeline_statistics = features & BITFIELD_BIT(KK_FEAT_PIPELINE_STATISTICS),
      .geometry_reports = features & BITFIELD_BIT(KK_FEAT_GEOMETRY_REPORTS),
   };
   VkResult result = kk_compile_shader(dev, nir, NULL, info->robustness, state,
      &options, alloc, &stage->shader, false);
   if (result != VK_SUCCESS)
      return result;
   for (uint32_t i = 0; i < info->push_constant_range_count; ++i) {
      const VkPushConstantRange *range = &info->push_constant_ranges[i];
      if (range->stageFlags & mesa_to_vk_shader_stage(info->stage))
         stage->shader->info.push_size = MAX2(stage->shader->info.push_size,
            range->offset + range->size);
   }
   result = kk_shader_embedded_samplers_init(dev, stage->shader,
      info->embedded_sampler_count, info->embedded_samplers);
   if (result == VK_SUCCESS)
      result = kk_compile_graphics_stage(dev,
         &stage->shader->msl_data[info->stage], &stage->function);
   if (result != VK_SUCCESS)
      kk_native_raster_stage_finish(dev, stage, alloc);
   return result;
}

void
kk_native_fragment_body_finish(struct kk_device *dev,
   struct kk_native_fragment_body *body, const VkAllocationCallbacks *alloc)
{
   mtl_release(body->entry);
   ralloc_free(body->wrapper.code);
   ralloc_free(body->wrapper.entrypoint_name);
   kk_native_raster_stage_finish(dev, &body->body, alloc);
   memset(body, 0, sizeof(*body));
}

VkResult
kk_compile_fragment_body(struct kk_device *dev,
   const struct vk_shader_compile_info *info,
   const struct vk_graphics_pipeline_state *state,
   const struct vk_features *enabled, const VkAllocationCallbacks *alloc,
   struct kk_native_fragment_body *body)
{
   memset(body, 0, sizeof(*body));
   nir_shader *nir = info->nir;
   const uint64_t colors = BITFIELD64_MASK(MAX_DRAW_BUFFERS) << FRAG_RESULT_DATA0;
   bool native = info->stage == MESA_SHADER_FRAGMENT && state && state->ms &&
      state->mv && !state->mv->view_mask &&
      state->ms->rasterization_samples == 1 && !state->ms->sample_shading_enable &&
      !(state->shader_stages & ~VK_SHADER_STAGE_FRAGMENT_BIT) &&
      !nir->info.outputs_read && !(nir->info.outputs_written & ~colors) &&
      !nir->info.fs.pixel_interlock_ordered && !nir->info.fs.pixel_interlock_unordered &&
      !nir->info.fs.sample_interlock_ordered && !nir->info.fs.sample_interlock_unordered &&
      !nir->info.clip_distance_array_size && !nir->info.cull_distance_array_size &&
      !BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FULLY_COVERED) &&
      !BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_POINT_COORD) &&
      !(kk_barycentric_input_flags(nir) &
         (KK_BARYCENTRIC_INPUT_COORD | KK_BARYCENTRIC_INPUT_PER_VERTEX)) &&
      !(info->flags & (VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT |
                       VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT));
   if (native) {
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
                  if (op == nir_intrinsic_image_deref_input_attachment_load ||
                      op == nir_intrinsic_image_deref_depth_input_attachment_load ||
                      op == nir_intrinsic_image_deref_stencil_input_attachment_load)
                     native = false;
               }
               if (instr->type == nir_instr_type_tex) {
                  nir_tex_instr *tex = nir_instr_as_tex(instr);
                  if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
                      tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
                     native = false;
               }
            }
         }
      }
   }
   if (!native) {
      ralloc_free(nir);
      return VK_PIPELINE_COMPILE_REQUIRED;
   }
   struct vk_graphics_pipeline_state fragment = *state;
   fragment.vi = NULL;
   fragment.ia = NULL;
   fragment.rs = NULL;
   fragment.rp = NULL;
   fragment.cb = NULL;
   fragment.cal = NULL;
   fragment.ial = NULL;
   fragment.fsr = NULL;
   state = &fragment;
   kk_feature_key features = kk_make_feature_key(enabled, kk_device_physical(dev));
   msl_preprocess_nir_workarounds(nir, kk_device_physical(dev)->settings.disabled_workarounds);
   kk_lower_nir(dev, nir, false, info->robustness, info->set_layout_count,
      info->set_layouts, state, features, info, NULL, false, false, true);
   if (features & BITFIELD_BIT(KK_FEAT_PIPELINE_STATISTICS))
      NIR_PASS(_, nir, kk_nir_statistics_fs);
   /* FO owns blend/logic operations, output formats and coverage controls.
    * This path retains source for a coupled final link when they need NIR. */
   /* One sample is owned/known here, so the ordinary multi-sample Metal
    * derivative limitation does not apply. Keep the same quad and discard
    * workarounds as the joint compiler, before final resource lowering. */
   if (nir->info.fs.needs_full_quad_helper_invocations ||
       nir->info.fs.needs_coarse_quad_helper_invocations)
      NIR_PASS(_, nir, msl_disable_triangle_merge);
   kk_finish_fs_invocation_workarounds(dev, nir);
   kk_finish_nir(dev, nir, info->robustness, info->set_layout_count,
      info->set_layouts, features, info->flags);
   nir_opts(nir, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir_shader *wrapper_nir = nir_shader_clone(NULL, nir);
   if (!wrapper_nir) {
      ralloc_free(nir);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   struct nir_to_msl_options module = {
      .raster_module = MSL_RASTER_BODY,
      .raster_body_name = "kk_gpl_fragment_body",
   };
   const struct kk_compile_options options = {
      .independent_interface = true,
      .pipeline_statistics = features & BITFIELD_BIT(KK_FEAT_PIPELINE_STATISTICS),
      .msl_custom = &module,
   };
   VkResult result = kk_compile_shader(dev, nir, NULL, info->robustness, state,
                                       &options, alloc, &body->body.shader, false);
   if (result != VK_SUCCESS) {
      ralloc_free(wrapper_nir);
      goto fail;
   }
   module.raster_module = MSL_RASTER_WRAPPER;
   struct kk_shader *wrapper_shader = NULL;
   result = kk_compile_shader(dev, wrapper_nir, NULL, info->robustness, state,
                              &options, alloc, &wrapper_shader, false);
   if (result != VK_SUCCESS)
      goto fail;
   body->wrapper = wrapper_shader->msl_data[MESA_SHADER_FRAGMENT];
   memset(&wrapper_shader->msl_data[MESA_SHADER_FRAGMENT], 0, sizeof(body->wrapper));
   kk_shader_destroy(&dev->vk, wrapper_shader, alloc);
   for (uint32_t i = 0; i < info->push_constant_range_count; ++i) {
      const VkPushConstantRange *range = &info->push_constant_ranges[i];
      if (range->stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT)
         body->body.shader->info.push_size = MAX2(body->body.shader->info.push_size,
                                                 range->offset + range->size);
   }
   result = kk_shader_embedded_samplers_init(dev, body->body.shader,
      info->embedded_sampler_count, info->embedded_samplers);
   if (result == VK_SUCCESS)
      result = kk_compile_graphics_stage(dev,
         &body->body.shader->msl_data[MESA_SHADER_FRAGMENT], &body->body.function);
   if (result == VK_SUCCESS)
      result = kk_compile_graphics_module(dev, &body->wrapper, true, &body->entry);
   if (result == VK_SUCCESS)
      return VK_SUCCESS;
fail:
   kk_native_fragment_body_finish(dev, body, alloc);
   return result;
}

void
kk_native_vertex_fetch_finish(struct kk_native_vertex_fetch *fetch)
{
   mtl_release(fetch->function);
   ralloc_free(fetch->data.code);
   ralloc_free(fetch->data.entrypoint_name);
   memset(fetch, 0, sizeof(*fetch));
}

static VkResult
kk_compile_vertex_fetch_module(struct kk_device *dev,
   const struct vk_graphics_pipeline_state *state, uint32_t attributes,
   const struct vk_pipeline_robustness_state *robustness, bool types_known,
   uint32_t integer_attributes, struct kk_native_vertex_fetch *fetch)
{
   memset(fetch, 0, sizeof(*fetch));
   bool is_static = kk_vi_is_static(state);
   if (!attributes || (!is_static && !types_known) ||
       (is_static && (attributes & ~state->vi->attributes_valid)))
      return VK_PIPELINE_COMPILE_REQUIRED;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      &kk_nir_options, "kk_gpl_vertex_fetch");
   b.shader->info.io_lowered = true;
   b.shader->info.next_stage = MESA_SHADER_FRAGMENT;
   u_foreach_bit(attribute, attributes) {
      nir_alu_type type = (integer_attributes & BITFIELD_BIT(attribute)) ?
         nir_type_uint32 : nir_type_float32;
      if (is_static) {
         enum pipe_format format = vk_format_to_pipe_format(state->vi->attributes[attribute].format);
         if (!kk_vbo_supports_format(format)) {
            ralloc_free(b.shader);
            return VK_PIPELINE_COMPILE_REQUIRED;
         }
         type = util_format_is_pure_sint(format) ? nir_type_int32 :
            util_format_is_pure_uint(format) ? nir_type_uint32 : nir_type_float32;
      }
      nir_io_semantics io = {.location = VERT_ATTRIB_GENERIC0 + attribute, .num_slots = 1};
      nir_def *value = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
         .dest_type = type, .io_semantics = io);
      nir_store_output(&b, value, nir_imm_int(&b, 0), .src_type = nir_type_uint32,
         .write_mask = 15, .io_semantics = io);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   kk_lower_vs_vbo(b.shader, state, robustness);
   NIR_PASS(_, b.shader, msl_nir_lower_instance_id);
   const struct nir_to_msl_options module = {
      .raster_module = MSL_RASTER_VERTEX_FETCH,
      .raster_body_name = "kk_gpl_vertex_fetch",
      .raster_vertex_inputs = attributes,
   };
   const struct kk_compile_options options = {.msl_custom = &module};
   kk_compile_msl_options(dev, b.shader, state, &fetch->data, &options, NULL, NULL);
   VkResult result = kk_compile_graphics_stage(dev, &fetch->data, &fetch->function);
   if (result != VK_SUCCESS)
      kk_native_vertex_fetch_finish(fetch);
   return result;
}

VkResult
kk_compile_vertex_fetch(struct kk_device *dev,
   const struct vk_graphics_pipeline_state *state, uint32_t attributes,
   const struct vk_pipeline_robustness_state *robustness,
   struct kk_native_vertex_fetch *fetch)
{
   return kk_compile_vertex_fetch_module(dev, state, attributes, robustness, false, 0, fetch);
}

VkResult
kk_compile_dynamic_vertex_fetch(struct kk_device *dev,
   const struct vk_graphics_pipeline_state *state, uint32_t attributes,
   uint32_t integer_attributes, const struct vk_pipeline_robustness_state *robustness,
   struct kk_native_vertex_fetch *fetch)
{
   return kk_compile_vertex_fetch_module(dev, state, attributes, robustness, true,
                                          integer_attributes, fetch);
}

void
kk_native_preraster_body_finish(struct kk_device *dev,
   struct kk_native_preraster_body *body, const VkAllocationCallbacks *alloc)
{
   for (unsigned i = 0; i < ARRAY_SIZE(body->entry); ++i) {
      mtl_release(body->entry[i]);
      ralloc_free(body->wrapper[i].code);
      ralloc_free(body->wrapper[i].entrypoint_name);
   }
   kk_native_raster_stage_finish(dev, &body->body, alloc);
   memset(body, 0, sizeof(*body));
}

VkResult
kk_compile_preraster_body(struct kk_device *dev,
   const struct vk_shader_compile_info *info,
   const struct vk_graphics_pipeline_state *state,
   const struct vk_features *enabled, const VkAllocationCallbacks *alloc,
   struct kk_native_preraster_body *body)
{
   memset(body, 0, sizeof(*body));
   nir_shader *nir = info->nir;
   /* Coupled routes use retained canonical sources when all states and stages
    * are available. A library cannot infer the missing consumer or topology. */
   bool native = info->stage == MESA_SHADER_VERTEX && state && state->rs &&
      state->mv && !(state->shader_stages & ~VK_SHADER_STAGE_VERTEX_BIT) &&
      !state->mv->view_mask && !nir->xfb_info &&
      !nir->info.clip_distance_array_size && !nir->info.cull_distance_array_size &&
      !(nir->info.outputs_written &
         (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT | VARYING_BIT_PRIMITIVE_SHADING_RATE)) &&
      state->rs->polygon_mode == VK_POLYGON_MODE_FILL &&
      !kk_conservative_possible(state) &&
      !kk_depth_bias_control_flags(enabled->depthBiasControl,
         enabled->leastRepresentableValueForceUnormRepresentation ||
            enabled->floatRepresentation, state) &&
      !(info->flags & (VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT |
                       VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT)) &&
      !((enabled->deviceGeneratedCommands || enabled->drawIndirectCount) &&
        kk_dgc_shader_needs_replay(nir));
   if (!native) {
      ralloc_free(nir);
      return VK_PIPELINE_COMPILE_REQUIRED;
   }
   /* This constructor owns pre-raster state even when its caller has already
    * assembled more parts. Entries must remain reusable for either topology. */
   struct vk_graphics_pipeline_state preraster = *state;
   preraster.vi = NULL;
   preraster.ia = NULL;
   preraster.rp = NULL;
   preraster.ms = NULL;
   preraster.ds = NULL;
   preraster.cb = NULL;
   preraster.cal = NULL;
   preraster.ial = NULL;
   state = &preraster;
   nir->info.next_stage = MESA_SHADER_FRAGMENT;
   msl_preprocess_nir_workarounds(nir, kk_device_physical(dev)->settings.disabled_workarounds);
   kk_feature_key features = kk_make_feature_key(enabled, kk_device_physical(dev));
   kk_lower_nir(dev, nir, false, info->robustness, info->set_layout_count,
      info->set_layouts, state, features, info, NULL, false, false, false);
   nir_shader_intrinsics_pass(nir, gather_vs_inputs, nir_metadata_all,
                              &body->attribute_mask);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_input &&
                   (nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) == nir_type_int ||
                    nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) == nir_type_uint)) {
                  unsigned location = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[0]);
                  body->integer_attributes |= BITFIELD_BIT(location - VERT_ATTRIB_GENERIC0);
               }
               if (intr->intrinsic == nir_intrinsic_load_input && intr->def.bit_size != 32) {
                  ralloc_free(nir);
                  memset(body, 0, sizeof(*body));
                  return VK_PIPELINE_COMPILE_REQUIRED;
               }
            }
         }
      }
   }
   nir_shader *wrapper_nir[2] = {
      nir_shader_clone(NULL, nir), nir_shader_clone(NULL, nir),
   };
   if (!wrapper_nir[0] || !wrapper_nir[1]) {
      ralloc_free(nir);
      ralloc_free(wrapper_nir[0]);
      ralloc_free(wrapper_nir[1]);
      memset(body, 0, sizeof(*body));
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   struct nir_to_msl_options module = {
      .raster_module = MSL_RASTER_BODY,
      .raster_body_name = "kk_gpl_vertex_body",
      .raster_vertex_inputs = body->attribute_mask,
      .raster_vertex_fetch_name = "kk_gpl_vertex_fetch",
   };
   const struct kk_compile_options options = {
      .independent_interface = true,
      .pipeline_statistics = features & BITFIELD_BIT(KK_FEAT_PIPELINE_STATISTICS),
      .geometry_reports = features & BITFIELD_BIT(KK_FEAT_GEOMETRY_REPORTS),
      .msl_custom = &module,
   };
   VkResult result = kk_compile_shader(dev, nir, NULL, info->robustness, state,
                                       &options, alloc, &body->body.shader, false);
   if (result != VK_SUCCESS) {
      ralloc_free(wrapper_nir[0]);
      ralloc_free(wrapper_nir[1]);
      goto fail;
   }
   module.raster_module = MSL_RASTER_WRAPPER;
   module.raster_vertex_topology_wrapper = true;
   for (unsigned i = 0; i < ARRAY_SIZE(wrapper_nir); ++i) {
      module.raster_vertex_point_size = i != 0;
      struct kk_shader *wrapper_shader = NULL;
      result = kk_compile_shader(dev, wrapper_nir[i], NULL, info->robustness, state,
                                 &options, alloc, &wrapper_shader, false);
      if (result != VK_SUCCESS) {
         for (unsigned j = i + 1; j < ARRAY_SIZE(wrapper_nir); ++j)
            ralloc_free(wrapper_nir[j]);
         goto fail;
      }
      body->wrapper[i] = wrapper_shader->msl_data[MESA_SHADER_VERTEX];
      memset(&wrapper_shader->msl_data[MESA_SHADER_VERTEX], 0, sizeof(body->wrapper[i]));
      kk_shader_destroy(&dev->vk, wrapper_shader, alloc);
   }
   for (uint32_t i = 0; i < info->push_constant_range_count; ++i) {
      const VkPushConstantRange *range = &info->push_constant_ranges[i];
      if (range->stageFlags & VK_SHADER_STAGE_VERTEX_BIT)
         body->body.shader->info.push_size = MAX2(body->body.shader->info.push_size,
                                                 range->offset + range->size);
   }
   result = kk_shader_embedded_samplers_init(dev, body->body.shader,
      info->embedded_sampler_count, info->embedded_samplers);
   if (result == VK_SUCCESS)
      result = kk_compile_graphics_stage(dev,
         &body->body.shader->msl_data[MESA_SHADER_VERTEX], &body->body.function);
   for (unsigned i = 0; result == VK_SUCCESS && i < ARRAY_SIZE(body->entry); ++i)
      result = kk_compile_graphics_module(dev, &body->wrapper[i], true, &body->entry[i]);
   if (result == VK_SUCCESS)
      return VK_SUCCESS;
fail:
   kk_native_preraster_body_finish(dev, body, alloc);
   return result;
}

/* Metal aborts the process when a render pipeline names a color attachment
 * format it cannot render to. The driver does not report COLOR_ATTACHMENT for
 * such formats, so a pipeline declaring one is invalid input: its creation
 * fails instead of dropping or substituting the attachment. */
static VkResult
kk_check_color_attachment_formats(struct kk_device *dev,
                                  const struct vk_graphics_pipeline_state *state)
{
   if (state == NULL || state->rp == NULL ||
       !vk_render_pass_state_has_attachment_info(state->rp))
      return VK_SUCCESS;
   struct kk_physical_device *pdev = kk_device_physical(dev);
   for (uint32_t i = 0u; i < state->rp->color_attachment_count; ++i) {
      const VkFormat format = state->rp->color_attachment_formats[i];
      if (format == VK_FORMAT_UNDEFINED)
         continue;
      const VkFormatFeatureFlags2 features =
         kk_get_image_format_features(pdev, format, VK_IMAGE_TILING_OPTIMAL, 0);
      if (features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT)
         continue;
      mesa_loge("KosmicKrisp: graphics pipeline rejected: color attachment %u "
                "has format %s, which is not color renderable",
                i, vk_Format_to_str(format));
      return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
   }
   return VK_SUCCESS;
}

static VkResult
kk_compile_shaders_native(struct vk_device *device, uint32_t shader_count,
                   struct vk_shader_compile_info *infos,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_features *enabled_features,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shaders_out, uint32_t sparse_modes)
{
   VkResult result = VK_SUCCESS;
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   result = kk_check_color_attachment_formats(dev, state);
   if (result != VK_SUCCESS) {
      for (uint32_t i = 0u; i < shader_count; ++i)
         ralloc_free(infos[i].nir);
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
      return result;
   }

   kk_feature_key features = kk_make_feature_key(enabled_features, pdev);
   if (sparse_modes & KK_SPARSE_BUFFER)
      features |= BITFIELD_BIT(KK_FEAT_SPARSE_BUFFER);
   if (sparse_modes & KK_SPARSE_STANDARD_3D)
      features |= BITFIELD_BIT(KK_FEAT_STANDARD_3D);
   if (sparse_modes & KK_SPARSE_STANDARD_2D)
      features |= BITFIELD_BIT(KK_FEAT_STANDARD_2D);

   /* Vulkan doesn't enforce a fragment shader to build pipelines. We may need
    * to create one. */
   const bool dgc_graphics = (features & BITFIELD_BIT(KK_FEAT_DGC_REPLAY)) &&
      (infos[0].stage <= MESA_SHADER_FRAGMENT ||
       infos[0].stage == MESA_SHADER_TASK || infos[0].stage == MESA_SHADER_MESH);
   bool dgc_replay = false;
   bool dgc_interlock_guard = false;
   uint32_t push_size = 0;
   uint32_t heap_push_size = 0;
   nir_shader *nir_shaders[shader_count + 2u];
   nir_shader *fs_to_finish = NULL;
   struct kk_shader *shaders[shader_count + 2u];

   bool poly_layer_replay = false;
   mesa_shader_stage layer_producer = MESA_SHADER_NONE;
   mesa_shader_stage cull_producer = MESA_SHADER_NONE;
   bool cull_distance = false;
   bool mesh_interface = false;
   for (uint32_t i = 0; i < shader_count; ++i) {
      mesa_shader_stage stage = infos[i].stage;
      mesh_interface |= stage == MESA_SHADER_MESH;
      if ((stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_TESS_EVAL ||
           stage == MESA_SHADER_GEOMETRY || stage == MESA_SHADER_MESH) &&
          (cull_producer == MESA_SHADER_NONE || stage > cull_producer)) {
         cull_producer = stage;
         cull_distance = stage != MESA_SHADER_MESH &&
            infos[i].nir->info.cull_distance_array_size != 0;
      }
      if ((stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_TESS_EVAL ||
           stage == MESA_SHADER_GEOMETRY) &&
          (layer_producer == MESA_SHADER_NONE || stage > layer_producer)) {
         layer_producer = stage;
         poly_layer_replay = infos[i].nir->info.outputs_written & VARYING_BIT_LAYER;
      }
   }
   /* Multiview supplies the last producer's effective Layer even when
    * the application has no Layer output. Mesh owns its canonical reader. */
   poly_layer_replay |= layer_producer != MESA_SHADER_NONE && state &&
      state->mv && state->mv->view_mask;
   poly_layer_replay = poly_layer_replay &&
      kk_poly_layer_alias_possible(state, enabled_features);
   /* Device enablement alone must not create a captured pipeline. The final
    * producer owns primitive rejection; earlier-stage distances are inputs
    * for that producer. Native mesh output performs its own cull test. */
   const uint8_t depth_bias_control = kk_depth_bias_control_flags(
      enabled_features->depthBiasControl,
      enabled_features->leastRepresentableValueForceUnormRepresentation ||
         enabled_features->floatRepresentation, state);
   const bool polygon_regular = cull_distance ||
      kk_polygon_regular_possible(state, depth_bias_control);
   const bool polygon_capture = polygon_regular || kk_conservative_possible(state);
   unsigned barycentric_inputs = 0;
   if (enabled_features->fragmentShaderBarycentric && shader_count &&
       infos[shader_count - 1u].stage == MESA_SHADER_FRAGMENT)
      barycentric_inputs = kk_barycentric_input_flags(infos[shader_count - 1u].nir);
   /* A Mesh pipeline with a static or dynamic last-vertex provoking mode
    * reorders its indices only for flat fragment inputs; barycentric
    * coordinates and per-vertex inputs need the original corner order. */
   const bool mesh_pipeline = state &&
      (state->shader_stages & VK_SHADER_STAGE_MESH_BIT_EXT);
   const bool mesh_static_last = mesh_pipeline && kk_mesh_static_provoking_last(state);
   const bool mesh_dynamic_provoking = mesh_pipeline && kk_mesh_dynamic_provoking(state);
   unsigned mesh_fs_inputs = 0;
   if ((mesh_static_last || mesh_dynamic_provoking) && shader_count &&
       infos[shader_count - 1u].stage == MESA_SHADER_FRAGMENT)
      mesh_fs_inputs = kk_barycentric_input_flags(infos[shader_count - 1u].nir);
   const bool mesh_flat_order = (mesh_fs_inputs & KK_BARYCENTRIC_INPUT_FLAT) &&
      !(mesh_fs_inputs & (KK_BARYCENTRIC_INPUT_PER_VERTEX |
                          KK_BARYCENTRIC_INPUT_COORD));

   /* Lower shaders, notably lowering IO. This is a prerequisite for intershader
    * optimization. */
   const struct vk_pipeline_robustness_state *vertex_robustness = &rs_none;
   const bool depth_bounds = kk_depth_bounds_pipeline(dev, state);
   bool pixel_envelope = depth_bounds;
   bool pixel_sample_shading = false;
   const bool pixel_candidate = shader_count &&
      infos[shader_count - 1u].stage == MESA_SHADER_FRAGMENT &&
      (depth_bounds ||
       (enabled_features->fragmentShaderPixelInterlock &&
        kk_interlock_multisample_pipeline(state) &&
        kk_interlock_pixel_shader(infos[shader_count - 1u].nir)));
   /* The last vertex stage writes the 1x1 PrimitiveShadingRateKHR default only
    * for a fragment shader that reads it, so the fragment stage is lowered first. */
   const bool linked_fragment = shader_count &&
      infos[shader_count - 1u].stage == MESA_SHADER_FRAGMENT;
   const bool fragment_first = pixel_candidate ||
      (linked_fragment && state && kk_fsr_device(dev));
   bool primitive_rate_output = !state;
   /* Ordinary dynamic-rate pipelines keep a fine shader and add a quad
    * variant for coarse pixels or multisampled shared side effects. */
   const bool fsr_dual = linked_fragment && state && state->fsr && state->rs &&
      kk_fsr_device(dev) && BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_FSR) &&
      shader_count == 2 && infos[0].stage == MESA_SHADER_VERTEX &&
      !infos[0].nir->xfb_info && !infos[0].nir->info.cull_distance_array_size &&
      !(infos[0].flags & VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT) &&
      !depth_bounds && !pixel_candidate && !polygon_capture && !poly_layer_replay &&
      !(barycentric_inputs & (KK_BARYCENTRIC_INPUT_PER_VERTEX | KK_BARYCENTRIC_INPUT_COORD)) &&
      !kk_polygon_native_possible(state) &&
      !kk_depth_bias_native_possible(depth_bias_control, state);
   nir_shader *coarse_fs = NULL;
   for (uint32_t step = 0u; step < shader_count; ++step) {
      uint32_t i = fragment_first ? (step ? step - 1u : shader_count - 1u) : step;
      const struct vk_shader_compile_info *info = &infos[i];
      nir_shader *nir = info->nir;
      /* Collect the ordinary layout extent in the existing stage walk. */
      for (uint32_t r = 0; r < info->push_constant_range_count; ++r) {
         const VkPushConstantRange *range = &info->push_constant_ranges[r];
         if (range->stageFlags & mesa_to_vk_shader_stage(info->stage))
            push_size = MAX2(push_size, range->offset + range->size);
      }
      if (mesa_shader_stage_is_rt(nir->info.stage) && !kk_rt_prepare_context(nir)) {
         for (uint32_t j=0;j<shader_count;++j) ralloc_free(infos[j].nir);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      if (info->flags & VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT) {
         nir_foreach_variable_with_modes(var, nir, nir_var_mem_push_const)
            heap_push_size = MAX2(heap_push_size, MIN2(glsl_get_explicit_size(var->type, false), KK_MAX_PUSH_SIZE));
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic) continue;
                  nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
                  if (load->intrinsic != nir_intrinsic_load_push_constant) continue;
                  uint32_t end = nir_intrinsic_base(load) + nir_intrinsic_range(load);
                  if (nir_src_is_const(load->src[0]))
                     end = MAX2(end, nir_intrinsic_base(load) + nir_src_as_uint(load->src[0]) +
                                load->def.num_components * load->def.bit_size / 8);
                  heap_push_size = MAX2(heap_push_size, MIN2(end, KK_MAX_PUSH_SIZE));
               }
            }
         }
      }
      if (dgc_graphics && !dgc_replay)
         dgc_replay = kk_dgc_shader_needs_replay(nir);
      if (dgc_graphics && nir->info.stage == MESA_SHADER_FRAGMENT)
         dgc_interlock_guard = nir->info.fs.pixel_interlock_ordered ||
            nir->info.fs.pixel_interlock_unordered ||
            nir->info.fs.sample_interlock_ordered ||
            nir->info.fs.sample_interlock_unordered;

      /* Stages before the tessellator or a GS run as compute */
      bool emulated_stage =
         info->next_stage_mask & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                  VK_SHADER_STAGE_GEOMETRY_BIT);

      emulated_stage |= pixel_envelope &&
         (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_TESS_EVAL);
      /* XFB without an explicit GS gets a Poly passthrough after linking.
       * Keep its producer in compute form before hardware-VS lowering. */
      emulated_stage |= (nir->xfb_info || polygon_capture || poly_layer_replay) && (nir->info.stage == MESA_SHADER_VERTEX ||
                                         nir->info.stage == MESA_SHADER_TESS_EVAL);
      if (pixel_candidate && nir->info.stage == MESA_SHADER_FRAGMENT) {
         pixel_envelope = true;
         pixel_sample_shading = kk_interlock_sample_frequency(nir) ||
            (state->ms && state->ms->sample_shading_enable);
      }
      msl_preprocess_nir_workarounds(nir, pdev->settings.disabled_workarounds);
      if (nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.io_lowered)
         fs_to_finish = nir;
      kk_lower_nir(dev, nir, emulated_stage, info->robustness,
                   info->set_layout_count, info->set_layouts, state, features, info, NULL, depth_bounds,
                   primitive_rate_output, fsr_dual);
      /* Keep packed flat Mesh slots uniformly 32-bit before the linker
       * combines components. Metal gives each user slot one vector type. */
      if (mesh_interface && (nir->info.stage == MESA_SHADER_MESH ||
                             nir->info.stage == MESA_SHADER_FRAGMENT))
         NIR_PASS(_, nir, msl_nir_widen_16bit_varyings);
      if (fsr_dual && nir->info.stage == MESA_SHADER_FRAGMENT) {
         coarse_fs = nir_shader_clone(NULL, nir);
         if (!kk_lower_fs_rate(dev, coarse_fs, state, true)) {
            ralloc_free(coarse_fs);
            coarse_fs = NULL;
         }
         kk_lower_fs_rate(dev, nir, state, false);
      }
      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         primitive_rate_output |= !!(nir->info.inputs_read & VARYING_BIT_PRIMITIVE_SHADING_RATE);
      if (nir->info.stage == MESA_SHADER_FRAGMENT &&
          (features & BITFIELD_BIT(KK_FEAT_PIPELINE_STATISTICS))) {
         NIR_PASS(_, nir, kk_nir_statistics_fs);
         if (coarse_fs)
            NIR_PASS(_, coarse_fs, kk_nir_statistics_fs);
      }

      if (nir->info.stage == MESA_SHADER_VERTEX)
         vertex_robustness = info->robustness;

      nir_shaders[i] = nir;
   }

   if (shader_count && mesa_shader_stage_is_rt(nir_shaders[0]->info.stage))
      return kk_rt_compile_lowered(device, shader_count, nir_shaders, infos, heap_push_size, pAllocator,
                                    shaders_out, kk_compile_msl);

   /* Since we don't support GPL nor shader objects and Metal render pipelines
    * require both vertex and fragment, we may need to provide a pass-through
    * fragment. */
   bool explicit_geometry = false, xfb = false, tess = false;
   for (unsigned i = 0; i < shader_count; ++i) {
      explicit_geometry |= infos[i].stage == MESA_SHADER_GEOMETRY;
      tess |= infos[i].stage == MESA_SHADER_TESS_EVAL;
      xfb |= nir_shaders[i]->xfb_info != NULL;
   }
   uint32_t total_shaders = shader_count;
   nir_shader *native_pair[2] = {NULL, NULL};
   bool native_fragment_needs_finish = false;
   bool native_passthrough = !depth_bounds && !explicit_geometry && !xfb && !tess &&
      (kk_polygon_native_possible(state) || poly_layer_replay ||
       (!pixel_envelope && kk_depth_bias_native_possible(depth_bias_control, state)));
   nir_shader *native_vs = NULL, *native_fs = NULL;
   for (unsigned i = 0; i < shader_count; ++i) {
      nir_shader *n = nir_shaders[i];
      if (n->info.stage == MESA_SHADER_VERTEX) native_vs = n;
      if (n->info.stage == MESA_SHADER_FRAGMENT) {
         native_fs = n;
         if (!poly_layer_replay && BITSET_TEST(n->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID))
            native_passthrough = false;
      }
   }
   if (native_passthrough && native_vs && !native_vs->info.cull_distance_array_size) {
      native_pair[0] = nir_shader_clone(NULL, native_vs);
      native_pair[1] = native_fs ? nir_shader_clone(NULL, native_fs) :
         get_empty_nir(dev, MESA_SHADER_FRAGMENT, state, features);
      native_fragment_needs_finish = !native_fs || native_fs == fs_to_finish;
      native_pair[0]->info.next_stage = MESA_SHADER_FRAGMENT;
      kk_lower_hw_vs(native_pair[0], state, false);
      msl_nir_lower_clip_cull_distance(native_pair[0], 0);
      /* VBO lowering waits until linking establishes the owning root mask. */
      /* The first descriptor pass rewrites uses but keeps dead resource
       * descriptors until DCE. Remove those before lowering only new sysvals. */
      NIR_PASS(_, native_pair[0], nir_opt_dce);
      NIR_PASS(_, native_pair[0], kk_nir_lower_descriptors, false, vertex_robustness, 0, NULL);
      nir_opt_varyings_bulk(native_pair, 2, true, UINT32_MAX, UINT32_MAX, nir_opts, NULL, NULL);
      nir_opt_varyings_bulk(native_pair, 2, true, UINT32_MAX, UINT32_MAX, nir_opts, NULL, NULL);
      /* This clone predates deferred fragment finishing. Use its original
       * descriptor layouts, and leave already-finished incoming IR alone. */
      if (native_fragment_needs_finish) {
         const struct vk_shader_compile_info *info = NULL;
         for (unsigned i = 0; i < shader_count; ++i)
            if (infos[i].stage == MESA_SHADER_FRAGMENT) info = &infos[i];
         kk_finish_fragment_nir(dev, native_pair[1], state, info, features, false);
      }
   }
   /* Mesh producers feed the transaction from their retained raster outputs,
    * never through a passthrough geometry stage. */
   bool mesh_producer = false;
   for (unsigned i = 0; i < shader_count; ++i)
      mesh_producer |= nir_shaders[i]->info.stage == MESA_SHADER_MESH;
   if (!explicit_geometry && !mesh_producer &&
       (xfb || pixel_envelope || polygon_capture || poly_layer_replay)) {
      nir_shader *producer = NULL;
      unsigned insert = shader_count;
      for (unsigned i = 0; i < shader_count; ++i) {
         if (nir_shaders[i]->info.stage != MESA_SHADER_FRAGMENT) producer = nir_shaders[i];
         if (nir_shaders[i]->info.stage == MESA_SHADER_FRAGMENT) insert = i;
      }
      assert(producer && state);
      /* The native alternative was cloned above with ordinary amplification.
       * Only its captured sibling consumes the existing per-view uniform. */
      if (state->mv->view_mask && producer->info.stage == MESA_SHADER_VERTEX)
         kk_poly_layer_capture_view(producer, state->mv->view_mask);
      producer->info.next_stage = MESA_SHADER_GEOMETRY;
      size_t key_size = poly_passthrough_gs_key_size(producer->xfb_info ? producer->xfb_info->output_count : 0);
      struct poly_passthrough_gs_key *key = rzalloc_size(NULL, key_size);
      key->prim = u_reduced_prim(vk_topology_to_mesa(state->ia->primitive_topology));
      if (tess) {
         key->prim = producer->info.tess.point_mode ? MESA_PRIM_POINTS :
            (producer->info.tess._primitive_mode == TESS_PRIMITIVE_ISOLINES ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES);
      }
      key->outputs = producer->info.outputs_written;
      key->clip_distance_array_size = producer->info.clip_distance_array_size;
      key->cull_distance_array_size = producer->info.cull_distance_array_size;
      memcpy(key->xfb_stride, producer->info.xfb_stride, sizeof(key->xfb_stride));
      if (producer->xfb_info)
         memcpy(&key->xfb_info, producer->xfb_info,
                nir_xfb_info_size(producer->xfb_info->output_count));
      nir_foreach_function_impl(impl, producer) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic) continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_output) continue;
               unsigned slot = nir_intrinsic_io_semantics(intr).location;
               key->output_components[slot] = MAX2(key->output_components[slot],
                  nir_intrinsic_component(intr) + intr->num_components);
               key->output_types[slot] = nir_intrinsic_src_type(intr);
            }
         }
      }
      nir_builder builder = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
         producer->options, "Poly transform feedback passthrough");
      poly_nir_passthrough_gs(&builder, key);
      if (pixel_envelope || polygon_capture || poly_layer_replay)
         nir_shader_intrinsics_pass(builder.shader, kk_polygon_passthrough_primitive_id,
                                    nir_metadata_control_flow, NULL);
      ralloc_free(key);
      builder.shader->info.io_lowered = true;
      msl_preprocess_nir(builder.shader);
      for (unsigned i = total_shaders; i > insert; --i)
         nir_shaders[i] = nir_shaders[i - 1];
      nir_shaders[insert] = builder.shader;
      ++total_shaders;
   }
   if (state && nir_shaders[total_shaders - 1]->info.stage != MESA_SHADER_FRAGMENT) {
      nir_shaders[total_shaders] = get_empty_nir(dev, MESA_SHADER_FRAGMENT, state, features);
      fs_to_finish = nir_shaders[total_shaders];
      ++total_shaders;
   }

   /* KK_WORKAROUND_19 */
   const bool apply_wa19 = explicit_geometry &&
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19));

   /* nir_opt_varyings_bulk removes a GS primitive ID output that the FS does
    * not read as an input. The FS is last and a GS right before it. */
   if (total_shaders >= 2u &&
       (nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_GEOMETRY ||
        nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_MESH)) {
      kk_forward_gs_primitive_id(nir_shaders[total_shaders - 2u],
                                 nir_shaders[total_shaders - 1u]);
   }

   /* The coarse pair links its own vertex clone: the main link may move
    * fragment work into the vertex stage for the fine shader. */
   nir_shader *coarse_pair[2] = {NULL, NULL};
   bool fsr_primitive_rate = false;
   struct kk_per_vertex_map coarse_map = {0};
   if (coarse_fs) {
      assert(total_shaders == 2 && nir_shaders[0]->info.stage == MESA_SHADER_VERTEX);
      fsr_primitive_rate =
         nir_shaders[0]->info.outputs_written & VARYING_BIT_PRIMITIVE_SHADING_RATE;
      coarse_pair[0] = nir_shader_clone(NULL, nir_shaders[0]);
      coarse_pair[1] = coarse_fs;
      if (coarse_fs->info.inputs_read & VARYING_BIT_PRIMITIVE_SHADING_RATE)
         NIR_PASS(_, coarse_pair[0], kk_lower_primitive_rate_default);
      nir_opt_varyings_bulk(coarse_pair, 2, true, UINT32_MAX, UINT32_MAX, nir_opts, NULL, NULL);
      nir_opt_varyings_bulk(coarse_pair, 2, true, UINT32_MAX, UINT32_MAX, nir_opts, NULL, NULL);
      kk_finish_fragment_nir(dev, coarse_fs, state, &infos[1], features, false);
      NIR_PASS(_, coarse_fs, kk_nir_lower_fs_per_vertex_inputs, coarse_pair[0], false,
               &coarse_map);
   }

   /* Preserve upstream XFB side effects through the original varying linker,
    * before Poly lowers those IO stores to Metal device writes. */
   for (unsigned i = 0; i < total_shaders; ++i) {
      if (nir_shaders[i]->xfb_info)
         NIR_PASS(_, nir_shaders[i], nir_io_add_intrinsic_xfb_info);
   }
   nir_opt_varyings_bulk(nir_shaders, total_shaders, true, UINT32_MAX,
                         UINT32_MAX, nir_opts, NULL, NULL);
   /* Second pass is required because some dEQP-VK.glsl.matrix.sub.dynamic.*
    * would fail otherwise due to vertex outputting vec4 while fragments reading
    * vec3 when in reality only vec3 is needed. */
   nir_opt_varyings_bulk(nir_shaders, total_shaders, true, UINT32_MAX,
                         UINT32_MAX, nir_opts, NULL, NULL);

   /* Link original inputs before the fine epilogue; its complete native
    * inputs must exist before the one mesh/per-vertex packing decision. */
   for (unsigned i = 0; i < total_shaders; i++) {
      nir_shader *fs = nir_shaders[i];
      if (fs->info.stage != MESA_SHADER_FRAGMENT || fs != fs_to_finish) continue;
      const struct vk_shader_compile_info *info = NULL;
      for (unsigned j = 0; j < shader_count; j++)
         if (infos[j].stage == MESA_SHADER_FRAGMENT) info = &infos[j];
      /* Main and native alternatives share the same fine epilogue and
       * descriptor finishing. */
      kk_finish_fragment_nir(dev, fs, state, info, features, depth_bounds);
   }

   nir_shader *conservative_fs = kk_conservative_possible(state) &&
      nir_shaders[total_shaders - 1u]->info.stage == MESA_SHADER_FRAGMENT
      ? nir_shader_clone(NULL, nir_shaders[total_shaders - 1u]) : NULL;
   /* The normal fragment finish gathered current system-value metadata.
    * Classify only now: early preprocessing metadata predates sysval lowering. */
   struct msl_per_vertex_inputs native_inputs;
   bool native_per_vertex =
      (barycentric_inputs & KK_BARYCENTRIC_INPUT_PER_VERTEX) &&
      pdev->info.gpu_apple_family >= 10 && !pixel_envelope && !polygon_capture &&
      !poly_layer_replay && !native_pair[0] &&
      kk_barycentric_native_per_vertex(total_shaders, nir_shaders, state,
                                       &native_inputs);
   bool force_per_vertex = kk_barycentric_force_per_vertex(
      shader_count, infos, state, enabled_features,
      native_per_vertex ? barycentric_inputs & ~KK_BARYCENTRIC_INPUT_PER_VERTEX
                        : barycentric_inputs);
   struct kk_per_vertex_map per_vertex_map = {0};
   if (total_shaders >= 2u &&
       nir_shaders[total_shaders - 1u]->info.stage == MESA_SHADER_FRAGMENT &&
       nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_MESH)
      NIR_PASS(_, nir_shaders[total_shaders - 1u], kk_nir_lower_mesh_flat_inputs,
               nir_shaders[total_shaders - 2u],
               barycentric_inputs & KK_BARYCENTRIC_INPUT_PER_VERTEX,
               &per_vertex_map);
   if (state && total_shaders >= 2u &&
       nir_shaders[total_shaders - 1u]->info.stage == MESA_SHADER_FRAGMENT &&
       (nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_VERTEX ||
        nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_TESS_EVAL ||
        nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_GEOMETRY))
      NIR_PASS(
         _, nir_shaders[total_shaders - 1u], kk_nir_lower_fs_per_vertex_inputs,
         nir_shaders[total_shaders - 2u], force_per_vertex,
         &per_vertex_map);

   if (per_vertex_map.out_of_slots || coarse_map.out_of_slots) {
      for (uint32_t i = 0; i < total_shaders; i++) {
         ralloc_free(nir_shaders[i]);
      }
      ralloc_free(coarse_pair[0]);
      ralloc_free(coarse_pair[1]);
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
      return kk_errorf(dev, VK_ERROR_UNKNOWN,
                       "Out of varying slots for barycentric emulation");
   }

   const struct kk_compile_options compile_options = {
      .depth_bounds = depth_bounds,
      .pixel_envelope = pixel_envelope,
      .pixel_sample_shading = pixel_sample_shading,
      .poly_layer_replay = poly_layer_replay,
      .polygon_capture = polygon_capture,
      .polygon_regular = polygon_regular,
      .per_vertex_map = &per_vertex_map,
      .native_per_vertex = native_per_vertex && !per_vertex_map.active
         ? &native_inputs : NULL,
      .mesh_provoking_last = mesh_static_last && mesh_flat_order,
      .mesh_provoking_dynamic = mesh_dynamic_provoking && mesh_flat_order,
      .mesh_queries = features & BITFIELD_BIT(KK_FEAT_MESH_QUERIES),
      .pipeline_statistics = features & BITFIELD_BIT(KK_FEAT_PIPELINE_STATISTICS),
      .geometry_reports = features & BITFIELD_BIT(KK_FEAT_GEOMETRY_REPORTS),
      .conservative_fs = conservative_fs,
   };
   struct kk_shader *gs_mesh = NULL;
   /* Ordinary VS/FS never enters this branch or allocates alternate state. */
   if (explicit_geometry && !tess && total_shaders == 3 &&
       nir_shaders[0]->info.stage == MESA_SHADER_VERTEX &&
       nir_shaders[1]->info.stage == MESA_SHADER_GEOMETRY && !pixel_envelope &&
       !poly_layer_replay && !state->mv->view_mask &&
       !(infos[0].flags & VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT) &&
       !sparse_modes) {
      /* Embedded sampler ownership and indirect executable binding remain
       * with their existing compute executable in this bounded route. */
      bool supported_bindings = true;
      for (unsigned i = 0; i < shader_count; ++i)
         supported_bindings &= !infos[i].embedded_sampler_count &&
            !(infos[i].flags & (VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT |
                               VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT));
      if (supported_bindings)
         result = kk_compile_gs_mesh(dev, nir_shaders[0], nir_shaders[1],
                                  nir_shaders[2], state, vertex_robustness,
                                  &per_vertex_map, pAllocator, &gs_mesh);
      if (result != VK_SUCCESS) {
         for (unsigned i = 0; i < total_shaders; i++)
            ralloc_free(nir_shaders[i]);
         ralloc_free(conservative_fs);
         ralloc_free(native_pair[0]);
         ralloc_free(native_pair[1]);
         ralloc_free(coarse_pair[0]);
         ralloc_free(coarse_pair[1]);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return result;
      }
   }

   for (uint32_t i = 0; i < total_shaders; i++) {
      struct kk_shader *prev_stage = i > 0 ? shaders[i - 1] : NULL;
      result =
         kk_compile_shader(dev, nir_shaders[i], prev_stage, vertex_robustness,
                           state, &compile_options, pAllocator, &shaders[i], apply_wa19);
      if (i == 0 && result == VK_SUCCESS && gs_mesh) {
         shaders[0]->gs_mesh = gs_mesh;
         gs_mesh = NULL;
      }
      if (result == VK_SUCCESS) {
         for (uint32_t input = 0; input < shader_count; ++input) {
            if (infos[input].stage != shaders[i]->vk.stage) continue;
            result = kk_shader_embedded_samplers_init(dev, shaders[i],
               infos[input].embedded_sampler_count, infos[input].embedded_samplers);
            break;
         }
         if (result != VK_SUCCESS) {
            kk_shader_destroy(&dev->vk, shaders[i], pAllocator);
            shaders[i] = NULL;
         }
      }

      if (result != VK_SUCCESS) {
         if (gs_mesh) kk_shader_destroy(&dev->vk, gs_mesh, pAllocator);
         /* Clean up all the shaders before this point */
         for (uint32_t j = 0; j < i; j++)
            kk_shader_destroy(&dev->vk, shaders[j], pAllocator);

         /* Clean up all the NIR after this point */
         for (uint32_t j = i + 1; j < total_shaders; j++) {
            ralloc_free(nir_shaders[j]);
         }
         ralloc_free(native_pair[0]);
         ralloc_free(native_pair[1]);
         ralloc_free(coarse_pair[0]);
         ralloc_free(coarse_pair[1]);
         /* Memset the output array */
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

         return result;
      }
   }

   if (coarse_pair[0]) {
      /* The vertex shader owns both variants. Only their MSL is kept. */
      struct kk_compile_options coarse_options = compile_options;
      coarse_options.per_vertex_map = &coarse_map;
      coarse_options.native_per_vertex = NULL;
      coarse_options.conservative_fs = NULL;
      struct kk_shader *coarse[2] = {NULL, NULL};
      result = kk_compile_shader(dev, coarse_pair[0], NULL, vertex_robustness, state,
                                 &coarse_options, pAllocator, &coarse[0], false);
      if (result == VK_SUCCESS)
         result = kk_compile_shader(dev, coarse_pair[1], coarse[0], vertex_robustness, state,
                                    &coarse_options, pAllocator, &coarse[1], false);
      else
         ralloc_free(coarse_pair[1]);
      coarse_pair[0] = coarse_pair[1] = NULL;
      if (result == VK_SUCCESS) {
         kk_msl_copy(&shaders[0]->fsr_coarse[0], &coarse[0]->msl_data[MESA_SHADER_VERTEX]);
         kk_msl_copy(&shaders[0]->fsr_coarse[1], &coarse[1]->msl_data[MESA_SHADER_FRAGMENT]);
         shaders[0]->info.vs.fsr_coarse = true;
         shaders[0]->info.vs.fsr_coarse_slots = coarse[1]->info.fs.fsr_slots;
         shaders[0]->info.vs.fsr_primitive_rate = fsr_primitive_rate;
      }
      for (unsigned i = 0; i < 2; ++i)
         if (coarse[i]) kk_shader_destroy(&dev->vk, coarse[i], pAllocator);
      if (result != VK_SUCCESS) {
         for (uint32_t i = 0; i < total_shaders; i++)
            kk_shader_destroy(&dev->vk, shaders[i], pAllocator);
         ralloc_free(native_pair[0]);
         ralloc_free(native_pair[1]);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return result;
      }
   }

   /* Retain the stage-filtered layout extent in serialized shader info.
    * Graphics stages share one root, including stages lowered through Poly. */
   if (dgc_graphics && !dgc_replay) {
      for (uint32_t i = 0; i < total_shaders; ++i)
         dgc_replay |= shaders[i]->info.stage == MESA_SHADER_FRAGMENT &&
                       shaders[i]->info.fs.emulates_per_vertex_inputs;
   }
   const bool indirect_bindable =
      infos[0].flags & VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT;
   /* Shader objects are zero-allocated. Leave unused DGC metadata cold rather
    * than writing it for every stage of an ordinary pipeline. */
   if (dgc_replay || dgc_interlock_guard || indirect_bindable) {
      for (uint32_t i = 0; i < total_shaders; ++i) {
         shaders[i]->info.dgc_replay = dgc_replay;
         shaders[i]->info.dgc_interlock_guard = dgc_interlock_guard;
         shaders[i]->info.indirect_bindable = indirect_bindable;
      }
   }
   push_size = MAX2(push_size, heap_push_size);
   /* Rate state follows the push constants in the root table. Pipelines
    * upload it only when their fragment shader reads it; separately
    * compiled stages cannot tell and always do. */
   if (kk_fsr_device(dev) && infos[0].stage != MESA_SHADER_COMPUTE &&
       !mesa_shader_stage_is_rt(infos[0].stage)) {
      bool fsr_root = !state;
      for (uint32_t i = 0; i < total_shaders; ++i)
         fsr_root |= shaders[i]->info.stage == MESA_SHADER_FRAGMENT &&
                     shaders[i]->info.fs.fsr_root;
      if (fsr_root)
         push_size = KK_FSR_PUSH_SIZE;
   }
   for (uint32_t i = 0; i < total_shaders; ++i) {
      shaders[i]->info.push_size = push_size;
      shaders[i]->info.descriptor_heap = infos[0].flags & VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT;
   }

   /* Compile pipeline:
    * 1. Compute pipeline
    * 2. Graphics with all stages (since we don't support GPL nor shader
    * objects for now). This will be addressed later.
    */
   if (shaders[0]->vk.stage == MESA_SHADER_COMPUTE) {
      struct kk_shader *s = shaders[0];
      uint32_t local_size_threads = s->info.cs.local_size.x *
                                    s->info.cs.local_size.y *
                                    s->info.cs.local_size.z;
      /* Sparse residency guards are already part of the generated MSL; only
       * the native library and pipeline build moves to the compiler queue.
       * Guarded variants selected at bind compile outside pipeline creation. */
      bool deferred = kk_translate_only ||
         (kk_defer_compute && !s->info.indirect_bindable &&
          !s->msl_data[MESA_SHADER_COMPUTE].uses_atomic64_locks &&
          kk_async_compute_start(dev, s, kk_compile_async_compute));
      if (!deferred)
         result = kk_compile_compute_pipeline(dev, s, &s->msl_data[MESA_SHADER_COMPUTE],
                                              local_size_threads, &s->pipeline.cs);
      if (result == VK_SUCCESS && s->info.indirect_bindable &&
          !kk_dgc_get_compute_pipeline(dev, s))
         result = VK_ERROR_INVALID_SHADER_NV;
   } else {
      gather_graphics_pipeline_create_info(state, shaders, total_shaders);
      if (depth_bias_control) {
         struct kk_shader *producer = shaders[
            shaders[0]->info.stage == MESA_SHADER_TASK ? 1 : 0];
         producer->info.depth_bias_control = depth_bias_control;
      }
      if (native_pair[0]) {
         NIR_PASS(_, native_pair[0], nir_opt_dce);
         nir_shader_gather_info(native_pair[0], nir_shader_get_entrypoint(native_pair[0]));
         kk_lower_vs_vbo_mask(native_pair[0], state, vertex_robustness,
                              shaders[0]->info.vs.attribs_read);
         NIR_PASS(_, native_pair[0], msl_nir_lower_instance_id);
         NIR_PASS(_, native_pair[0], nir_opt_dce);
         NIR_PASS(_, native_pair[0], kk_nir_lower_descriptors, false,
                  vertex_robustness, 0, NULL);
         NIR_PASS(_, native_pair[0], kk_nir_lower_polygon_scalar_outputs,
                  native_pair[0]->info.outputs_written);
         kk_compile_msl(dev, native_pair[0], state, &shaders[0]->polygon_native);
         kk_line_fragment(native_pair[1], false, state);
         kk_compile_msl(dev, native_pair[1], state, &shaders[0]->polygon_native_fs);
         native_pair[0] = native_pair[1] = NULL;
         shaders[0]->info.polygon_native = true;
      }
      shaders[0]->info.api_geometry = explicit_geometry;
      result = kk_compile_graphics_pipeline(dev, shaders[shaders[0]->info.stage == MESA_SHADER_TASK ? 1 : 0]);

      /* Generated Poly and empty-fragment leaves are already copied into the
       * original vertex pipeline and share its normal lifetime. */
   }

   if (result != VK_SUCCESS) {
      for (uint32_t i = 0; i < total_shaders; i++) {
         kk_shader_destroy(&dev->vk, shaders[i], pAllocator);
      }

      ralloc_free(native_pair[0]);
      ralloc_free(native_pair[1]);
      /* Memset the output array */
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
   } else {
      for (unsigned i = 0; i < shader_count; ++i) {
         for (unsigned j = 0; j < total_shaders; ++j)
            if (shaders[j]->vk.stage == infos[i].stage) shaders_out[i] = &shaders[j]->vk;
      }
      for (unsigned j = 0; j < total_shaders; ++j) {
         bool original = false;
         for (unsigned i = 0; i < shader_count; ++i) original |= shaders[j]->vk.stage == infos[i].stage;
         if (!original) kk_shader_destroy(&dev->vk, shaders[j], pAllocator);
      }
   }

   return result;
}

/* A GS and the VS holding its pipeline also carry the GS compute pass. */
static bool
kk_has_gs_main(const struct kk_shader_info *info)
{
   return info->stage == MESA_SHADER_GEOMETRY ||
          (info->stage == MESA_SHADER_VERTEX &&
           (info->vs.additional_stages_bits &
            BITFIELD_BIT(MESA_SHADER_GEOMETRY)));
}

static void
kk_msl_serialize(const struct msl_compile_data *data, struct blob *blob)
{
   uint32_t entrypoint_length = strlen(data->entrypoint_name) + 1;
   uint32_t code_length = strlen(data->code) + 1;
   blob_write_uint32(blob, entrypoint_length);
   blob_write_uint32(blob, code_length);
   blob_write_uint8(blob, 0x80u | (data->requires_msl41 ? 1u : 0u) |
                         (data->uses_matrix_coordinates ? 2u : 0u) |
                         (data->uses_atomic64_locks ? 4u : 0u) |
                         (data->uses_pipeline_statistics ? 8u : 0u) |
                         ((data->uses_sampler_emulation & KK_SAMPLER_EMULATION_GENERIC) ? 16u : 0u) |
                         ((data->uses_sampler_emulation & KK_SAMPLER_EMULATION_CUBE) ? 64u : 0u) |
                         (data->requires_sampler_emulation ? 32u : 0u));
   blob_write_bytes(blob, data->entrypoint_name, entrypoint_length);
   blob_write_bytes(blob, data->code, code_length);
}

#include "kk_shader_cache_bindings.h"

static bool
kk_shader_serialize_native(struct vk_device *vk_dev, const struct vk_shader *vk_shader,
                    struct blob *blob)
{
   struct kk_shader *shader = container_of(vk_shader, struct kk_shader, vk);

   if (shader->info.stage == MESA_SHADER_COMPUTE && shader->pipeline.compute.pending &&
       !kk_async_compute_serializable(shader))
      return false;
   if (!kk_shader_cache_write_bindings(shader, blob))
      return false;
   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   if (shader->info.gpl_kind == KK_GPL_LIBRARY_SOURCE)
      return !blob->out_of_memory;
   if (kk_shader_stage_has_mesh_info(shader->info.stage))
      blob_write_bytes(blob, &shader->mesh->info, sizeof(shader->mesh->info));
   kk_msl_serialize(&shader->msl_data[shader->info.stage], blob);
   if ((shader->info.stage == MESA_SHADER_VERTEX || shader->info.stage == MESA_SHADER_MESH)) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         kk_msl_serialize(&shader->msl_data[stage], blob);
      }
   }
   if (kk_has_gs_main(&shader->info))
      kk_msl_serialize(&shader->gs_main, blob);

   u_foreach_bit(i, shader->info.gs_aux_mask)
      kk_msl_serialize(&shader->gs_aux[i], blob);
   if (shader->info.polygon_point || shader->info.poly_layer_replay || shader->info.interlock_envelope || shader->info.mesh_line ||
       shader->info.mesh_point_front) {
      for (unsigned i = 0; i < ARRAY_SIZE(shader->polygon); ++i) {
         blob_write_uint8(blob, shader->polygon[i].code != NULL);
         if (shader->polygon[i].code) kk_msl_serialize(&shader->polygon[i], blob);
      }
   }
   if (shader->info.polygon_native) {
      kk_msl_serialize(&shader->polygon_native, blob);
      kk_msl_serialize(&shader->polygon_native_fs, blob);
   }
   if (shader->info.stage == MESA_SHADER_VERTEX && shader->info.vs.fsr_coarse) {
      kk_msl_serialize(&shader->fsr_coarse[0], blob);
      kk_msl_serialize(&shader->fsr_coarse[1], blob);
   }
   if (shader->info.has_tile)
      kk_msl_serialize(&shader->tile_msl, blob);
   kk_interlock_shader_serialize(shader, blob);
   if (shader->info.stage == MESA_SHADER_VERTEX && shader->info.api_geometry) {
      blob_write_uint8(blob, shader->gs_mesh != NULL);
      if (shader->gs_mesh && !kk_shader_serialize_native(vk_dev, &shader->gs_mesh->vk, blob))
         return false;
   }
   if (shader->info.gpl_kind != KK_GPL_NONE && !kk_gpl_shader_serialize(shader, blob))
      return false;
   return !blob->out_of_memory;
}

static VkResult
kk_msl_deserialize(struct blob_reader *blob, struct msl_compile_data *data)
{
   const uint32_t entrypoint_length = blob_read_uint32(blob);
   const uint32_t code_length = blob_read_uint32(blob);
   const uint8_t flags = blob_read_uint8(blob);
   data->requires_msl41 = (flags & 1u) != 0;
   data->uses_matrix_coordinates = (flags & 2u) != 0;
   data->uses_atomic64_locks = (flags & 4u) != 0;
   data->uses_pipeline_statistics = (flags & 8u) != 0;
   data->uses_sampler_emulation =
      ((flags & 16u) ? KK_SAMPLER_EMULATION_GENERIC : 0) |
      ((flags & 64u) ? KK_SAMPLER_EMULATION_CUBE : 0);
   data->requires_sampler_emulation = (flags & 32u) != 0;
   data->entrypoint_name = ralloc_array(NULL, char, entrypoint_length);
   if (data->entrypoint_name == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   data->code = ralloc_array(NULL, char, code_length);
   if (data->code == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   blob_copy_bytes(blob, (void *)data->entrypoint_name, entrypoint_length);
   blob_copy_bytes(blob, (void *)data->code, code_length);

   if (blob->overrun || !entrypoint_length || !code_length ||
       data->entrypoint_name[entrypoint_length - 1] || data->code[code_length - 1] ||
       (!(flags & 0x80u) && (flags & 124u)) ||
       ((flags & 32u) && !(flags & 16u)))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   /* The old shared sampler constant cannot represent independent domains. */
   if (data->uses_sampler_emulation &&
       !strstr(data->code, "kk_non_seamless_cube_active"))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   /* Old ordinary source remains reusable. Old atomic source loaded its
    * address from root word0 and must be recompiled for specialization. */
   if (!(flags & 0x80u) && strstr(data->code, "kk_atomic64_lock("))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   return VK_SUCCESS;
}

#include "kk_gpl_pipeline.h"

static VkResult
kk_deserialize_shader_native_inner(struct vk_device *vk_dev, struct blob_reader *blob,
                      uint32_t binary_version,
                      const VkAllocationCallbacks *pAllocator,
                      struct vk_shader **shader_out, bool internal_mesh)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   struct kk_shader_cache_bindings bindings;
   VkResult result = kk_shader_cache_read_bindings(dev, blob, &bindings);
   if (result != VK_SUCCESS)
      return result;
   struct kk_shader_info info;
   blob_copy_bytes(blob, &info, sizeof(info));
   if ((unsigned)info.stage >= MESA_ALL_SHADER_STAGES ||
       info.gpl_kind > KK_GPL_EXECUTABLE ||
       (internal_mesh && info.gpl_kind != KK_GPL_NONE) ||
       (info.gpl_kind == KK_GPL_LIBRARY_PRERASTER && info.stage != MESA_SHADER_VERTEX) ||
       (info.gpl_kind == KK_GPL_LIBRARY_FRAGMENT && info.stage != MESA_SHADER_FRAGMENT) ||
       (info.gpl_kind == KK_GPL_EXECUTABLE &&
        (info.stage != MESA_SHADER_VERTEX ||
         info.vs.additional_stages_bits != BITFIELD_BIT(MESA_SHADER_FRAGMENT))) ||
       (info.gpl_kind == KK_GPL_LIBRARY_SOURCE &&
        !(mesa_to_vk_shader_stage(info.stage) &
          (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT))))
      return kk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   struct kk_mesh_shader_info mesh_info;
   if (!blob->overrun && info.gpl_kind != KK_GPL_LIBRARY_SOURCE &&
       kk_shader_stage_has_mesh_info(info.stage))
      blob_copy_bytes(blob, &mesh_info, sizeof(mesh_info));
   if (blob->overrun ||
       (internal_mesh &&
        (info.stage != MESA_SHADER_MESH || !info.api_geometry ||
         !mesh_info.gs_max_objects || !mesh_info.has_task ||
         mesh_info.local_size.x != 1 || mesh_info.local_size.y != 1 ||
         mesh_info.local_size.z != 1 || mesh_info.task_local_size.x != 1 ||
         mesh_info.task_local_size.y != 1 || mesh_info.task_local_size.z != 1 ||
         mesh_info.max_vertices > 256 || mesh_info.max_primitives > 512 ||
         mesh_info.task_grid_bound > KK_MESH_NATIVE_GROUPS)))
      return kk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct kk_shader *shader = vk_shader_zalloc(
      &dev->vk, &kk_shader_ops, info.stage, pAllocator, kk_shader_size(info.stage));
   if (shader == NULL)
      return kk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Cache incompatibility can fail before any source is accepted. Cleanup
    * must already know the actual stage owning that partial source. */
   shader->info = info;
   kk_shader_init_mesh_state(shader, info.stage);
   if (shader->mesh && info.gpl_kind != KK_GPL_LIBRARY_SOURCE)
      shader->mesh->info = mesh_info;

   result = kk_shader_cache_restore_bindings(dev, shader, &bindings);
   if (result != VK_SUCCESS)
      goto fail;
   if (info.gpl_kind == KK_GPL_LIBRARY_SOURCE) {
      *shader_out = &shader->vk;
      return VK_SUCCESS;
   }
   result = kk_msl_deserialize(blob, &shader->msl_data[info.stage]);
   if (result != VK_SUCCESS)
      goto fail;

   if ((shader->info.stage == MESA_SHADER_VERTEX || shader->info.stage == MESA_SHADER_MESH)) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         result = kk_msl_deserialize(blob, &shader->msl_data[stage]);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   if (kk_has_gs_main(&info)) {
      result = kk_msl_deserialize(blob, &shader->gs_main);
      if (result != VK_SUCCESS)
         goto fail;
   }

   u_foreach_bit(i, info.gs_aux_mask) {
      result = kk_msl_deserialize(blob, &shader->gs_aux[i]);
      if (result != VK_SUCCESS) goto fail;
   }
   if (info.polygon_point || info.poly_layer_replay || info.interlock_envelope || info.mesh_line ||
       info.mesh_point_front) {
      for (unsigned i = 0; i < ARRAY_SIZE(shader->polygon); ++i) {
         if (!blob_read_uint8(blob)) continue;
         result = kk_msl_deserialize(blob, &shader->polygon[i]);
         if (result != VK_SUCCESS) goto fail;
      }
   }
   if (info.polygon_native) {
      result = kk_msl_deserialize(blob, &shader->polygon_native);
      if (result != VK_SUCCESS) goto fail;
      result = kk_msl_deserialize(blob, &shader->polygon_native_fs);
      if (result != VK_SUCCESS) goto fail;
   }
   if (info.stage == MESA_SHADER_VERTEX && info.vs.fsr_coarse) {
      for (unsigned i = 0; i < ARRAY_SIZE(shader->fsr_coarse); ++i) {
         result = kk_msl_deserialize(blob, &shader->fsr_coarse[i]);
         if (result != VK_SUCCESS) goto fail;
      }
   }
   if (info.has_tile) {
      result = kk_msl_deserialize(blob, &shader->tile_msl);
      if (result != VK_SUCCESS) goto fail;
   }
   result = kk_interlock_shader_deserialize(shader, blob);
   if (result != VK_SUCCESS) goto fail;
   if (info.stage == MESA_SHADER_VERTEX && info.api_geometry) {
      uint8_t present = blob_read_uint8(blob);
      if (present > 1 || blob->overrun) {
         result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
         goto fail;
      }
      if (present) {
         struct vk_shader *child = NULL;
         result = kk_deserialize_shader_native_inner(vk_dev, blob, binary_version,
                                                     pAllocator, &child, true);
         if (result != VK_SUCCESS)
            goto fail;
         shader->gs_mesh = container_of(child, struct kk_shader, vk);
      }
   }

   kk_shader_sampler_info(shader);
   if (info.gpl_kind != KK_GPL_NONE) {
      result = kk_gpl_shader_deserialize(dev, shader, blob, pAllocator);
      if (result != VK_SUCCESS)
         goto fail;
      *shader_out = &shader->vk;
      return VK_SUCCESS;
   }
   if (info.stage == MESA_SHADER_COMPUTE) {
      uint32_t local_size_threads = shader->info.cs.local_size.x *
                                    shader->info.cs.local_size.y *
                                    shader->info.cs.local_size.z;
      /* A cache hit restores the same MSL a fresh compile produces, so the
       * native build defers exactly as it does after a fresh compile: an
       * ordinary vkCreateComputePipelines on a warm cache no longer waits
       * for the Metal library and pipeline on the application thread. */
      bool deferred = kk_translate_only ||
         (kk_defer_compute && !shader->info.indirect_bindable &&
          !shader->msl_data[MESA_SHADER_COMPUTE].uses_atomic64_locks &&
          kk_async_compute_start(dev, shader, kk_compile_async_compute));
      if (!deferred)
         result = kk_compile_compute_pipeline(
            dev, shader, &shader->msl_data[MESA_SHADER_COMPUTE], local_size_threads,
            &shader->pipeline.cs);
      if (result == VK_SUCCESS && shader->info.indirect_bindable &&
          !kk_dgc_get_compute_pipeline(dev, shader))
         result = VK_ERROR_INVALID_SHADER_NV;
   } else if (info.stage == MESA_SHADER_VERTEX || info.stage == MESA_SHADER_MESH) {
      result = kk_compile_graphics_pipeline(dev, shader);
   }

   if (result != VK_SUCCESS)
      goto fail;

   *shader_out = &shader->vk;

   return VK_SUCCESS;

fail:
   kk_shader_destroy(&dev->vk, shader, pAllocator);
   return kk_error(dev, result);
}

static VkResult
kk_deserialize_shader_native(struct vk_device *vk_dev, struct blob_reader *blob,
   uint32_t binary_version, const VkAllocationCallbacks *alloc,
   struct vk_shader **out)
{
   return kk_deserialize_shader_native_inner(vk_dev, blob, binary_version, alloc, out, false);
}

static void
kk_cmd_init_matrix_coordinates(struct kk_cmd_buffer *cmd)
{
   /* Exact binary16 encodings of the immutable coordinate ramp 0..63. */
   static const uint16_t matrix_coordinates[64] = {
      0x0000, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700,
      0x4800, 0x4880, 0x4900, 0x4980, 0x4a00, 0x4a80, 0x4b00, 0x4b80,
      0x4c00, 0x4c40, 0x4c80, 0x4cc0, 0x4d00, 0x4d40, 0x4d80, 0x4dc0,
      0x4e00, 0x4e40, 0x4e80, 0x4ec0, 0x4f00, 0x4f40, 0x4f80, 0x4fc0,
      0x5000, 0x5020, 0x5040, 0x5060, 0x5080, 0x50a0, 0x50c0, 0x50e0,
      0x5100, 0x5120, 0x5140, 0x5160, 0x5180, 0x51a0, 0x51c0, 0x51e0,
      0x5200, 0x5220, 0x5240, 0x5260, 0x5280, 0x52a0, 0x52c0, 0x52e0,
      0x5300, 0x5320, 0x5340, 0x5360, 0x5380, 0x53a0, 0x53c0, 0x53e0,
   };
   STATIC_ASSERT(sizeof(matrix_coordinates) ==
                 sizeof(cmd->state.cs.descriptors.root.cs.matrix_coordinates));
   memcpy(cmd->state.cs.descriptors.root.cs.matrix_coordinates,
          matrix_coordinates, sizeof(matrix_coordinates));
   cmd->state.cs.matrix_coordinates_initialized = true;
   cmd->state.cs.descriptors.root_dirty = true;
}

static void
kk_sparse_shader_bound(struct kk_cmd_buffer *cmd, const struct kk_shader *shader)
{
   if (!shader || !(shader->info.sparse_modes & KK_SPARSE_BUFFER)) return;
   cmd->uses_sparse_buffers = true;
   struct kk_descriptor_state *gfx = &cmd->state.gfx.descriptors;
   struct kk_descriptor_state *cs = &cmd->state.cs.descriptors;
   /* Meta state restore may clear one root while the command-buffer usage
    * bit remains set. Repair either root at bind, never at draw/dispatch. */
   if (!gfx->root.sparse_state || !cs->root.sparse_state) {
      uint64_t address = kk_sparse_device_address(kk_cmd_buffer_device(cmd));
      assert(address);
      gfx->root_dirty |= gfx->root.sparse_state != address;
      cs->root_dirty |= cs->root.sparse_state != address;
      gfx->root.sparse_state = cs->root.sparse_state = address;
   }
}

static void
kk_cmd_bind_compute_shader_selected(struct kk_cmd_buffer *cmd, struct kk_shader *shader)
{
   VkResult ready = shader && shader->info.stage == MESA_SHADER_COMPUTE &&
      shader->pipeline.compute.pending ? kk_async_compute_join(shader) : VK_SUCCESS;
   if (unlikely(ready != VK_SUCCESS)) {
      cmd->state.shaders[MESA_SHADER_COMPUTE] = shader;
      /* vkEndCommandBuffer reports a failed build as out of host memory, as
       * other Mesa drivers do; device loss is not one of its results. */
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   kk_sparse_shader_bound(cmd, shader);
   if (shader && shader->msl_data[MESA_SHADER_COMPUTE].uses_matrix_coordinates &&
       !cmd->state.cs.matrix_coordinates_initialized)
      kk_cmd_init_matrix_coordinates(cmd);
   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   /* Meta operations can restore an unbound compute stage. */
   uint32_t push_size = shader ? shader->info.push_size : 0;
   bool heap = shader && shader->info.descriptor_heap;
   desc->root_dirty |= heap != desc->descriptor_heap || push_size > desc->push_size;
   desc->descriptor_heap = heap;
   if (heap) {
      desc->root_dirty |= desc->heap_embedded_samplers[MESA_SHADER_COMPUTE] !=
                           shader->embedded_sampler_table;
      desc->heap_embedded_samplers[MESA_SHADER_COMPUTE] = shader->embedded_sampler_table;
   }
   desc->push_size = push_size;
   cmd->state.shaders[MESA_SHADER_COMPUTE] = shader;
}

static void
kk_cmd_bind_graphics_shader_selected(struct kk_cmd_buffer *cmd,
                            const mesa_shader_stage stage,
                            struct kk_shader *shader)
{
   kk_sparse_shader_bound(cmd, shader);
   if (shader && shader->info.descriptor_heap) {
      cmd->state.gfx.descriptors.root_dirty |=
         cmd->state.gfx.descriptors.heap_embedded_samplers[stage] != shader->embedded_sampler_table;
      cmd->state.gfx.descriptors.heap_embedded_samplers[stage] = shader->embedded_sampler_table;
   }
   cmd->state.shaders[stage] = shader;
   cmd->state.dirty_shaders |= BITFIELD_BIT(stage);

   /* Relevant pipeline data is only stored in vertex shaders */
   if (stage != MESA_SHADER_VERTEX && stage != MESA_SHADER_MESH)
      return;
   if (!shader) return;
   cmd->state.gfx.shader = shader;
   kk_cmd_buffer_update_conservative(cmd, shader);

   struct kk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   desc->root_dirty |= shader->info.descriptor_heap != desc->descriptor_heap || shader->info.push_size > desc->push_size;
   desc->descriptor_heap = shader->info.descriptor_heap;
   desc->push_size = shader->info.push_size;

   bool requires_dynamic_depth_stencil = shader->pipeline.gfx.ds_handle == NULL;
   if (cmd->state.gfx.is_depth_stencil_dynamic) {
      /* If we are switching from dynamic to static, we need to clean up
       * temporary state. Otherwise, leave the existing dynamic state
       * untouched.
       */
      if (!requires_dynamic_depth_stencil) {
         mtl_release(cmd->state.gfx.depth_stencil_state);
         cmd->state.gfx.depth_stencil_state = shader->pipeline.gfx.ds_handle;
      }
   } else
      cmd->state.gfx.depth_stencil_state = shader->pipeline.gfx.ds_handle;
   cmd->state.gfx.is_depth_stencil_dynamic = requires_dynamic_depth_stencil;
   cmd->state.gfx.dirty |= KK_DIRTY_VB;

   cmd->state.gfx.pipeline_sample_count = shader->info.vs.sample_count;
}

void
kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd, struct kk_shader *shader)
{
   kk_cmd_bind_compute_shader_selected(cmd, kk_sparse_select_shader(cmd, shader));
}

static void
kk_cmd_bind_graphics_shader(struct kk_cmd_buffer *cmd, mesa_shader_stage stage,
                            struct kk_shader *shader)
{
   kk_cmd_bind_graphics_shader_selected(cmd, stage, kk_sparse_select_shader(cmd, shader));
}

static void
kk_cmd_bind_shaders(struct vk_command_buffer *cmd_buffer, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct kk_cmd_buffer *cmd =
      container_of(cmd_buffer, struct kk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct kk_shader *shader = container_of(shaders[i], struct kk_shader, vk);

      if (stages[i] == MESA_SHADER_COMPUTE || stages[i] == MESA_SHADER_KERNEL)
         kk_cmd_bind_compute_shader(cmd, shader);
      else
         kk_cmd_bind_graphics_shader(cmd, stages[i], shader);
   }
}

/* Called before each draw on devices with software depth bounds. A pipeline
 * with a dynamic enable draws through its ordinary shaders while the test is
 * off and through the transaction shaders while it is on. */
void
kk_depth_bounds_route(struct kk_cmd_buffer *cmd)
{
   struct kk_shader *last = cmd->state.gfx.shader;
   if (last && last->sparse_base) last = last->sparse_base;
   if (!last || !last->bounds_route)
      return;
   bool transaction = kk_depth_bounds_emulated(kk_cmd_buffer_device(cmd)) &&
      cmd->vk.dynamic_graphics_state.ds.depth.bounds_test.enable;
   if (last->info.stage == MESA_SHADER_MESH) {
      const struct kk_shader *controlled = last->info.depth_bounds_emulation ?
         last : last->bounds_route;
      transaction |= kk_depth_bias_control_active(controlled->info.depth_bias_control,
         &cmd->vk.dynamic_graphics_state.rs);
   }
   if (last->info.depth_bounds_emulation == transaction)
      return;
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_TASK, MESA_SHADER_MESH, MESA_SHADER_VERTEX, MESA_SHADER_TESS_CTRL,
      MESA_SHADER_TESS_EVAL, MESA_SHADER_GEOMETRY, MESA_SHADER_FRAGMENT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
      struct kk_shader *shader = cmd->state.shaders[stages[i]];
      if (shader && shader->sparse_base) shader = shader->sparse_base;
      if (shader && shader->bounds_route)
         kk_cmd_bind_graphics_shader(cmd, stages[i], shader->bounds_route);
   }
}

/* DGC constructs its existing pipeline/parameter snapshot once per command.
 * Ordinary draws and dispatches select at bind and never call this helper. */
void
kk_sparse_refresh_shader(struct kk_cmd_buffer *cmd, struct kk_cmd_buffer *state,
                         mesa_shader_stage stage)
{
   struct kk_shader *shader = state->state.shaders[stage];
   struct kk_shader *selected = kk_sparse_select_shader(cmd, shader);
   kk_sparse_shader_bound(cmd, selected);
   if (selected == shader) return;
   if (stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_MESH)
      kk_cmd_bind_graphics_shader_selected(state, stage, selected);
   else kk_cmd_bind_compute_shader_selected(state, selected);
}

static VkResult
kk_shader_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   return vk_outarray_status(&out);
}

static VkResult
kk_shader_get_executable_statistics(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static VkResult
kk_shader_get_executable_internal_representations(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static void
kk_vk_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                     const VkAllocationCallbacks *pAllocator)
{
   kk_shader_destroy(vk_dev, container_of(vk_shader, struct kk_shader, vk),
                     pAllocator);
}

static const struct vk_shader_ops kk_shader_ops = {
   .destroy = kk_vk_shader_destroy,
   .serialize = kk_shader_serialize,
   .get_executable_properties = kk_shader_get_executable_properties,
   .get_executable_statistics = kk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      kk_shader_get_executable_internal_representations,
};

const struct vk_device_shader_ops kk_device_shader_ops = {
   .retain_graphics_library_sources = true,
   .graphics_library_requires_final_link = true,
   .link_rt_pipeline = kk_rt_pipeline_realize,
   .write_rt_shader_group = kk_rt_write_group,
   .cmd_set_rt_state = kk_rt_set_state,
   .cmd_set_stack_size = kk_rt_set_stack_size,
   .destroy_rt_pipeline = kk_rt_pipeline_destroy,
   .cmd_bind_rt_pipeline = kk_rt_pipeline_bind,
   .get_nir_options = kk_get_nir_options,
   .require_graphics_stage_linking = kk_interlock_link_graphics,
   .get_spirv_options = kk_get_spirv_options,
   .preprocess_nir = kk_preprocess_nir,
   .hash_state = kk_hash_graphics_state,
   .compile =
      kk_compile_shaders, /* This will only generate the MSL string we need
                             to use for actual library generation */
   .deserialize = kk_deserialize_shader,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = kk_cmd_bind_shaders,
};
