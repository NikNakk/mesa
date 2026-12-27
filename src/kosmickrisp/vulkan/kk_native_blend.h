/* SPDX-License-Identifier: MIT
 * Blending, write masks and alpha to coverage done by Metal instead of the
 * fragment shader (KK_NATIVE_BLEND, KK_NATIVE_MSAA_ALPHA). The shader and the
 * pipeline descriptor are built apart, so both ask these functions.
 */
#ifndef KK_NATIVE_BLEND_H
#define KK_NATIVE_BLEND_H

static inline uint8_t
kk_get_logical_color_att_index(const struct vk_graphics_pipeline_state *state,
                               uint8_t i);

static int
kk_native_blend_factor(VkBlendFactor factor)
{
   switch (factor) {
   case VK_BLEND_FACTOR_ZERO: return MTL_BLEND_FACTOR_ZERO;
   case VK_BLEND_FACTOR_ONE: return MTL_BLEND_FACTOR_ONE;
   case VK_BLEND_FACTOR_SRC_COLOR: return MTL_BLEND_FACTOR_SOURCE_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR;
   case VK_BLEND_FACTOR_DST_COLOR: return MTL_BLEND_FACTOR_DESTINATION_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: return MTL_BLEND_FACTOR_ONE_MINUS_DESTINATION_COLOR;
   case VK_BLEND_FACTOR_SRC_ALPHA: return MTL_BLEND_FACTOR_SOURCE_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA;
   case VK_BLEND_FACTOR_DST_ALPHA: return MTL_BLEND_FACTOR_DESTINATION_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return MTL_BLEND_FACTOR_ONE_MINUS_DESTINATION_ALPHA;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return MTL_BLEND_FACTOR_SOURCE_ALPHA_SATURATED;
   default: return -1; /* Constant and dual-source factors. */
   }
}

/* The reason a pipeline keeps blending in the shader, or NULL. */
static const char *
kk_native_blend_reject(const struct kk_physical_device *pdev,
                       const struct vk_graphics_pipeline_state *state)
{
   if (!debug_get_bool_option("KK_NATIVE_BLEND", false))
      return "off";
   if (!state || !state->cb || !state->rp)
      return "no colour state";
   if (state->cb->logic_op_enable)
      return "logic op";
   if (state->rp->custom_resolve)
      return "custom resolve"; /* May run as a tile kernel. */
   /* The runtime also marks CB_BLEND_ADVANCED dynamic while its feature is off.
    * This driver never lets an application make it dynamic. */
   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_LOGIC_OP_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_LOGIC_OP) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_ENABLES) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP))
      return "dynamic blend state";
   /* Emulated depth bounds and coarse shading process outputs themselves.
    * Where Metal has the test, it leaves blending alone. Zink makes the enable
    * dynamic in every pipeline. */
   if (!kk_depth_bounds_native(pdev) &&
       ((state->ds && state->ds->depth.bounds_test.enable) ||
        BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE)))
      return "depth bounds";
   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_FSR) ||
       (state->pipeline_flags &
        VK_PIPELINE_CREATE_2_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR) ||
       (state->fsr && (state->fsr->fragment_size.width > 1 ||
                       state->fsr->fragment_size.height > 1 ||
                       state->fsr->combiner_ops[0] !=
                          VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR)))
      return "shading rate";
   for (unsigned i = 0; i < state->rp->color_attachment_count; ++i) {
      const enum pipe_format format =
         vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      if (format == PIPE_FORMAT_NONE ||
          kk_get_logical_color_att_index(state, i) >= MAX_DRAW_BUFFERS)
         continue;
      const struct kk_va_format *va = kk_get_va_format(format);
      if (!va || !va->is_native || format == PIPE_FORMAT_A8_UNORM)
         return "format";
      const struct vk_color_blend_attachment_state *att = &state->cb->attachments[i];
      if (!att->blend_enable)
         continue;
      if (!va->blend)
         return "format cannot blend";
      if (att->color_blend_op > VK_BLEND_OP_MAX || att->alpha_blend_op > VK_BLEND_OP_MAX)
         return "advanced blend";
      if (kk_native_blend_factor(att->src_color_blend_factor) < 0 ||
          kk_native_blend_factor(att->dst_color_blend_factor) < 0 ||
          kk_native_blend_factor(att->src_alpha_blend_factor) < 0 ||
          kk_native_blend_factor(att->dst_alpha_blend_factor) < 0)
         return "constant or dual-source factor";
   }
   return NULL;
}

static inline bool
kk_native_blend_supported(const struct kk_physical_device *pdev,
                          const struct vk_graphics_pipeline_state *state)
{
   return !kk_native_blend_reject(pdev, state);
}

/* Metal takes the coverage from the first output, so that needs a target. */
static bool
kk_native_multisample_alpha(const struct kk_physical_device *pdev,
                            const struct vk_graphics_pipeline_state *state,
                            uint64_t outputs_written)
{
   return debug_get_bool_option("KK_NATIVE_MSAA_ALPHA", false) &&
          kk_native_blend_supported(pdev, state) && state->ms &&
          state->ms->rasterization_samples > 1 &&
          (state->ms->alpha_to_coverage_enable || state->ms->alpha_to_one_enable) &&
          (outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA0)) &&
          state->rp->color_attachment_count &&
          state->rp->color_attachment_formats[0] != VK_FORMAT_UNDEFINED &&
          kk_get_logical_color_att_index(state, 0) == 0 &&
          !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) &&
          !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) &&
          !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE);
}

/* nir_lower_blend also drops the second source, which Metal would refuse. */
static bool
kk_discard_second_source(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       !nir_intrinsic_io_semantics(intr).dual_source_blend_index)
      return false;
   nir_instr_remove(&intr->instr);
   return true;
}

/* The descriptor half: the shader left these to Metal. */
static void
kk_gather_native_blend(const struct kk_physical_device *pdev,
                       struct kk_shader_info *info,
                       const struct vk_graphics_pipeline_state *state,
                       const struct kk_shader *fs)
{
   const char *reject = fs->interlock ? "pixel interlock" :
      kk_native_blend_reject(pdev, state);
   if (!reject) {
      info->vs.native_blend = true;
      const uint8_t enables =
         BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES) ?
            0xff : state->cb->color_write_enables;
      for (unsigned i = 0; i < state->rp->color_attachment_count; ++i) {
         const uint8_t slot = kk_get_logical_color_att_index(state, i);
         if (slot >= MAX_DRAW_BUFFERS ||
             state->rp->color_attachment_formats[i] == VK_FORMAT_UNDEFINED)
            continue;
         const struct vk_color_blend_attachment_state *att = &state->cb->attachments[i];
         struct mtl_color_blend_state *blend = &info->vs.blend[slot];
         /* Dynamic masks are 0xf here and narrow this in a variant. */
         blend->write_mask = enables & BITFIELD_BIT(i) ? att->write_mask & 0xf : 0;
         blend->enabled = att->blend_enable;
         if (att->blend_enable) {
            blend->rgb_operation = att->color_blend_op;
            blend->alpha_operation = att->alpha_blend_op;
            blend->source_rgb = kk_native_blend_factor(att->src_color_blend_factor);
            blend->destination_rgb = kk_native_blend_factor(att->dst_color_blend_factor);
            blend->source_alpha = kk_native_blend_factor(att->src_alpha_blend_factor);
            blend->destination_alpha = kk_native_blend_factor(att->dst_alpha_blend_factor);
         }
      }
      if (kk_native_multisample_alpha(pdev, state, fs->info.outputs_written)) {
         info->vs.alpha_to_coverage = state->ms->alpha_to_coverage_enable;
         info->vs.alpha_to_one = state->ms->alpha_to_one_enable;
      }
   }
   if (debug_get_bool_option("KK_NATIVE_BLEND_LOG", false)) {
      bool blends = false;
      for (unsigned i = 0; state->cb && state->rp && i < state->rp->color_attachment_count; ++i)
         blends |= state->cb->attachments[i].blend_enable;
      mesa_logi("kk-native-blend: %s blending %d coverage %d/%d samples %u",
                reject ? reject : "native", blends, info->vs.alpha_to_coverage,
                state->ms ? state->ms->alpha_to_coverage_enable : 0,
                state->ms ? state->ms->rasterization_samples : 1);
   }
}

static void
kk_configure_native_blend(const struct kk_shader_info *info,
                          mtl_render_pipeline_descriptor *descriptor)
{
   if (!info->vs.native_blend)
      return;
   for (unsigned i = 0; i < MAX_DRAW_BUFFERS; ++i)
      if (info->vs.rt_formats[i] != MTL_PIXEL_FORMAT_INVALID)
         mtl_render_pipeline_descriptor_set_color_attachment_blend(
            descriptor, i, &info->vs.blend[i]);
   if (info->vs.alpha_to_coverage || info->vs.alpha_to_one)
      mtl_render_pipeline_descriptor_set_multisample_alpha(
         descriptor, info->vs.alpha_to_coverage, info->vs.alpha_to_one);
}

#endif
