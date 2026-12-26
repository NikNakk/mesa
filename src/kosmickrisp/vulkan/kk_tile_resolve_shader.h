/* SPDX-License-Identifier: MIT
 * Included by kk_shader.c after the MSL compile helpers.
 *
 * tile_resolve: a custom-resolve fragment shader that reads only colour input
 * attachments also compiles to a tile kernel. It reads the samples from the
 * imageblock and writes the resolve images, so that the resolve runs inside
 * the render pass that drew them. */

struct kk_tile_lower_state {
   bool ok;
   bool reads;
};

static bool
kk_tile_lower_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct kk_tile_lower_state *st = data;

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      const uint32_t marker =
         (tex->backend_flags & KK_TILE_SLOT_MASK) >> KK_TILE_SLOT_SHIFT;
      if (!marker)
         return false;
      if (marker - 1 >= KK_MAX_RTS || tex->def.bit_size != 32 || tex->is_sparse ||
          (tex->op != nir_texop_txf_ms && tex->op != nir_texop_txf)) {
         st->ok = false;
         return false;
      }
      b->cursor = nir_before_instr(instr);
      int si = nir_tex_instr_src_index(tex, nir_tex_src_ms_index);
      nir_def *sample = si >= 0 ? tex->src[si].src.ssa : nir_imm_int(b, 0);
      nir_def *v = nir_load_imageblock_sample_kk(b, sample, .base = marker - 1,
                                                 .dest_type = tex->dest_type);
      nir_def_replace(&tex->def, nir_trim_vector(b, v, tex->def.num_components));
      st->reads = true;
      return true;
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_pipeline_statistics_enabled_kk:
      /* Tile kernels do not run while a statistics query is active. */
      b->cursor = nir_before_instr(instr);
      nir_def_replace(&intr->def, nir_imm_false(b));
      return true;
   case nir_intrinsic_store_output:
      if (nir_intrinsic_io_semantics(intr).location < FRAG_RESULT_DATA0)
         st->ok = false;
      return false;
   case nir_intrinsic_load_output:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_from_id:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy_fine:
      st->ok = false;
      return false;
   default:
      return false;
   }
}

static void
kk_compile_tile_variant(struct kk_device *dev, struct kk_shader *shader,
                        const nir_shader *nir,
                        const struct vk_graphics_pipeline_state *state)
{
   struct nir_to_msl_options msl = {
      .tile_function = true,
      .tile_outputs_offset =
         offsetof(struct kk_root_descriptor_table, custom_resolve_outputs),
   };
   for (uint32_t i = 0; i < state->rp->color_attachment_count; ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      enum pipe_format format =
         vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      if (logical_index == MESA_VK_ATTACHMENT_UNUSED || format == PIPE_FORMAT_NONE)
         continue;
      /* Input slots, outputs and resolve images use the attachment index. */
      if (logical_index != i || !kk_get_va_format(format)->is_native) {
         kk_tile_reject("shader: attachment %u is %u, format %s", i, logical_index,
                        util_format_name(format));
         return;
      }
      msl.tile_rt_kind[i] = util_format_is_pure_uint(format) ? 2 :
                            util_format_is_pure_sint(format) ? 3 : 1;
   }

   nir_shader *tile = nir_shader_clone(NULL, nir);
   struct kk_tile_lower_state st = {.ok = true};
   nir_shader_instructions_pass(tile, kk_tile_lower_instr,
                                nir_metadata_control_flow, &st);
   if (!st.ok || !st.reads || tile->info.fs.uses_discard) {
      kk_tile_reject("shader: ok %d reads %d discard %d", st.ok, st.reads,
                     tile->info.fs.uses_discard);
      ralloc_free(tile);
      return;
   }
   NIR_PASS(_, tile, nir_opt_constant_folding);
   NIR_PASS(_, tile, nir_opt_dead_cf);
   NIR_PASS(_, tile, nir_opt_dce);
   nir_shader_gather_info(tile, nir_shader_get_entrypoint(tile));

   const struct kk_compile_options options = {.msl_custom = &msl};
   struct msl_compile_data *data = &shader->tile_msl;
   kk_compile_msl_options(dev, tile, state, data, &options, NULL, NULL);
   /* Sampler emulation is the only function constant of a tile pipeline. */
   if (data->uses_atomic64_locks || data->uses_pipeline_statistics) {
      kk_tile_reject("shader: locks %d statistics %d", data->uses_atomic64_locks,
                     data->uses_pipeline_statistics);
      ralloc_free(data->code);
      ralloc_free(data->entrypoint_name);
      memset(data, 0, sizeof(*data));
      return;
   }
   shader->info.has_tile = true;
}

mtl_render_pipeline_state *
kk_shader_get_tile_pipeline(struct kk_device *dev, struct kk_shader *vs,
                            uint32_t samples)
{
   static simple_mtx_t lock = SIMPLE_MTX_INITIALIZER;
   const uint32_t index = util_logbase2(MAX2(samples, 1));
   if (!vs || !vs->info.has_tile || !vs->tile_msl.code ||
       (vs->info.stage != MESA_SHADER_VERTEX && vs->info.stage != MESA_SHADER_MESH) ||
       index >= ARRAY_SIZE(vs->pipeline.gfx.tile))
      return NULL;

   /* As the fragment shader's own pipeline selects it. */
   const uint32_t emulation = vs->tile_msl.uses_sampler_emulation &
      ((vs->info.descriptor_heap ? KK_SAMPLER_EMULATION_ALL
                                 : kk_sampler_emulation_active(dev)) |
       (vs->tile_msl.requires_sampler_emulation ? KK_SAMPLER_EMULATION_GENERIC : 0));

   simple_mtx_lock(&lock);
   mtl_render_pipeline_state *pipeline = vs->pipeline.gfx.tile[index][emulation];
   if (!pipeline) {
      mtl_library *library = mtl_new_library(
         dev->mtl_compiler_handle, vs->tile_msl.code,
         kk_msl_language_version(&vs->tile_msl,
                                 kk_device_physical(dev)->info.msl_version),
         MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
      if (library) {
         mtl_function_descriptor *function = mtl_new_library_function_descriptor(
            library, vs->tile_msl.entrypoint_name);
         if (function && vs->tile_msl.uses_sampler_emulation) {
            mtl_function_descriptor *specialized =
               mtl_specialize_sampler_emulation(function, emulation);
            mtl_release(function);
            function = specialized;
         }
         pipeline = mtl_new_tile_render_pipeline(
            dev->mtl_compiler_handle, function, samples,
            vs->info.vs.rt_formats, MAX_DRAW_BUFFERS);
         mtl_release(function);
         mtl_release(library);
      }
      if (!pipeline)
         vs->info.has_tile = false; /* Do not retry on every draw. */
      vs->pipeline.gfx.tile[index][emulation] = pipeline;
   }
   simple_mtx_unlock(&lock);
   return pipeline;
}
