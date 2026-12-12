/*
 * Copyright © 2025 LunarG, Inc
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "vulkan/vulkan_core.h"

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_fdm.h"
#include "kk_perf.h"
#include "kk_shader.h"
#include "kk_async_compute.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "vk_common_entrypoints.h"

static bool
kk_flush_compute_state(struct kk_cmd_buffer *cmd)
{
   /* Same disabled-tracking branch as KK_PERF_ENCODER_SCOPE. Attribute actual
    * dispatch attempts, rather than declaring every bind to be shader use. */
   struct kk_perf_encoder_scope state
      __attribute__((cleanup(kk_perf_encoder_scope_cleanup))) = {
         .perf = kk_cmd_buffer_device(cmd)->perf,
      };
   if (unlikely(state.perf != NULL)) {
      kk_perf_encoder_scope_begin(&state, KK_PERF_ENCODER_STATE);
      kk_async_compute_dispatch(cmd->state.shaders[MESA_SHADER_COMPUTE]);
   }
   mtl_compute_encoder *encoder = cs_get_compute_for_dispatch(cmd);

   // Fill Metal argument buffer with descriptor set addresses
   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;

   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);
   if (desc->root_dirty)
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

   if (desc->root.addr)
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);

   struct kk_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   mtl_compute_pipeline_state *pipeline = kk_cmd_sampler_compute_pipeline(
      cmd, shader, shader->pipeline.cs);
   if (!pipeline) return false;
   if (cmd->state.cs.bound_pipeline != pipeline ||
       (cmd->state.dirty_shaders & BITFIELD_BIT(MESA_SHADER_COMPUTE))) {
      mtl_compute_set_pipeline_state(encoder, pipeline);
      cmd->state.cs.bound_pipeline = pipeline;
   }
   cmd->state.dirty_shaders &= ~BITFIELD_BIT(MESA_SHADER_COMPUTE);
   return true;
}

static void
kk_count_compute_invocations(struct kk_cmd_buffer *cmd, uint64_t indirect,
                             struct mtl_size groups, struct mtl_size local)
{
   if (!cmd->state.compute_statistic)
      return;

   libkk_count_compute(cmd, kk_grid_1d(1), false,
                       cmd->state.compute_statistic, indirect,
                       groups.x, groups.y, groups.z, local.x, local.y, local.z);
}

static void
kk_predicate_compute(struct kk_cmd_buffer *cmd, uint64_t indirect_addr_out,
                     uint64_t indirect_addr_in)
{
   uint64_t cond_addr = cmd->state.cond_render.address;

   /* TODO_KOSMICKRISP: This can be accomplished more efficiently using device
    * generated commands, constructing an indirect command buffer on the GPU
    * which only contains the commands to run if the condition is true. For the
    * time being, we apply predicates by zeroing out disabled indirect data */
   struct kk_grid grid = kk_grid_1d(1u);
   if (cmd->state.cond_render.inverted) {
      libkk_predicate_indirect_eq_zero(cmd, grid, false, indirect_addr_out,
                                       indirect_addr_in, cond_addr, 3u, 3u);
   } else {
      libkk_predicate_indirect_neq_zero(cmd, grid, false, indirect_addr_out,
                                        indirect_addr_in, cond_addr, 3u, 3u);
   }

   /* Make indirect count visible. */
   mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                   uint32_t baseGroupY, uint32_t baseGroupZ,
                   uint32_t groupCountX, uint32_t groupCountY,
                   uint32_t groupCountZ)
{
   /* Metal validation dislikes empty disptaches */
   if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_ENCODER_DRAW, draw);
   if (vk_command_buffer_has_error(&cmd->vk)) return;

   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   desc->root_dirty |= desc->root.cs.base_group[0] != baseGroupX;
   desc->root_dirty |= desc->root.cs.base_group[1] != baseGroupY;
   desc->root_dirty |= desc->root.cs.base_group[2] != baseGroupZ;
   desc->root.cs.base_group[0] = baseGroupX;
   desc->root.cs.base_group[1] = baseGroupY;
   desc->root.cs.base_group[2] = baseGroupZ;

   struct kk_shader *cs = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct mtl_size local_size = cs->info.cs.local_size;

   const uint32_t groups[3] = {groupCountX, groupCountY, groupCountZ};
   uint64_t compact = 0;
   if (!cmd->state.cond_render.enabled && !baseGroupX && !baseGroupY && !baseGroupZ)
      compact = kk_implicit_compact_dispatch(cmd, cs, &groupCountX, &groupCountY, groupCountZ);
   desc->root_dirty |= desc->root.cs.compact_params != compact;
   desc->root.cs.compact_params = compact;
   if (compact && memcmp(desc->root.cs.compact_groups, groups, sizeof(groups))) {
      memcpy(desc->root.cs.compact_groups, groups, sizeof(groups));
      desc->root_dirty = true;
   }

   mtl_compute_encoder *encoder = cs_get_compute_for_dispatch(cmd);
   if (cmd->state.cond_render.enabled) {
      /* Convert to indirect for predication */
      VkDispatchIndirectCommand indirect = {
         .x = groupCountX,
         .y = groupCountY,
         .z = groupCountZ,
      };
      struct kk_ptr patched =
         kk_pool_upload(cmd, &indirect, sizeof(indirect), 4u);
      if (unlikely(patched.gpu == 0)) {
         return;
      }

      kk_predicate_compute(cmd, patched.gpu, patched.gpu);
      kk_count_compute_invocations(cmd, patched.gpu, (struct mtl_size){0}, local_size);

      /* Flush compute state after predication dispatch */
      if (!kk_flush_compute_state(cmd)) return;
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, patched.gpu,
                                                     local_size);
   } else {
      kk_count_compute_invocations(cmd, 0,
         (struct mtl_size){groupCountX, groupCountY, groupCountZ}, local_size);
      struct mtl_size groups = {groupCountX, groupCountY, groupCountZ};

      if (!kk_flush_compute_state(cmd)) return;
      mtl_dispatch_threadgroups(encoder, groups, local_size);
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDispatchIndirect2KHR(VkCommandBuffer commandBuffer,
                           const VkDispatchIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_ENCODER_DRAW, draw);
   if (vk_command_buffer_has_error(&cmd->vk)) return;

   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   desc->root_dirty |= desc->root.cs.base_group[0] != 0;
   desc->root_dirty |= desc->root.cs.base_group[1] != 0;
   desc->root_dirty |= desc->root.cs.base_group[2] != 0;
   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;
   desc->root_dirty |= desc->root.cs.compact_params != 0;
   desc->root.cs.compact_params = 0;

   struct kk_shader *cs = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct mtl_size local_size = cs->info.cs.local_size;

   mtl_compute_encoder *encoder = cs_get_compute_for_dispatch(cmd);
   if (cmd->state.cond_render.enabled) {
      struct kk_ptr patched =
         kk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 4u);
      if (unlikely(patched.gpu == 0)) {
         return;
      }

      kk_predicate_compute(cmd, patched.gpu, pInfo->addressRange.address);
      kk_count_compute_invocations(cmd, patched.gpu, (struct mtl_size){0}, local_size);

      /* Flush compute state after predication dispatch */
      if (!kk_flush_compute_state(cmd)) return;
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, patched.gpu,
                                                     local_size);
   } else {
      kk_count_compute_invocations(cmd, pInfo->addressRange.address,
                                    (struct mtl_size){0}, local_size);
      if (!kk_flush_compute_state(cmd)) return;
      mtl_dispatch_threadgroups_with_indirect_buffer(
         encoder, pInfo->addressRange.address, local_size);
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}
