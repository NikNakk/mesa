/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_buffer.h"
#include "kk_fdm.h"
#include "kk_debug.h"
#include "kk_msrtss_state.h"
#include "kk_dispatch_cmd.h"
#include "kk_perf.h"
#include "kk_render_pass_cache.h"
#include "kk_scene.h"
#include "kosmickrisp-rt-commands.h"
#include "kk_depth_stencil_state.h"
#include "kk_interlock_submit.h"
#include "kk_interlock_heap.h"
#include "kk_interlock_draw.h"
#include "util/half_float.h"
#include "kk-writable-msaa.h"
#include "kk_sparse.h"
#include "kk_dgc.h"
#include "kk_temporal.h"

#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_descriptor_set_layout.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_image_view.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_command_buffer.h"
#include "kosmickrisp/bridge/mtl_device.h"
#include "kosmickrisp/bridge/mtl_encoder.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_cmd_queue.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_device.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"

static void
kk_descriptor_state_fini(struct kk_cmd_buffer *cmd,
                         struct kk_descriptor_state *desc)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   for (unsigned i = 0; i < KK_MAX_SETS; i++) {
      vk_free(&pool->vk.alloc, desc->push[i]);
      desc->push[i] = NULL;
   }
}

static void
kk_cmd_release_resources(struct kk_device *dev, struct kk_cmd_buffer *cmd)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   kk_render_pass_cache_reset(cmd);

   /* Internal views must go before their command-owned backing images. */
   vk_meta_object_list_reset(&dev->vk, &cmd->vk.meta_objects);
   util_dynarray_foreach(&cmd->msrtss_images, struct kk_msrtss_image, image) {
      kk_DestroyImage(kk_device_to_handle(dev), image->image, NULL);
      kk_FreeMemory(kk_device_to_handle(dev), image->memory, NULL);
   }
   util_dynarray_clear(&cmd->msrtss_images);
   kk_dgc_release_commands(cmd);
   kk_interlock_segments_finish(cmd);
   kk_interlock_heap_finish(cmd);
   if (cmd->depth_stencil_records)
      kk_cmd_depth_stencil_finish(cmd);
   kk_cmd_release_dynamic_ds_state(cmd);
   kk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   kk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);
   if (cmd->state.rt) {
      kk_descriptor_state_fini(cmd, &cmd->state.rt->descriptors);
      kk_rt_command_finish(cmd);
   }

   kk_cmd_pool_free_bo_list(pool, &cmd->uploader.bos);

   /* Release all BOs used as descriptor buffers for submissions */
   util_dynarray_foreach(&cmd->large_bos, struct kk_bo *, bo) {
      kk_destroy_bo(dev, *bo);
   }
   util_dynarray_clear(&cmd->large_bos);
   kk_fdm_cmd_release(cmd);
   /* Native parts retire with their allocator in kk_release_command_allocators. */
   cmd->mesh_batches_in_part = cmd->mesh_draws_in_part = 0;
   util_dynarray_clear(&cmd->post_render_writes);
   util_dynarray_clear(&cmd->ts_resolves);
   util_dynarray_clear(&cmd->ts_stage_map);
   cmd->ts_compute_sampled = false;
   cmd->ts_writes = 0;
   cmd->encoders_in_part = 0;
   util_dynarray_foreach(&cmd->submit_drawables, void *, drawable)
      mtl_release(*drawable);
   util_dynarray_clear(&cmd->submit_drawables);
   cmd->zero_image_upload = VK_NULL_HANDLE;
   kk_temporal_cmd_reset(cmd);
}

/* Also used by a submit-owned suffix: its Vulkan state is already pending.
 * Finalize the real native span after the last encoder, for both callers. */
void
kk_cmd_buffer_end_native_recording(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (!cmd->metal.cmd_buf)
      return;

   /* Add a barrier for all dependency chain stages for which we haven't seen
    * actual work because we can only track within the command buffer. */
   enum mtl_stages chained_stages_after = 0u;
   for (uint i = 0u; i < ARRAY_SIZE(cmd->barrier.chained_stages); i++) {
      if (!cmd->barrier.chained_stages[i])
         continue;

      chained_stages_after |= cmd->barrier.chained_stages[i];
   }

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   /* An encoder after a suspended pass would break its chain. A queue wait
    * orders everything that follows the chain behind all earlier work, so
    * nothing has to carry these stages past it. */
   const bool chain_orders_rest = cmd->stitch.ends_suspended ||
      (cmd->stitch.head_parts && cmd->stitch.encoders == cmd->stitch.head_encoders);
   if ((chained_stages_after & enabled_stages) != 0u && !chain_orders_rest) {
      if (cmd->metal.compute != NULL) {
         KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, cmd->metal.compute, chained_stages_after,
                                  enabled_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      } else if (cmd->metal.render != NULL) {
         KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, cmd->metal.render, chained_stages_after,
                                  enabled_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      } else {
         /* Start a new compute encoder which will flush the pending barrier. */
         cmd->barrier.pending.after = chained_stages_after;
         cmd->barrier.pending.before = enabled_stages;
         cs_get_compute(cmd);
      }
   }

   cs_end_unordered(cmd);
   mtl_end_command_buffer(cmd->metal.cmd_buf);
   cmd->native_submit.buffers = &cmd->metal.cmd_buf;
   cmd->native_submit.count = 1;
   if (util_dynarray_num_elements(&cmd->mesh_command_buffers,
                                  mtl_command_buffer *) > 0) {
      /* Retain an initialized final slot in the allocation, while leaving the
       * vector's logical size as preceding parts only. Interlock continuations
       * and retirement still own metal.cmd_buf separately. No later recording
       * can grow/recycle this allocation before Vulkan reset. */
      util_dynarray_append(&cmd->mesh_command_buffers, cmd->metal.cmd_buf);
      cmd->native_submit.buffers = util_dynarray_begin(&cmd->mesh_command_buffers);
      cmd->native_submit.count = util_dynarray_num_elements(
         &cmd->mesh_command_buffers, mtl_command_buffer *);
      (void)util_dynarray_pop(&cmd->mesh_command_buffers, mtl_command_buffer *);
   }
}

/* Ending recording preserves the allocator backing executable commands. */
static void
end_recording(struct kk_cmd_buffer *cmd)
{
   if (cmd->vk.state == MESA_VK_COMMAND_BUFFER_STATE_RECORDING)
      kk_cmd_buffer_end_native_recording(cmd);
}

static void
kk_release_command_allocators(struct kk_cmd_buffer *cmd)
{
   kk_scene_reset(cmd);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   /* Native buffers must return their recorded storage before reset
    * makes the allocator heaps reusable. Do not cache recorded buffers
    * across that boundary with an outstanding native storage reference. */
   if (cmd->metal.cmd_buf) {
      mtl_release(cmd->metal.cmd_buf);
      cmd->metal.cmd_buf = NULL;
   }
   util_dynarray_foreach(&cmd->mesh_command_buffers, mtl_command_buffer *, part)
      mtl_release(*part);
   util_dynarray_clear(&cmd->mesh_command_buffers);

   /* Reset/destroy may discard the recording only after it is no longer
    * pending. Each allocator belongs exclusively to this Vulkan command
    * buffer, including every native part of a split mesh recording. */
   if (cmd->metal.allocator) {
      mtl_command_allocator_reset(cmd->metal.allocator);
      kk_cmd_pool_return_allocator(pool, cmd->metal.allocator);
      cmd->metal.allocator = NULL;
   }
   util_dynarray_foreach(&cmd->mesh_allocators, mtl_command_allocator *, allocator) {
      mtl_command_allocator_reset(*allocator);
      kk_cmd_pool_return_allocator(pool, *allocator);
   }
   util_dynarray_clear(&cmd->mesh_allocators);
}

static void
kk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   if (cmd->drawable)
      mtl_release(cmd->drawable);

   /* Ensure closed command buffer for safe returns to pool */
   end_recording(cmd);
   kk_release_command_allocators(cmd);

   mtl_release(cmd->argument_table);
   mtl_release(cmd->mesh_table);

   vk_command_buffer_finish(&cmd->vk);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   kk_cmd_release_resources(dev, cmd);
   kk_render_pass_cache_finish(cmd);
   util_dynarray_fini(&cmd->large_bos);
   util_dynarray_fini(&cmd->fdm_params);
   util_dynarray_fini(&cmd->dgc_commands);
   util_dynarray_fini(&cmd->mesh_command_buffers);
   util_dynarray_fini(&cmd->mesh_allocators);
   util_dynarray_fini(&cmd->post_render_writes);
   util_dynarray_fini(&cmd->msrtss_images);
   util_dynarray_fini(&cmd->ts_resolves);
   util_dynarray_fini(&cmd->ts_stage_map);
   util_dynarray_fini(&cmd->submit_drawables);
   util_dynarray_fini(&cmd->temporal_records);

   vk_free(&pool->vk.alloc, cmd);
}

mtl_argument_table *
kk_new_command_argument_table(struct kk_device *dev)
{
   mtl_argument_table *table;
      mtl_argument_table_descriptor *desc = mtl_new_argument_table_descriptor();
      /* Root at 0, samplers at 1 and per draw data at 2 */
      mtl_set_max_buffer_binding_count(desc,
         kk_argument_table_buffer_count((struct kk_argument_table_usage){
            .interlock_guard = dev->interlock_guard != NULL,
            .poly_layer_replay = dev->poly_layer_argument,
         }));
      table = mtl_new_argument_table(dev->mtl_handle, desc);
      if (dev->poly_layer_argument)
         mtl_set_address(table, 0, KK_ARGUMENT_POLY_LAYER_REPLAY);
      mtl_set_address(table, dev->samplers.table.bo->gpu, KK_ARGUMENT_SAMPLERS);
      if (dev->interlock_guard)
         mtl_set_address(table, dev->interlock_guard->gpu, KK_ARGUMENT_INTERLOCK_GUARD);
      mtl_release(desc);
   return table;
}

static VkResult
kk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct kk_cmd_pool *pool = container_of(vk_pool, struct kk_cmd_pool, vk);
   struct kk_device *dev = kk_cmd_pool_device(pool);
   struct kk_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->vk.alloc, sizeof(*cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_command_buffer_init_with_params(
      &cmd->vk, &(struct vk_command_buffer_init_params){
                   .pool = &pool->vk,
                   .ops = &kk_cmd_buffer_ops,
                   .level = level,
                   .needs_cmd_queue = true,
                });
   if (result != VK_SUCCESS)
      goto alloc_fail;

   cmd->msrtss_images = UTIL_DYNARRAY_INIT;
   cmd->ts_resolves = UTIL_DYNARRAY_INIT;
   cmd->ts_stage_map = UTIL_DYNARRAY_INIT;
   cmd->submit_drawables = UTIL_DYNARRAY_INIT;
   cmd->temporal_records = UTIL_DYNARRAY_INIT;
   cmd->mesh_command_buffers = UTIL_DYNARRAY_INIT;
   cmd->mesh_allocators = UTIL_DYNARRAY_INIT;
   cmd->post_render_writes = UTIL_DYNARRAY_INIT;

   cmd->argument_table = kk_new_command_argument_table(dev);

   cmd->large_bos = UTIL_DYNARRAY_INIT;
   cmd->fdm_params = UTIL_DYNARRAY_INIT;
   cmd->dgc_commands = UTIL_DYNARRAY_INIT;

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   list_inithead(&cmd->uploader.bos);

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;

alloc_fail:
   vk_free(&pool->vk.alloc, cmd);
   return result;
}

static void
kk_reset_cmd_buffer_internal(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Ensure closed command buffer so we can start it again */
   end_recording(cmd);
   cmd->diag_passes_len = 0;
   cmd->diag_encoders = 0;
   cmd->diag_passes[0] = 0;
   kk_release_command_allocators(cmd);
   kk_cmd_release_resources(dev, cmd);

   cmd->uploader.bo = NULL;
   cmd->uploader.offset = 0;

   memset(&cmd->state, 0, sizeof(cmd->state));
   cmd->uses_heap = false;
   /* Snapshot fields are read only while a saved scope is suspended. */
   cmd->whole_pass.suspended = false;
   memset(&cmd->stitch, 0, sizeof(cmd->stitch));
   cmd->no_stitch = false;
   cmd->chain_recorded = cmd->chain_head = cmd->chain_tail = false;
   cmd->deferred_render_chain = false;
   cmd->uses_indirect_mesh = false;
   cmd->mesh_pass = NULL;
   cmd->mesh_prepared_grid = NULL;
   cmd->mesh_prepared_draw = 0;
   cmd->uses_occlusion_queries = false;
   cmd->encoder_occlusion = false;
   cmd->closed_render_stages = 0u;
   cmd->transient_candidate = false;
   cmd->transient_preflight_done = false;
   cmd->transient_safe = false;

   cmd->barrier.pending.after = 0u;
   cmd->barrier.pending.before = 0u;
   memset(cmd->barrier.chained_stages, 0, sizeof(cmd->barrier.chained_stages));
   memset(cmd->barrier.needs_consumer_barrier, 0,
          sizeof(cmd->barrier.needs_consumer_barrier));
}

static void
kk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    UNUSED VkCommandBufferResetFlags flags)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);

   /* Retirement already resets each replay buffer before returning it. */
   if (flags == 0 &&
       cmd->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL)
      return;

   kk_reset_cmd_buffer_internal(cmd);
   vk_command_buffer_reset(&cmd->vk);
   cmd->submitted = false;
   cmd->one_time_submit = false;
   cmd->scene_native_tail = false;
   cmd->enqueue_commands = false;
}

const struct vk_command_buffer_ops kk_cmd_buffer_ops = {
   .create = kk_create_cmd_buffer,
   .reset = kk_reset_cmd_buffer,
   .destroy = kk_destroy_cmd_buffer,
};

static bool
kk_cmd_view_memoryless(VkImageView handle)
{
   if (handle == VK_NULL_HANDLE)
      return false;
   VK_FROM_HANDLE(kk_image_view, view, handle);
   const struct kk_image *image =
      container_of(view->vk.image, struct kk_image, vk);
   return image->planes[0].memoryless;
}

static bool
kk_cmd_attachment_memoryless(const VkRenderingAttachmentInfo *attachment)
{
   return attachment &&
      (kk_cmd_view_memoryless(attachment->imageView) ||
       (attachment->resolveMode != VK_RESOLVE_MODE_NONE &&
        kk_cmd_view_memoryless(attachment->resolveImageView)));
}

/* Suspended and resumed passes normally wait for submission, which records
 * their command buffers as one. stitch_passes encodes them when recording ends
 * and lets Metal join the passes, except where a pass finishes in the command
 * buffer that suspends it: nothing says so when its encoder starts. */
void
kk_cmd_record_render_chain(struct kk_cmd_buffer *cmd, VkRenderingFlags flags)
{
   const bool resumes = flags & VK_RENDERING_RESUMING_BIT;
   const bool suspends = flags & VK_RENDERING_SUSPENDING_BIT;
   if (resumes || suspends)
      cmd->deferred_render_chain |= !KK_EXPERIMENTAL(STITCH_PASSES) ||
         cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
         (cmd->chain_tail && !suspends);
   if (!cmd->chain_recorded)
      cmd->chain_head = resumes;
   cmd->chain_recorded = true;
   cmd->chain_tail = suspends;
}

/* Record only actual tile-storage candidates. An allocation elsewhere on the
 * device must not force a command-list scan for ordinary attachments. */
void
kk_cmd_record_rendering_attachments(struct kk_cmd_buffer *cmd,
                                    const VkRenderingInfo *info)
{
   if (cmd->transient_candidate)
      return;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   /* Implicit MSAA backing is allocated during replay. Classify the actual
    * request now, before that first lazy allocation exists. */
   if (dev->vk.enabled_features.multisampledRenderToSingleSampled &&
       kk_msrtss_samples(info) != VK_SAMPLE_COUNT_1_BIT) {
      cmd->transient_candidate = true;
      return;
   }
   if (!p_atomic_read(&dev->live_lazy_allocations))
      return;
   for (uint32_t i = 0; i < info->colorAttachmentCount; i++) {
      if (kk_cmd_attachment_memoryless(&info->pColorAttachments[i])) {
         cmd->transient_candidate = true;
         return;
      }
   }
   cmd->transient_candidate =
      kk_cmd_attachment_memoryless(info->pDepthAttachment) ||
      kk_cmd_attachment_memoryless(info->pStencilAttachment);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   /* Implicit reset must discard old native storage before acquiring the
    * next recording, as explicit reset and destruction already do. */
   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   /* Initialize derived values once per Vulkan recording, including defaults. */
   kk_cmd_buffer_dirty_all_gfx(cmd);

   cmd->uses_occlusion_queries =
      cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
      pBeginInfo->pInheritanceInfo &&
      pBeginInfo->pInheritanceInfo->occlusionQueryEnable;
   cmd->transient_safe = false;
   cmd->transient_candidate = false;
   cmd->transient_preflight_done = false;

   /* If this is the first time starting the command buffer allocate Metal
    * resources */
   if (cmd->metal.cmd_buf == NULL) {
      cmd->metal.cmd_buf = kk_cmd_pool_get_cmd_buf(pool);

      if (cmd->metal.cmd_buf == NULL)
         goto fail_cmd;

      if (cmd->vk.base.object_name)
         mtl_command_buffer_set_label(cmd->metal.cmd_buf,
                                      cmd->vk.base.object_name);
   }

   /* Device feature enablement must not defer ordinary descriptor-set work.
    * Heap commands select submit-owned recording at their actual use. */
   cmd->enqueue_commands = cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   struct kk_device *sparse_dev = kk_cmd_buffer_device(cmd);
   cmd->sparse_guarded = kk_sparse_residency_used(sparse_dev);
   cmd->uses_sparse_buffers = false;
   uint64_t sparse_root = cmd->sparse_guarded ? kk_sparse_device_address(sparse_dev) : 0;
   cmd->state.gfx.descriptors.root.sparse_state = sparse_root;
   cmd->state.cs.descriptors.root.sparse_state = sparse_root;
   /* Native dispatch is enabled only by the paired Perf Begin selector. */
   cmd->one_time_submit = false;

   /* Perf selects native dispatch here for its eligible one-time mode. */
   cmd->record_dispatch = &kk_cmd_enqueue_dispatch;

   /* vk_command_buffer_begin will reset the command buffer meaning the
    * allocator may be returned to the pool. Request a new one. */
   if (cmd->metal.allocator == NULL) {
      cmd->metal.allocator = kk_cmd_pool_get_allocator(pool);

      if (cmd->metal.allocator == NULL)
         goto fail_allocator;
   }
   mtl_begin_command_buffer(cmd->metal.cmd_buf, cmd->metal.allocator);
   /* One boundary dependency covers prior native command buffers. Its
    * consumer scope also orders later encoders in this command buffer. */
   cmd->barrier.pending.after = MTL_STAGE_ALL;
   cmd->barrier.pending.before = MTL_STAGE_ALL;
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY && pBeginInfo->pInheritanceInfo) {
      const VkCommandBufferInheritanceDescriptorHeapInfoEXT *heap = vk_find_struct_const(
         pBeginInfo->pInheritanceInfo->pNext, COMMAND_BUFFER_INHERITANCE_DESCRIPTOR_HEAP_INFO_EXT);
      if (heap) {
         if (heap->pSamplerHeapBindInfo)
            vk_enqueue_cmd_bind_sampler_heap_ext(&cmd->vk.cmd_queue, heap->pSamplerHeapBindInfo);
         if (heap->pResourceHeapBindInfo)
            vk_enqueue_cmd_bind_resource_heap_ext(&cmd->vk.cmd_queue, heap->pResourceHeapBindInfo);
      }
   }

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      kk_implicit_dump_begin(cmd);

   return VK_SUCCESS;

fail_allocator:
   mtl_release(cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;
fail_cmd:
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
       !cmd->one_time_submit && cmd->vk.record_result == VK_SUCCESS) {
      if (!cmd->transient_preflight_done) {
         struct vk_command_buffer *source = &cmd->vk;
         cmd->transient_safe = cmd->transient_candidate &&
            kk_whole_pass_transient_safe(&source, 1);
         cmd->transient_preflight_done = true;
      }
      if (!cmd->enqueue_commands && !cmd->deferred_render_chain)
         KK_PERF_VOID(kk_cmd_buffer_device(cmd), KK_PERF_REPLAY,
            kk_mesh_execute_command_queue(&cmd->vk.cmd_queue, commandBuffer,
                              &kk_cmd_buffer_device(cmd)->vk.dispatch_table));
   }
   KK_PERF_VOID(kk_cmd_buffer_device(cmd), KK_PERF_ENCODE, end_recording(cmd));

   return vk_command_buffer_end(&cmd->vk);
}

static void
kk_encoder_update_debug(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   /* Since there are many Metal command buffers and encoders for each Vulkan
    * command buffer, we need to copy debug state from Vulkan to Metal when
    * new Metal objects are created. */
   if (cmd->vk.base.object_name)
      mtl_encoder_set_label(encoder, cmd->vk.base.object_name);

   util_dynarray_foreach(&cmd->vk.labels, VkDebugUtilsLabelEXT, label)
      mtl_encoder_push_debug_group(encoder, label->pLabelName);
}

static void
kk_cmd_flush_pending_barriers(struct kk_cmd_buffer *cmd,
                              mtl_command_encoder *encoder)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);

   cmd->barrier.pending.after &= enabled_stages;
   cmd->barrier.pending.before &= enabled_stages;

   if (cmd->barrier.pending.before != 0u && cmd->barrier.pending.after != 0u) {
      KK_CMD_BARRIER(cmd, mtl_barrier_after_queue_stages, encoder, cmd->barrier.pending.after,
                                     cmd->barrier.pending.before,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      u_foreach_bit(i, (uint32_t)cmd->barrier.pending.before) {
         /* We won't need consumer barriers for these stages in the future. */
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         uint index = mtl_stage_to_index(stage);
         cmd->barrier.needs_consumer_barrier[index] &=
            ~cmd->barrier.pending.after;
      }
   }

   cmd->barrier.pending.before = 0u;
   cmd->barrier.pending.after = 0u;
}

void
kk_cmd_bind_compute_arguments(struct kk_cmd_buffer *cmd,
   mtl_compute_encoder *encoder, mtl_argument_table *table)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   bool tracked = encoder == cmd->metal.compute;
   if (tracked && cmd->compute_bound_table == table) {
      if (unlikely(dev->perf))
         kk_perf_add(dev->perf, KK_PERF_SETUP_BIND_SKIPPED, 0);
      return;
   }
   KK_PERF_ENCODER_SCOPE(dev, KK_PERF_SETUP_BINDS, binds);
   mtl_compute_set_argument_table(encoder, table);
   if (tracked)
      cmd->compute_bound_table = table;
}

/* BeginRendering can precede pipeline binding. Reconcile again after the
 * selected pipeline is known; mixed Mesh/VS passes restore either direction. */
void
kk_cmd_buffer_apply_view_mask(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *state = &cmd->state.gfx;
   uint32_t view_mask = state->render.view_mask;
   /* Mesh replays each original view and writes its Layer explicitly. Do
    * not add the native vertex-amplification render-target offset again. */
   if (!state->shader || state->shader->info.stage == MESA_SHADER_MESH)
      view_mask = 0;
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   if (view_mask && vs && (vs->info.api_geometry ||
       state->layer_replay.bind ||
       (vs->info.poly_layer_replay && state->polygon_points) ||
       cmd->state.shaders[MESA_SHADER_TESS_EVAL]))
      view_mask = 0; /* A Poly replay writes its explicit layer. */
   if (!cmd->metal.render || state->amplification_view_mask == view_mask)
      return;
   uint32_t layer_ids[KK_MAX_MULTIVIEW_VIEW_COUNT] = {};
   uint32_t count = 0;
   u_foreach_bit(id, view_mask) layer_ids[count++] = id;
   if (!count) layer_ids[count++] = 0;
   mtl_set_vertex_amplification_count(cmd->metal.render, layer_ids, count);
   state->amplification_view_mask = view_mask;
}

/* Metal 4 fails a command buffer with too many encoders at commit, and none
 * of it runs: about 30,000 render passes on an M4 Pro with ~2 GiB of command
 * storage, 38,912 clear-only passes on an M1 Max, so the limit is not a byte
 * budget. Before a new render or compute encoder, a part holding 4096
 * encoders continues in the next ordered native part (the timestamp and Mesh
 * split), which costs one native command buffer per 4096 encoders. */
#define KK_ENCODERS_PER_PART 4096u

static bool
kk_cmd_split_full_part(struct kk_cmd_buffer *cmd)
{
   return cmd->metal.cmd_buf != NULL &&
          cmd->encoders_in_part >= KK_ENCODERS_PER_PART &&
          kk_mesh_split_command_buffer(cmd);
}

bool
kk_commit_labels(void)
{
   static int on = -1;
   if (on < 0)
      on = debug_get_bool_option("KK_COMMIT_LABELS", false);
   return on;
}

/* KK_COMMIT_LABELS: label the encoder with what it renders and keep the same summary
 * for the device-loss report. */
void
kk_diag_note_encoder(struct kk_cmd_buffer *cmd, void *encoder, bool render)
{
   if (!kk_commit_labels())
      return;
   char entry[320];
   int n = 0;
   const uint32_t index = cmd->diag_encoders++;
   if (render) {
      const struct kk_rendering_state *r = &cmd->state.gfx.render;
      n = snprintf(entry, sizeof(entry), "R%u %dx%d+%d+%d s%u%s%s:", index,
                   r->area.extent.width, r->area.extent.height, r->area.offset.x,
                   r->area.offset.y, r->samples, r->attachmentless ? " noatt" : "",
                   cmd->state.gfx.fdm.density ? " fdm" : "");
      for (uint32_t i = 0; i < r->color_att_count && n < (int)sizeof(entry) - 64; i++) {
         const struct kk_image_view *iv = r->color_att[i].iview;
         if (!iv) continue;
         const struct kk_image *img = container_of(iv->vk.image, struct kk_image, vk);
         n += snprintf(entry + n, sizeof(entry) - n, " c%u %ux%ux%u f%d x%u L%d%s%s%s img %p layer %u", i,
                       img->vk.extent.width, img->vk.extent.height, img->vk.array_layers,
                       iv->vk.format, img->vk.samples, r->color_att[i].load_op,
                       r->color_att[i].resolve_iview ? " res" : "",
                       r->color_att[i].implicit_dst ? " impl" : "",
                       img->metal_imported ? " imp" : "", (void *)img, iv->vk.base_array_layer);
      }
      if (r->depth_att.iview && n < (int)sizeof(entry) - 48) {
         const struct kk_image *img =
            container_of(r->depth_att.iview->vk.image, struct kk_image, vk);
         n += snprintf(entry + n, sizeof(entry) - n, " d %ux%u f%d x%u L%d",
                       img->vk.extent.width, img->vk.extent.height,
                       r->depth_att.iview->vk.format, img->vk.samples, r->depth_att.load_op);
      }
   } else {
      n = snprintf(entry, sizeof(entry), "C%u", index);
   }
   if (encoder)
      mtl_encoder_set_label(encoder, entry);
   const uint32_t room = sizeof(cmd->diag_passes) - cmd->diag_passes_len;
   if (room > 8) {
      int w = snprintf(cmd->diag_passes + cmd->diag_passes_len, room, "%s%s",
                       cmd->diag_passes_len ? " | " : "", entry);
      cmd->diag_passes_len += MIN2((uint32_t)MAX2(w, 0), room - 1);
   }
}

/* KK_STITCH_LOG: count how suspended passes and custom resolves really ran. */
void
kk_stitch_count(enum kk_stitch_stat stat)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = debug_get_bool_option("KK_STITCH_LOG", false);
   if (!enabled)
      return;
   static uint32_t counts[KK_STITCH_STAT_COUNT], total;
   p_atomic_inc(&counts[stat]);
   const uint32_t n = p_atomic_inc_return(&total);
   if (n <= 4 || n % 2048 == 0)
      mesa_logi("kk-stitch: %u chains stitched, %u replayed unstitched; custom resolves: "
                "%u in the tile, %u in their own pass; draws after a barrier: "
                "%u in the pass, %u split it",
                counts[KK_STITCH_CHAIN], counts[KK_STITCH_FALLBACK],
                counts[KK_STITCH_TILE_RESOLVE], counts[KK_STITCH_SEPARATE_RESOLVE],
                counts[KK_STITCH_BARRIER_KEPT], counts[KK_STITCH_BARRIER_SPLIT]);
}

static void
kk_stitch_violation(struct kk_cmd_buffer *cmd, const char *why)
{
   static uint32_t logged;
   if (!cmd->stitch.violation && p_atomic_inc_return(&logged) <= 16)
      mesa_logw("kk: cannot stitch a render pass: %s", why);
   cmd->stitch.violation = true;
}

static void
kk_stitch_note_encoder(struct kk_cmd_buffer *cmd, uint32_t options)
{
   if (cmd->stitch.ends_suspended)
      kk_stitch_violation(cmd, "an encoder follows the suspended pass");
   if (options & MTL_RENDER_ENCODER_RESUMING) {
      if (cmd->stitch.encoders)
         kk_stitch_violation(cmd, "an encoder precedes the resumed pass");
      cmd->stitch.starts_resumed = true;
   } else if ((options & MTL_RENDER_ENCODER_SUSPENDING) &&
              cmd->stitch.starts_resumed) {
      kk_stitch_violation(cmd, "a second pass suspends after a resumed one");
   }
   if (options & MTL_RENDER_ENCODER_SUSPENDING)
      cmd->stitch.ends_suspended = true;
   cmd->stitch.encoders++;
}

/* The final resumed pass ends the chain that is committed at once. What
 * follows it goes in another native part, behind a queue wait that orders the
 * chain's attachment stores and resolves. */
static void
kk_stitch_split_after_chain(struct kk_cmd_buffer *cmd)
{
   mtl_command_buffer *next = kk_cmd_pool_get_cmd_buf(kk_cmd_buffer_pool(cmd));
   if (!next) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   mtl_end_command_buffer(cmd->metal.cmd_buf);
   util_dynarray_append(&cmd->mesh_command_buffers, cmd->metal.cmd_buf);
   cmd->stitch.head_parts = util_dynarray_num_elements(
      &cmd->mesh_command_buffers, mtl_command_buffer *);
   cmd->stitch.head_encoders = cmd->stitch.encoders;
   cmd->metal.cmd_buf = next;
   cmd->encoders_in_part = 0;
   cmd->ts_writes = 0;
   /* The ended part's commands stay in the shared allocator until reset. */
   mtl_begin_command_buffer(next, cmd->metal.allocator);
   if (cmd->vk.base.object_name)
      mtl_command_buffer_set_label(next, cmd->vk.base.object_name);
}

void
cs_start_render(struct kk_cmd_buffer *cmd)
{
   KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_ENCODER_SETUP, setup);
   struct kk_graphics_state *state = &cmd->state.gfx;
   assert(state->render_pass_descriptor);

   /* Ensure no other active encoder, aka compute */
   cs_end(cmd);
   /* The split restarts the rendering; this call is that restart. */
   if (kk_cmd_split_full_part(cmd))
      state->need_to_start_render_pass = false;
   cmd->writable_msaa_draw_writes = 0;
   if (state->render.writable_msaa_attachments || state->render.writable_msaa_inputs)
      kk_writable_msaa_prepare_render(cmd);

   uint32_t options = 0;
   if (state->render.stitch) {
      if ((state->render.flags & VK_RENDERING_RESUMING_BIT) &&
          state->render.encoders == 0)
         options |= MTL_RENDER_ENCODER_RESUMING;
      if (state->render.flags & VK_RENDERING_SUSPENDING_BIT)
         options |= MTL_RENDER_ENCODER_SUSPENDING;
   }
   kk_stitch_note_encoder(cmd, options);
   cmd->stitch.options = options;
   state->render.encoders++;

   {
      KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_SETUP_ENCODER, create);
      /* A barrier can end the encoder in the middle of an occlusion query.
       * Metal's default result type would discard what it counted so far.
       * Every segment of a stitched pass needs the same type. */
      mtl_render_pass_descriptor_set_visibility_accumulate(
         state->render_pass_descriptor, options || state->occlusion.counted);
      cmd->metal.render = options ?
         mtl_new_render_command_encoder_with_options(
            cmd->metal.cmd_buf, state->render_pass_descriptor, options) :
         mtl_new_render_command_encoder_with_descriptor(
            cmd->metal.cmd_buf, state->render_pass_descriptor);
   }
   cmd->encoders_in_part++;
   if (unlikely(kk_cmd_buffer_device(cmd)->perf != NULL)) {
      kk_perf_add(kk_cmd_buffer_device(cmd)->perf, KK_PERF_RENDER_ENCODER_BEGIN, 0);
      kk_perf_render_begin(kk_cmd_buffer_device(cmd)->perf, cmd->metal.render,
                            state->render_pass_descriptor, &state->render.area,
                            cmd->metal.cmd_buf);
   }

   /* A resumed pass already waited where it began. Vulkan allows no other
    * dependency before it, so the next encoder takes the pending one. */
   if (!(options & MTL_RENDER_ENCODER_RESUMING))
      kk_cmd_flush_pending_barriers(cmd, cmd->metal.render);
   kk_encoder_update_debug(cmd, cmd->metal.render);
   kk_diag_note_encoder(cmd, cmd->metal.render, true);
   /* Starting a new render pass means we already flushed and no barrier is
    * needed. */
   state->render.write_available = false;
   state->render.ds_write_available = false;
   state->render.storage_write_available = false;

   {
      KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_SETUP_BINDS, binds);
      /* BeginRendering may precede Mesh binding. Its Vulkan view count can
       * exceed native amplification (32 Mesh views versus 8 on Apple7/8).
       * Start with one view; the pipeline flush applies the selected map. */
      uint32_t layer = 0;
      mtl_set_vertex_amplification_count(cmd->metal.render, &layer, 1);
      state->amplification_view_mask = 0;
      /* Fresh encoders have no table state, even when Metal reuses a pointer.
       * Bind once here; graphics state invalidation remains per encoder. */
      mtl_render_set_argument_table(cmd->metal.render, cmd->argument_table,
         MTL_RENDER_STAGE_VERTEX | MTL_RENDER_STAGE_FRAGMENT |
         (state->render.tile_px ? MTL_RENDER_STAGE_TILE : 0));
   }

   kk_cmd_buffer_invalidate_gfx_encoder(cmd);
}

mtl_render_encoder *
cs_get_render(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   if (gfx->need_to_start_render_pass) {
      gfx->render.samples = gfx->pipeline_sample_count;
      mtl_render_pass_descriptor_set_default_raster_sample_count(
         cmd->state.gfx.render_pass_descriptor, gfx->render.samples);
      gfx->need_to_start_render_pass = false;
      cs_start_render(cmd);
   }

   /* A resumed pass leaves them for the encoder that follows it. */
   assert(cmd->barrier.pending.after == 0u ||
          (cmd->stitch.options & MTL_RENDER_ENCODER_RESUMING));
   assert(cmd->barrier.pending.before == 0u ||
          (cmd->stitch.options & MTL_RENDER_ENCODER_RESUMING));

   return cmd->metal.render;
}

static mtl_compute_encoder *
cs_get_compute_internal(struct kk_cmd_buffer *cmd, bool preserve_pipeline)
{
   KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_ENCODER_SETUP, setup);
   /* If we are inside render, we need to force a restart later */
   if (cmd->metal.render) {
      if (unlikely(kk_cmd_buffer_device(cmd)->perf != NULL))
         kk_perf_add(kk_cmd_buffer_device(cmd)->perf, KK_PERF_RENDER_SPLIT, 0);
      kk_apply_attachment_store_ops(cmd, true);
      KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, cmd->metal.render, MTL_STAGE_FRAGMENT,
                               MTL_STAGE_FRAGMENT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      cs_end(cmd);
      kk_cmd_buffer_invalidate_gfx_encoder(cmd);
      cmd->state.gfx.need_to_start_render_pass = true;
   }

   if (cmd->metal.compute == NULL) {
      kk_cmd_split_full_part(cmd);
      cmd->state.cs.bound_pipeline = NULL;
      {
         KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_SETUP_ENCODER, create);
         cmd->metal.compute = mtl_new_compute_command_encoder(cmd->metal.cmd_buf);
      }
      cmd->encoders_in_part++;
      kk_stitch_note_encoder(cmd, 0);
      kk_diag_note_encoder(cmd, cmd->metal.compute, false);
      cmd->compute_bound_table = NULL;
      if (unlikely(kk_cmd_buffer_device(cmd)->perf != NULL))
         kk_perf_add(kk_cmd_buffer_device(cmd)->perf, KK_PERF_COMPUTE_ENCODER_BEGIN, 0);
      kk_cmd_bind_compute_arguments(cmd, cmd->metal.compute, cmd->argument_table);
      kk_encoder_update_debug(cmd, cmd->metal.compute);

      for (uint i = 0u; i < ARRAY_SIZE(cmd->barrier.needs_consumer_barrier);
           i++) {
         cmd->barrier.needs_consumer_barrier[i] = MTL_STAGE_ALL;
      }

      kk_cmd_flush_pending_barriers(cmd, cmd->metal.compute);
   }

   assert(cmd->barrier.pending.after == 0u);
   assert(cmd->barrier.pending.before == 0u);

   if (!preserve_pipeline)
      cmd->state.cs.bound_pipeline = NULL;
   return cmd->metal.compute;
}

mtl_compute_encoder *
cs_get_compute(struct kk_cmd_buffer *cmd)
{
   /* Internal compute work may bind a different pipeline directly. */
   return cs_get_compute_internal(cmd, false);
}

mtl_compute_encoder *
cs_get_compute_for_dispatch(struct kk_cmd_buffer *cmd)
{
   return cs_get_compute_internal(cmd, true);
}

static void
resolve_timestamps(struct kk_cmd_buffer *cmd)
{
   /* A relaxed compute encoder samples just once. Resolve that value once
    * and fan it out on the blit stage. Keep the direct path for short lists
    * and for render and precise samples, which may have distinct values. */
   const unsigned n =
      util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve);
   if (cmd->ts_compute_sampled && n >= 3) {
      const struct kk_ts_resolve *first = util_dynarray_begin(&cmd->ts_resolves);
      mtl_command_resolve_counter_heap(cmd->metal.cmd_buf, first->heap,
                                       first->index, 1, first->dst_addr);
      mtl_compute_encoder *blit =
         mtl_new_compute_command_encoder(cmd->metal.cmd_buf);
      kk_stitch_note_encoder(cmd, 0);
      /* The reset and copy paths already wait for BLIT writes. Keep the
       * duplicates on that stage and order them after the original resolve. */
      KK_CMD_BARRIER(cmd, mtl_barrier_after_queue_stages, blit,
                     MTL_STAGE_BLIT, MTL_STAGE_BLIT, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      for (unsigned i = 1; i < n; ++i) {
         const struct kk_ts_resolve *r = &first[i];
         assert(r->heap == first->heap && r->index == first->index &&
                r->count == 1);
         mtl_copy_from_buffer_to_buffer(
            blit, first->bo->map, first->dst_addr - first->bo->gpu,
            r->bo->map, r->dst_addr - r->bo->gpu, sizeof(uint64_t));
      }
      mtl_end_encoding(blit);
      mtl_release(blit);
   } else {
      util_dynarray_foreach(&cmd->ts_resolves, struct kk_ts_resolve, r) {
         mtl_command_resolve_counter_heap(cmd->metal.cmd_buf, r->heap, r->index,
                                          r->count, r->dst_addr);
      }
   }
}

static void
end_encoder(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder,
            enum mtl_stages stages, bool ordered)
{
   KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_ENCODER_END, end);
   if (encoder == cmd->metal.compute)
      cmd->compute_bound_table = NULL;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);

   /* Resolving the counter heap is part of MTL_STAGE_BLIT. */
   if (util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve) > 0u)
      KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, encoder, enabled_stages, MTL_STAGE_BLIT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   /* An ordered end, or visibility results written by this render encoder,
    * make the encoder's stages available to all later work. */
   const bool occlusion =
      encoder == cmd->metal.render && cmd->encoder_occlusion;
   stages &= enabled_stages;
   if ((ordered || occlusion) && stages) {
      KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, encoder, stages, enabled_stages,
                               occlusion ? MTL_VISIBILITY_OPTION_RESOURCE_ALIAS
                                         : MTL_VISIBILITY_OPTION_DEVICE);
   }

   if (encoder == cmd->metal.render)
      cmd->closed_render_stages |= stages;
   mtl_end_encoding(encoder);
   if (unlikely(kk_cmd_buffer_device(cmd)->perf != NULL) &&
       encoder == cmd->metal.render)
      kk_perf_render_end(kk_cmd_buffer_device(cmd)->perf, encoder);
   mtl_release(encoder);

   /* Fold the pending timestamp counter-heap resolves into `cmd_buf` */
   resolve_timestamps(cmd);
   util_dynarray_clear(&cmd->ts_resolves);
}

void
kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
               enum mtl_stages before_stages)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   if (after_stages == 0u || before_stages == 0u)
      return;

   if (cmd->metal.compute) {
      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);

      /* If we emit a producer barrier, we handle the stages of previous
       * encoders there. That way we can hopefully omit the consumer barrier
       * here more often. */
      enum mtl_stages consumer_before_stages =
         (used_stages & after_stages)
            ? (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER)
            : before_stages;
      enum mtl_stages producer_after_stages = (used_stages & after_stages)
                                                 ? after_stages
                                                 : (after_stages & used_stages);

      enum mtl_stages consumer_after_stages = 0u;
      u_foreach_bit(i, (uint32_t)consumer_before_stages) {
         /* Look for stage->stage combinations for which we haven't emitted a
          * consumer barrier in this encoder. */
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         uint index = mtl_stage_to_index(stage);
         consumer_after_stages |=
            after_stages & cmd->barrier.needs_consumer_barrier[index];
         cmd->barrier.needs_consumer_barrier[index] &= ~after_stages;
      }
      if (consumer_after_stages) {
         /* Make work from previous encoders available for commands in this
          * and subsequent encoders. */
         KK_CMD_BARRIER(cmd, mtl_barrier_after_queue_stages, 
            cmd->metal.compute, consumer_after_stages, consumer_before_stages,
            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      if (producer_after_stages) {
         /* Make work from this and previous encoders available for subsequent
          * encoders. */
         KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, cmd->metal.compute, producer_after_stages,
                                  before_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

         if (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER) {
            /* Make work from this encoder available for future commands in this
             * encoder. */
            KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, 
               cmd->metal.compute, after_stages & used_stages,
               before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
               MTL_VISIBILITY_OPTION_DEVICE);
         }
      }
   } else {
      /* Don't start a compute encoder for the barrier, let the next encoder
       * flush it using a consumer barrier. */
      cmd->barrier.pending.before |= before_stages;
      cmd->barrier.pending.after |= after_stages;
   }
}

enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages)
{
   /*
    * Vulkan execution dependency chains:
    * There's two pipeline barriers: STAGE A -> STAGE B + STAGE B -> STAGE C
    * STAGE C is guaranteed to wait for STAGE A even if there was never any work
    * that fits STAGE B.
    * Metal doesn't guarantee this and will just drop the barrier if there's no
    * work for a stage. So we need to work around that.
    */

   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   /* Collect all chained stages for the stages we need to wait for */
   enum mtl_stages chained_stages = 0u;
   u_foreach_bit(i, (uint32_t)after_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      uint index = mtl_stage_to_index(stage);
      chained_stages |= cmd->barrier.chained_stages[index];
   }

   /* Add all chained stages to each of the stage we delay */
   u_foreach_bit(i, (uint32_t)before_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      uint index = mtl_stage_to_index(stage);
      cmd->barrier.chained_stages[index] |=
         (after_stages | chained_stages) & ~stage;
   }
   return chained_stages;
}

static void
flush_post_render_writes(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   if (!util_dynarray_num_elements(&cmd->post_render_writes,
                                   struct libkk_imm_write))
      return;

   cmd->barrier.pending.after |=
      MTL_STAGES_ALL_RENDER_ENCODER & kk_enabled_stages(dev);
   cmd->barrier.pending.before |= MTL_STAGE_DISPATCH;

   util_dynarray_foreach(&cmd->post_render_writes, struct libkk_imm_write, w) {
      libkk_write_u32(cmd, kk_grid_1d(1), true, (uint64_t)w->address, w->value);
   }

   util_dynarray_clear(&cmd->post_render_writes);
}

static void
cs_end_internal(struct kk_cmd_buffer *cmd, bool ordered)
{
   assert(cmd);
   const bool publish_suspended = ordered && cmd->whole_pass.suspended;
   kk_whole_pass_flush_suspended(cmd);
   if (publish_suspended) {
      /* The saved EndRendering backend can recursively close the render pass
       * and its meta resolves before this ordered close resumes. Those closed
       * encoders can only publish through a later consumer now. */
      cmd->barrier.pending.after = MTL_STAGE_ALL;
      cmd->barrier.pending.before = MTL_STAGE_ALL;
   }

   /* Render first as it may open a compute encoder for post render writes. */
   if (cmd->metal.render) {
      end_encoder(cmd, cmd->metal.render, MTL_STAGES_ALL_RENDER_ENCODER,
                  ordered || cmd->writable_msaa_render_writes);
      cmd->encoder_occlusion = false;
      cmd->metal.render = NULL;
      if (cmd->stitch.options == MTL_RENDER_ENCODER_RESUMING)
         kk_stitch_split_after_chain(cmd);
      cmd->stitch.options = 0;

      /* The stage map is only valid for the current render encoder */
      util_dynarray_clear(&cmd->ts_stage_map);
      flush_post_render_writes(cmd);
      if (cmd->writable_msaa_render_writes)
         kk_writable_msaa_publish_render(cmd);
      cmd->writable_msaa_render_attachments = 0;
      cmd->writable_msaa_draw_writes = 0;
   }

   if (cmd->metal.compute) {
      enum mtl_stages stages = mtl_compute_used_stages(cmd->metal.compute);
      /* Counter samples are not dispatch/blit commands in the stages API. */
      if (util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve))
         stages |= MTL_STAGE_DISPATCH;
      end_encoder(cmd, cmd->metal.compute, stages, ordered);
      cmd->metal.compute = NULL;
      cmd->ts_compute_sampled = false;
   }
}

/* Internal implementation boundaries order the closed encoders before all
 * later work. Logical pass, barrier-split and command-buffer ends do not. */
void
cs_end(struct kk_cmd_buffer *cmd)
{
   cs_end_internal(cmd, true);
}

void
cs_end_unordered(struct kk_cmd_buffer *cmd)
{
   cs_end_internal(cmd, false);
}

/* Keep long virtual mesh schedules in bounded native command buffers. All
 * parts retain the same Vulkan resources. Separate native allocators bound
 * Metal's command-storage resource index even when most slices execute zero
 * workgroups. Allocators remain with the executable recording until reset
 * or destruction; submission order and query availability are preserved. */
bool
kk_mesh_split_command_buffer(struct kk_cmd_buffer *cmd)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);
   mtl_command_buffer *next = kk_cmd_pool_get_cmd_buf(pool);
   if (!next) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   mtl_command_allocator *allocator = kk_cmd_pool_get_allocator(pool);
   if (!allocator) {
      kk_cmd_pool_return_cmd_buf(pool, next);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   if (cmd->metal.render)
      kk_apply_attachment_store_ops(cmd, true);
   cs_end(cmd);
   mtl_end_command_buffer(cmd->metal.cmd_buf);
   util_dynarray_append(&cmd->mesh_command_buffers, cmd->metal.cmd_buf);
   util_dynarray_append(&cmd->mesh_allocators, cmd->metal.allocator);
   cmd->metal.cmd_buf = next;
   cmd->metal.allocator = allocator;
   cmd->ts_writes = 0;
   cmd->encoders_in_part = 0;
   cmd->mesh_batches_in_part = cmd->mesh_draws_in_part = 0;
   mtl_begin_command_buffer(next, allocator);
   if (cmd->vk.base.object_name)
      mtl_command_buffer_set_label(next, cmd->vk.base.object_name);
   cmd->state.gfx.need_to_start_render_pass = true;
   kk_cmd_buffer_dirty_all_gfx(cmd);
   return true;
}

/* Bound timestamp command storage below Metal's per-command-buffer limit.
 * Reuse the existing ordered native-part and allocator ownership. */
bool
kk_cmd_count_ts_writes(struct kk_cmd_buffer *cmd, uint32_t writes)
{
   assert(cmd->metal.render == NULL);
   const uint32_t limit = 16384;
   if (cmd->ts_writes >= limit || writes > limit - cmd->ts_writes) {
      if (!kk_mesh_split_command_buffer(cmd))
         return false;
   }
   cmd->ts_writes += writes;
   return true;
}

/* First submit-owned operation may arrive after arbitrary native commands.
 * Preserve the same command's CPU state and ordinary part/allocator ownership;
 * only its remaining suffix becomes IR. No callback runs while recording. */
VkResult
kk_cmd_buffer_defer_native_recording(struct kk_cmd_buffer *cmd)
{
   cmd->deferred_render_chain = true;
   if (cmd->record_dispatch != &kk_cmd_buffer_device(cmd)->vk.dispatch_table)
      return VK_SUCCESS;
   assert(cmd->one_time_submit);
   if (!util_dynarray_ensure_cap(&cmd->mesh_command_buffers,
          cmd->mesh_command_buffers.size + sizeof(mtl_command_buffer *)) ||
       !util_dynarray_ensure_cap(&cmd->mesh_allocators,
          cmd->mesh_allocators.size + sizeof(mtl_command_allocator *))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (cmd->metal.render)
      kk_apply_attachment_store_ops(cmd, true);
   cs_end(cmd);
   mtl_end_command_buffer(cmd->metal.cmd_buf);
   util_dynarray_append(&cmd->mesh_command_buffers, cmd->metal.cmd_buf);
   util_dynarray_append(&cmd->mesh_allocators, cmd->metal.allocator);
   cmd->metal.cmd_buf = NULL;
   cmd->metal.allocator = NULL;
   cmd->state.gfx.need_to_start_render_pass = true;
   kk_cmd_buffer_dirty_all_gfx(cmd);
   cmd->transient_safe = false;
   cmd->scene_native_tail = true;
   cmd->record_dispatch = &kk_cmd_enqueue_dispatch;
   return VK_SUCCESS;
}

VkResult
kk_cmd_buffer_record_occlusion_query(struct kk_cmd_buffer *cmd)
{
   cmd->uses_occlusion_queries = true;
   if (cmd->record_dispatch != &kk_cmd_buffer_device(cmd)->vk.dispatch_table)
      return VK_SUCCESS;

   /* A prior direct pass may have been created without visibility storage.
    * End and preserve it before recording the first query as a submit-owned
    * suffix. Its retained descriptor must gain storage before the new encoder,
    * rather than changing the encoder that already contains the prefix. */
   VkResult result = kk_cmd_buffer_defer_native_recording(cmd);
   if (result != VK_SUCCESS)
      return result;
   if (cmd->state.gfx.render_pass_descriptor)
      mtl_render_pass_descriptor_set_visibility_buffer(
         cmd->state.gfx.render_pass_descriptor,
         kk_cmd_buffer_device(cmd)->occlusion_queries.bo->map);
   return VK_SUCCESS;
}

VkResult
kk_cmd_buffer_resume_native_recording(struct kk_cmd_buffer *cmd)
{
   assert(cmd->scene_native_tail && !cmd->metal.cmd_buf);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);
   mtl_command_buffer *next = kk_cmd_pool_get_cmd_buf(pool);
   if (!next) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   mtl_command_allocator *allocator = kk_cmd_pool_get_allocator(pool);
   if (!allocator) {
      kk_cmd_pool_return_cmd_buf(pool, next);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   cmd->metal.cmd_buf = next;
   cmd->metal.allocator = allocator;
   cmd->ts_writes = 0;
   cmd->encoders_in_part = 0;
   cmd->mesh_batches_in_part = cmd->mesh_draws_in_part = 0;
   mtl_begin_command_buffer(next, allocator);
   if (cmd->vk.base.object_name)
      mtl_command_buffer_set_label(next, cmd->vk.base.object_name);
   return VK_SUCCESS;
}

void
kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd, uint64_t addr)
{
   /* Internal precompiled dispatches restore root_addr before returning.
    * A detached interlock argument table still needs its own first bind. */
   if (cmd->state.root_table == cmd->argument_table &&
       cmd->state.root_addr == addr)
      return;
   mtl_set_address(cmd->argument_table, addr, KK_ARGUMENT_ROOT);
   cmd->state.root_addr = addr;
   cmd->state.root_table = cmd->argument_table;
}

/* Returns true if a render pass split is required. The main cases are:
 * - Texture write -> barrier -> attachment read
 * - Attachment write -> barrier -> texture read
 * - Depth/stencil write -> barrier -> depth/stencil read (Metal limitation)
 *
 * For color attachment write -> barrier -> color attachment read there is no
 * need to split the render pass.
 *
 * TODO_KOSMICKRISP Potential improvement would be to track where the
 * attachments lie in memory and check against the buffers/images provided in
 * the barrier to avoid splitting a render pass that will never overlap the
 * attachment memory. Meaning there was no write to the attachment and therefore
 * no split is needed.
 */
static bool
kk_barrier_requires_encoder_split(struct kk_cmd_buffer *cmd,
                                  const VkDependencyInfo *dep)
{
   const VkAccessFlags2 texture_read_access =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 any_write_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 ds_write_access =
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 storage_write_access =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   const bool has_ds =
      render->depth_att.iview != NULL || render->stencil_att.iview != NULL;

   VkAccessFlags2 src = 0, dst = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      src |= kk_whole_pass_attachment_access(dep->pMemoryBarriers[i].srcAccessMask, dep->pMemoryBarriers[i].srcStageMask);
      dst |= kk_whole_pass_attachment_access(dep->pMemoryBarriers[i].dstAccessMask, dep->pMemoryBarriers[i].dstStageMask);
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      src |= kk_whole_pass_attachment_access(dep->pBufferMemoryBarriers[i].srcAccessMask, dep->pBufferMemoryBarriers[i].srcStageMask);
      dst |= kk_whole_pass_attachment_access(dep->pBufferMemoryBarriers[i].dstAccessMask, dep->pBufferMemoryBarriers[i].dstStageMask);
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      src |= kk_whole_pass_attachment_access(dep->pImageMemoryBarriers[i].srcAccessMask, dep->pImageMemoryBarriers[i].srcStageMask);
      dst |= kk_whole_pass_attachment_access(dep->pImageMemoryBarriers[i].dstAccessMask, dep->pImageMemoryBarriers[i].dstStageMask);
   }

   const VkMemoryRangeBarriersInfoKHR *ranges = vk_find_struct_const(
      dep->pNext, MEMORY_RANGE_BARRIERS_INFO_KHR);
   for (uint32_t i = 0; ranges && i < ranges->memoryRangeBarrierCount; ++i) {
      src |= ranges->pMemoryRangeBarriers[i].srcAccessMask;
      dst |= ranges->pMemoryRangeBarriers[i].dstAccessMask;
   }

   if (src & any_write_access)
      render->write_available = true;
   if (has_ds && (src & ds_write_access))
      render->ds_write_available = true;
   if (src & storage_write_access)
      render->storage_write_available = true;

   if (render->write_available && (dst & texture_read_access))
      return true;

   return (render->ds_write_available || render->storage_write_available) &&
          (dst & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   kk_cmd_pipeline_barriers(cmd, 1, pDependencyInfo);
   if (unlikely(pDependencyInfo->pNext != NULL))
      kk_temporal_record(cmd, pDependencyInfo);
}

static bool
kk_barrier_dst_is_fragment_only(const VkDependencyInfo *dep)
{
   const VkPipelineStageFlags2 fragment =
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   VkPipelineStageFlags2 dst = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++)
      dst |= dep->pMemoryBarriers[i].dstStageMask;
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++)
      dst |= dep->pBufferMemoryBarriers[i].dstStageMask;
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++)
      dst |= dep->pImageMemoryBarriers[i].dstStageMask;
   return dst && !(dst & ~fragment) &&
          !vk_find_struct_const(dep->pNext, MEMORY_RANGE_BARRIERS_INFO_KHR);
}

/* Metal orders framebuffer fetches after attachment writes without a split. */
static bool
kk_barrier_src_is_attachment_only(const VkDependencyInfo *dep)
{
   const VkAccessFlags2 attachment =
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   VkAccessFlags2 src = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++)
      src |= kk_whole_pass_attachment_access(dep->pMemoryBarriers[i].srcAccessMask,
                                             dep->pMemoryBarriers[i].srcStageMask);
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++)
      src |= kk_whole_pass_attachment_access(dep->pImageMemoryBarriers[i].srcAccessMask,
                                             dep->pImageMemoryBarriers[i].srcStageMask);
   return !dep->bufferMemoryBarrierCount && !(src & ~attachment);
}

static void
cmd_pipeline_barrier(struct kk_cmd_buffer *cmd,
                     const VkDependencyInfo *pDependencyInfo)
{
   /* Synchronization2 carries execution scopes in the barrier elements. An
    * entirely empty dependency needs neither an encoder barrier nor a render
    * pass restart. Keep extension chains and dependency flags on the existing
    * path, and preserve barriers with stage scopes but empty access masks. */
   if (kk_dependency_info_is_empty(pDependencyInfo))
      return;

   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Graphics and transfer stages include their compute implementations. */
   struct kk_barrier_scope scope = {0};
   kk_barrier_scope_add_dependency(&scope, pDependencyInfo);
   enum mtl_stages after_stages = scope.src;
   enum mtl_stages before_stages = scope.dst;

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   after_stages |=
      kk_cmd_add_chained_barrier_stages(cmd, after_stages, before_stages);

   /* TODO_KOSMICKRISP Lighten barriers according to the actual requested
    * barrier. To take advantage of this we need to remove the chaining of
    * encoders. */
   if (cmd->metal.render) {
      after_stages &= MTL_STAGES_ALL_RENDER_ENCODER;
      before_stages &= MTL_STAGES_ALL_RENDER_ENCODER;

      /* Framebuffer-local dependencies remain on tile. Texture visibility
       * still uses the shared encoder-split decision. */
      const enum kk_whole_pass_barrier_scope attachment_scope =
         kk_whole_pass_classify_barrier(pDependencyInfo);
      const bool local = attachment_scope & KK_WHOLE_PASS_BARRIER_LOCAL;
      if (kk_barrier_requires_encoder_split(cmd, pDependencyInfo) ||
          (cmd->state.gfx.render.samples > 1 && !local)) {
         /* A tile kernel follows the draws of its tile anyway. Split only if
          * something else is drawn after this. */
         struct kk_rendering_state *render = &cmd->state.gfx.render;
         if (render->tile_possible && !render->tile_active &&
             (pDependencyInfo->dependencyFlags & VK_DEPENDENCY_BY_REGION_BIT) &&
             kk_barrier_dst_is_fragment_only(pDependencyInfo)) {
            render->tile_split = true;
            render->tile_split_shader_write |= !kk_barrier_src_is_attachment_only(pDependencyInfo);
            render->tile_split_scope.src |= scope.src | after_stages;
            render->tile_split_scope.dst |= scope.dst;
            render->tile_split_scope.visibility =
               MAX2(render->tile_split_scope.visibility, scope.visibility);
            return;
         }
         kk_apply_attachment_store_ops(cmd, true);
         KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, cmd->metal.render,
                                  after_stages | MTL_STAGE_FRAGMENT,
                                  before_stages | MTL_STAGE_FRAGMENT,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         cs_end_unordered(cmd);
         cs_start_render(cmd);
      } else if (!(attachment_scope & KK_WHOLE_PASS_BARRIER_ATTACHMENT)) {
         /* Metal doesn't require a barrier for framebuffer fetch.
          * So if the barrier was just for that, we can drop it.
          * Metal allows only the pre-raster stages for `afterStages` in
          * an intra-render-encoder barrier. */
         after_stages &= MTL_STAGE_VERTEX | MTL_STAGE_OBJECTS | MTL_STAGE_MESH;
         if (after_stages != 0u) {
            /* Barriers in Vulkan render passes only support stages related to
             * render passes. So we can just use the intra-encoder barrier here.
             */
            KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, 
               cmd->metal.render, after_stages, before_stages,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
      }
   } else {
      kk_cmd_barrier(cmd, after_stages, before_stages);
   }
}

void
kk_cmd_scoped_barrier(struct kk_cmd_buffer *cmd, struct kk_barrier_scope scope)
{
   kk_cmd_barrier(cmd, scope.src, scope.dst);
}

/* The split that a barrier before a possible tile kernel put off. */
void
kk_tile_resolve_split(struct kk_cmd_buffer *cmd)
{
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   if (!render->tile_split)
      return;
   const struct kk_barrier_scope scope = render->tile_split_scope;
   render->tile_split = false;
   render->tile_split_shader_write = false;
   memset(&render->tile_split_scope, 0, sizeof(render->tile_split_scope));
   if (cmd->metal.render) {
      const enum mtl_stages enabled = kk_enabled_stages(kk_cmd_buffer_device(cmd)) &
                                      MTL_STAGES_ALL_RENDER_ENCODER;
      kk_apply_attachment_store_ops(cmd, true);
      KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, cmd->metal.render,
                     (scope.src & enabled) | MTL_STAGE_FRAGMENT,
                     (scope.dst & enabled) | MTL_STAGE_FRAGMENT,
                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      cs_end_unordered(cmd);
      cs_start_render(cmd);
   } else {
      kk_cmd_barrier(cmd, scope.src, scope.dst);
   }
}

void
kk_cmd_pipeline_barriers(struct kk_cmd_buffer *cmd, uint32_t count,
                         const VkDependencyInfo *dependencies)
{
   for (uint32_t i = 0; i < count; ++i)
      cmd_pipeline_barrier(cmd, &dependencies[i]);
   for (uint32_t i = 0; i < count; ++i) {
      const VkDependencyInfo *dep = &dependencies[i];
      for (uint32_t j = 0; j < dep->imageMemoryBarrierCount; ++j) {
         const VkImageMemoryBarrier2 *barrier = &dep->pImageMemoryBarriers[j];
         if (unlikely(barrier->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT)) {
            VK_FROM_HANDLE(kk_image, image, barrier->image);
            kk_zero_init_image(cmd, image);
         }
      }
   }
}

static void
kk_bind_descriptor_sets(
struct kk_descriptor_state *desc,
                        const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   /* A repeated ordinary bind without dynamic descriptors changes neither
    * root addresses nor layout-derived offset slots. Preserve pending dirty
    * state and push descriptors exactly as on the general path. */
   if (info->descriptorSetCount == 1 && info->dynamicOffsetCount == 0 &&
       pipeline_layout->set_layouts[info->firstSet] != NULL &&
       vk_to_kk_descriptor_set_layout(
          pipeline_layout->set_layouts[info->firstSet])->vk.dynamic_descriptor_count == 0) {
      VK_FROM_HANDLE(kk_descriptor_set, set, info->pDescriptorSets[0]);
      if (set != NULL && desc->sets[info->firstSet] == set)
         return;
   }


   /* From the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[info->firstSet];

   bool root_changed = false;
   bool dynamic_changed = false;
   uint32_t dynamic_count = desc->dynamic_buffer_count;
   uint32_t next_dyn_offset = 0;
   for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
      unsigned s = i + info->firstSet;
      desc->root.set_dynamic_buffer_start[s] = dyn_buffer_start;
      VK_FROM_HANDLE(kk_descriptor_set, set, info->pDescriptorSets[i]);

      if (desc->sets[s] != set) {
         const uint64_t addr = set ? set->addr : 0;
         const uint32_t size = set ? set->size : 0;
         root_changed |= desc->root.sets[s] != addr ||
                         desc->set_sizes[s] != size;
         if (set != NULL) {
            desc->root.sets[s] = set->addr;
            desc->set_sizes[s] = set->size;
         } else {
            desc->root.sets[s] = 0;
            desc->set_sizes[s] = 0;
         }
         desc->sets[s] = set;

         /* Binding descriptors invalidates push descriptors */
         desc->push_dirty &= ~BITFIELD_BIT(s);
      }

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct kk_descriptor_set_layout *set_layout =
            vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[s]);

         if (set_layout->vk.dynamic_descriptor_count > 0) {
            for (uint32_t j = 0; j < set_layout->vk.dynamic_descriptor_count;
                 j++) {
               struct kk_buffer_address addr = {0};
               if (set != NULL) {
                  addr = set->dynamic_buffers[j];
                  addr.base_addr += info->pDynamicOffsets[next_dyn_offset + j];
               }
               struct kk_buffer_address *previous =
                  &desc->dynamic_buffers[dyn_buffer_start + j];
               if (previous->base_addr != addr.base_addr ||
                   previous->size != addr.size || previous->zero != addr.zero) {
                  *previous = addr;
                  dynamic_changed = true;
               }
            }
            dynamic_count = MAX2(dynamic_count, dyn_buffer_start +
                                 set_layout->vk.dynamic_descriptor_count);
            if (set != NULL)
               next_dyn_offset += set->layout->vk.dynamic_descriptor_count;
         }

         dyn_buffer_start += set_layout->vk.dynamic_descriptor_count;
      } else {
         assert(set == NULL);
      }
   }
   assert(dyn_buffer_start <= KK_MAX_DYNAMIC_BUFFERS);
   assert(next_dyn_offset <= info->dynamicOffsetCount);

   /* Dynamic offsets are compared in their layout-derived slots, so
    * incompatible layouts still update every affected root address. Preserve
    * dirty state from pushes, pipeline changes and earlier binds. */
   dynamic_changed |= dynamic_count > desc->dynamic_buffer_count;
   desc->dynamic_buffer_count = dynamic_count;
   desc->dynamic_buffers_dirty |= dynamic_changed;
   desc->root_dirty |= root_changed || dynamic_changed;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)) {
      kk_bind_descriptor_sets(&cmd->state.gfx.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_bind_descriptor_sets(&cmd->state.cs.descriptors,
                              pBindDescriptorSetsInfo);
   }
}

static struct kk_push_descriptor_set *
kk_cmd_push_descriptors(struct kk_cmd_buffer *cmd,
                        struct kk_descriptor_state *desc,
                        struct kk_descriptor_set_layout *set_layout,
                        uint32_t set)
{
   assert(set < KK_MAX_SETS);
   uint32_t required = set_layout->non_variable_descriptor_buffer_size;
   if (unlikely(desc->push[set] == NULL || desc->push[set]->capacity < required)) {
      bool new_set = desc->push[set] == NULL;
      uint32_t previous = new_set ? 0 : desc->push[set]->capacity;
      size_t size = sizeof(*desc->push[set]) + required;
      struct kk_push_descriptor_set *push = vk_realloc(
         &cmd->vk.pool->alloc, desc->push[set], size, 8,
         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (unlikely(push == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      if (new_set)
         push->uploaded_data = NULL;
      memset(push->data + previous, 0, required - previous);
      push->capacity = required;
      desc->push[set] = push;
   }

   /* Pushing descriptors replaces whatever sets are bound */
   desc->push[set]->layout = set_layout;
   desc->sets[set] = NULL;
   desc->push_dirty |= BITFIELD_BIT(set);

   return desc->push[set];
}

static void
kk_push_descriptor_set(struct kk_cmd_buffer *cmd,
                       struct kk_descriptor_state *desc,
                       const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   struct kk_push_descriptor_set *push_set =
      kk_cmd_push_descriptors(cmd, desc, set_layout, info->set);
   if (unlikely(push_set == NULL))
      return;

   kk_push_descriptor_set_update(push_set, info->descriptorWriteCount,
                                 info->pDescriptorWrites);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)) {
      kk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                             pPushDescriptorSetInfo);
   }
}

static void
kk_push_constants(UNUSED struct kk_cmd_buffer *cmd,
                  struct kk_descriptor_state *desc,
                  const VkPushConstantsInfoKHR *info)
{
   kk_descriptor_push_update(desc, info->offset, info->pValues, info->size);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushConstantsInfo->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT))
      kk_push_constants(cmd, &cmd->state.gfx.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      kk_push_constants(cmd, &cmd->state.cs.descriptors, pPushConstantsInfo);
}

void
kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.gfx.is_depth_stencil_dynamic &&
       cmd->state.gfx.depth_stencil_state)
      mtl_release(cmd->state.gfx.depth_stencil_state);
   cmd->state.gfx.depth_stencil_state = NULL;
   cmd->state.gfx.dynamic_ds_key.ops = UINT32_MAX;
}

static VkResult
kk_cmd_buffer_alloc_bo(struct kk_cmd_buffer *cmd, struct kk_cmd_bo **bo_out)
{
   VkResult result = kk_cmd_pool_alloc_bo(kk_cmd_buffer_pool(cmd), bo_out);
   if (result != VK_SUCCESS)
      return result;

   list_addtail(&(*bo_out)->link, &cmd->uploader.bos);
   return VK_SUCCESS;
}

struct kk_ptr
kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size_B, uint32_t alignment_B)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_uploader *uploader = &cmd->uploader;

   /* Specially handle large allocations owned by the command buffer, e.g. used
    * for statically allocated vertex output buffers with geometry shaders.
    */
   if (size_B > KK_CMD_BO_SIZE) {
      struct kk_bo *buffer = NULL;
      const VkResult result =
         kk_alloc_bo(dev, &cmd->vk.base, size_B, alignment_B, &buffer);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return (struct kk_ptr){0};
      }
      util_dynarray_append(&cmd->large_bos, buffer);

      return (struct kk_ptr){
         .gpu = buffer->gpu,
         .cpu = buffer->cpu,

         .buffer = buffer->map,
         .offset = 0u,
      };
   }

   assert(size_B <= KK_CMD_BO_SIZE);
   assert(alignment_B > 0);

   const uint32_t offset = align(uploader->offset, alignment_B);

   assert(offset <= KK_CMD_BO_SIZE);
   if (uploader->bo != NULL && size_B <= KK_CMD_BO_SIZE - offset) {
      uploader->offset = offset + size_B;

      return (struct kk_ptr){
         .gpu = uploader->bo->gpu + offset,
         .cpu = uploader->bo->cpu + offset,

         .buffer = uploader->bo->map,
         .offset = offset,
      };
   }

   struct kk_cmd_bo *bo;
   const VkResult result = kk_cmd_buffer_alloc_bo(cmd, &bo);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct kk_ptr){0};
   }

   /* Pick whichever of the current upload BO and the new BO will have more
    * room left to be the BO for the next upload.  If our upload size is
    * bigger than the old offset, we're better off burning the whole new
    * upload BO on this one allocation and continuing on the current upload
    * BO.
    */
   if (uploader->bo == NULL || size_B < uploader->offset) {
      uploader->bo = bo->bo;
      uploader->offset = size_B;
   }

   return (struct kk_ptr){
      .gpu = bo->bo->gpu,
      .cpu = bo->bo->cpu,

      .buffer = bo->bo->map,
      .offset = 0u,
   };
}

struct kk_ptr
kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   struct kk_ptr T = kk_pool_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return (struct kk_ptr){0};

   memcpy(T.cpu, data, size);
   return T;
}

static struct kk_ptr
kk_upload_descriptor_root_ptr(struct kk_cmd_buffer *cmd,
   const struct kk_root_descriptor_table *root, uint32_t size,
   struct kk_descriptor_state *dynamic_state)
{
   uint32_t dynamic_size = dynamic_state
      ? dynamic_state->dynamic_buffer_count * sizeof(struct kk_buffer_address) : 0;
   uint32_t dynamic_offset = ALIGN_POT(size, 16u);
   /* A changed table shares this allocation with the root. Later root uploads
    * retain its immutable address without recopying unused descriptor slots. */
   struct kk_ptr ptr = kk_pool_alloc(
      cmd, dynamic_size ? dynamic_offset + dynamic_size : size, 16u);
   if (unlikely(!ptr.gpu))
      return (struct kk_ptr){0};
   memcpy(ptr.cpu, root, size);
   struct kk_root_descriptor_table *snapshot = ptr.cpu;
   if (dynamic_size) {
      memcpy((uint8_t *)ptr.cpu + dynamic_offset,
             dynamic_state->dynamic_buffers, dynamic_size);
      snapshot->dynamic_buffers = ptr.gpu + dynamic_offset;
      dynamic_state->root.dynamic_buffers = snapshot->dynamic_buffers;
   }
   if (dynamic_state)
      dynamic_state->dynamic_buffers_dirty = false;
   snapshot->addr = ptr.gpu;
   return ptr;
}

uint64_t
kk_upload_descriptor_root_data(struct kk_cmd_buffer *cmd,
   const struct kk_root_descriptor_table *root, uint32_t size,
   struct kk_descriptor_state *dynamic_state)
{
   /* DGC supplies its descriptor-state copy even if clean, so its snapshot
    * never retains dynamic table storage owned by stateCommandBuffer. */
   return kk_upload_descriptor_root_ptr(cmd, root, size, dynamic_state).gpu;
}

uint64_t
kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);
   struct kk_root_descriptor_table *root = &desc->root;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && cmd->state.gfx.generated_root) {
      root->addr = cmd->state.gfx.generated_root;
      desc->root_dirty = false;
      return root->addr;
   }
   uint32_t size = offsetof(struct kk_root_descriptor_table, push) + desc->push_size;
   struct kk_ptr ptr = kk_upload_descriptor_root_ptr(
      cmd, root, size, desc->dynamic_buffers_dirty ? desc : NULL);
   if (!ptr.gpu) return 0u;
   kk_descriptor_root_apply_heap(desc, ptr.cpu);
   root->addr = ptr.gpu;
   desc->root_dirty = false;
   return ptr.gpu;
}

void
kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                     struct kk_descriptor_state *desc)
{
   /* DGC flushes a shallow descriptor-state copy into another command buffer.
    * Its uploads must not replace the live state's command-owned cache. */
   bool cache_upload = desc == &cmd->state.gfx.descriptors ||
                       desc == &cmd->state.cs.descriptors;
   u_foreach_bit(set_idx, desc->push_dirty) {
      struct kk_push_descriptor_set *push_set = desc->push[set_idx];
      uint32_t size = push_set->layout->non_variable_descriptor_buffer_size;
      uint64_t addr;
      /* Only unchanged live pushes can reuse an immutable upload. */
      if (cache_upload && push_set->uploaded_data &&
          push_set->uploaded_size == size &&
          !memcmp(push_set->uploaded_data, push_set->data, size)) {
         addr = push_set->uploaded_addr;
      } else {
         struct kk_ptr push_gpu = kk_pool_upload(
            cmd, push_set->data, size, KK_MIN_UBO_ALIGNMENT);
         if (unlikely(!push_gpu.gpu))
            return;
         addr = push_gpu.gpu;

         if (cache_upload) {
            push_set->uploaded_data = push_gpu.cpu;
            push_set->uploaded_addr = addr;
            push_set->uploaded_size = size;
         }
      }

      if (desc->root.sets[set_idx] != addr || desc->set_sizes[set_idx] != size) {
         desc->root.sets[set_idx] = addr;
         desc->set_sizes[set_idx] = size;
         desc->root_dirty = true;
      }
   }

   desc->push_dirty = 0;
}

void
kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                    bool pre_gfx, enum libkk_program idx, void *data,
                    size_t data_size)
{
   /* KK_WORKAROUND_19 */
   assert(grid.mode != KK_GRID_INDIRECT_LOCAL);

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   KK_PERF_ENCODER_SCOPE(dev, KK_PERF_ENCODER_STATE, state);
   struct kk_precompiled_shader *prog = kk_device_get_precompiled(dev, idx);
   if (unlikely(!prog)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_INVALID_SHADER_NV);
      return;
   }
   kk_dispatch_precompiled_shader(cmd, grid, pre_gfx, prog, data, data_size);
}

void
kk_dispatch_precompiled_shader(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                                bool pre_gfx, const struct kk_precompiled_shader *prog,
                                void *data, size_t data_size)
{
   KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_ENCODER_STATE, state);
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, encoder, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   struct kk_ptr data_gpu = kk_pool_upload(cmd, data, data_size, 8u);
   if (unlikely(!data_gpu.gpu))
      return;

   mtl_set_address(cmd->argument_table, data_gpu.gpu, KK_ARGUMENT_ROOT);
   mtl_compute_set_pipeline_state(encoder, prog->pipeline);

   struct mtl_size local_size = {
      .x = prog->info.workgroup_size[0],
      .y = prog->info.workgroup_size[1],
      .z = prog->info.workgroup_size[2],
   };

   {
      KK_PERF_ENCODER_SCOPE(kk_cmd_buffer_device(cmd), KK_PERF_ENCODER_DRAW, draw);
      if (grid.mode == KK_GRID_DIRECT)
         mtl_dispatch_threads(encoder, grid.size, local_size);
      else if (grid.mode == KK_GRID_INDIRECT_LOCAL)
         mtl_dispatch_threads_with_indirect_buffer(encoder, grid.addr);
      else
         mtl_dispatch_threadgroups_with_indirect_buffer(encoder, grid.addr,
                                                        local_size);
   }
   KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, encoder, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);

   /* Rebind the existing root. */
   mtl_set_address(cmd->argument_table, cmd->state.root_addr, KK_ARGUMENT_ROOT);
}

void
kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write)
{
   /* If we are mid render, queue the write for when we are done */
   if (cmd->metal.render)
      util_dynarray_append(&cmd->post_render_writes, write);
   else
      libkk_write_u32(cmd, kk_grid_1d(1), true, write.address, write.value);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR
                                     *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);

   struct kk_descriptor_state *desc =
      kk_get_descriptors_state(cmd, template->bind_point);
   if (!desc) return;
   struct kk_descriptor_set_layout *set_layout = vk_to_kk_descriptor_set_layout(
      pipeline_layout->set_layouts[pPushDescriptorSetWithTemplateInfo->set]);
   struct kk_push_descriptor_set *push_set = kk_cmd_push_descriptors(
      cmd, desc, set_layout, pPushDescriptorSetWithTemplateInfo->set);
   if (unlikely(push_set == NULL))
      return;

   kk_push_descriptor_set_update_template(
      push_set, set_layout, template,
      pPushDescriptorSetWithTemplateInfo->pData);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginConditionalRendering2EXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.address =
      pConditionalRenderingBegin->addressRange.address;
   cmd->state.cond_render.inverted = pConditionalRenderingBegin->flags &
                                     VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
   cmd->state.cond_render.enabled = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.enabled = false;
}

static enum mtl_store_action
kk_get_attachment_store_op(const struct kk_attachment *attachment,
                           bool force_store,
                           bool rendering_to_whole_framebuffer,
                           VkImageAspectFlags aspect)
{
   if (attachment->iview && aspect == VK_IMAGE_ASPECT_COLOR_BIT)
      force_store |= container_of(attachment->iview->vk.image,
                                   struct kk_image, vk)->writable_msaa != NULL;
   bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
      attachment, rendering_to_whole_framebuffer, aspect);
   force_store |=
      attachment->resolve_mode != VK_RESOLVE_MODE_NONE && !renderpass_resolve;

   force_store |= (attachment->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                   attachment->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                  attachment->store_op == VK_ATTACHMENT_STORE_OP_NONE;

   enum mtl_store_action store_action =
      force_store
         ? MTL_STORE_ACTION_STORE
         : vk_attachment_store_op_to_mtl_store_action(attachment->store_op);

   if (renderpass_resolve) {
      if (store_action == MTL_STORE_ACTION_STORE)
         store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
      else if (store_action == MTL_STORE_ACTION_DONT_CARE)
         store_action = MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   }

   return store_action;
}

void
kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool force_store)
{
   if (!cmd->metal.render)
      return;

   struct kk_rendering_state *render = &cmd->state.gfx.render;
   mtl_render_encoder *encoder = cs_get_render(cmd);

   /* The next segment continues with the tile contents. If the pass has to
    * end here after all, this recording is replayed without stitching. */
   if ((cmd->stitch.options & MTL_RENDER_ENCODER_SUSPENDING) && !force_store) {
      /* Metal still wants a resolve action where there is a resolve texture. */
      const bool whole = render->rendering_to_whole_framebuffer;
#define SUSPENDED_STORE(att, aspect)                                           \
   (kk_attachment_do_renderpass_resolve(att, whole, aspect)                    \
       ? MTL_STORE_ACTION_MULTISAMPLE_RESOLVE                                  \
       : MTL_STORE_ACTION_DONT_CARE)
      for (uint32_t i = 0; i < render->color_att_count; i++) {
         if (render->color_att[i].iview &&
             render->color_map[i] != MESA_VK_ATTACHMENT_UNUSED)
            mtl_render_set_color_store_action(encoder,
               SUSPENDED_STORE(&render->color_att[i], VK_IMAGE_ASPECT_COLOR_BIT),
               render->color_map[i]);
      }
      if (render->depth_att.iview)
         mtl_render_set_depth_store_action(encoder,
            SUSPENDED_STORE(&render->depth_att, VK_IMAGE_ASPECT_DEPTH_BIT));
      if (render->stencil_att.iview)
         mtl_render_set_stencil_store_action(encoder,
            SUSPENDED_STORE(&render->stencil_att, VK_IMAGE_ASPECT_STENCIL_BIT));
#undef SUSPENDED_STORE
      return;
   }

   const bool pass_continues = force_store;
   force_store |= render->force_attachment_store;

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      uint32_t logical_index = cmd->state.gfx.render.color_map[i];

      if (render->color_att[i].iview &&
          logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         enum mtl_store_action store_action = kk_get_attachment_store_op(
            &render->color_att[i], force_store,
            render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_COLOR_BIT);
         /* The tile kernel read the samples already. */
         if (render->tile_active &&
             render->color_att[i].resolve_mode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT &&
             render->color_att[i].store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
             (render->color_att[i].iview->vk.image->usage &
              VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT))
            store_action = MTL_STORE_ACTION_DONT_CARE;

         mtl_render_set_color_store_action(encoder, store_action,
                                           logical_index);
      }
   }
   enum mtl_store_action depth_store_action = MTL_STORE_ACTION_UNKNOWN;
   enum mtl_store_action stencil_store_action = MTL_STORE_ACTION_UNKNOWN;
   /* Metal skips the resolve of all but the first layer when a partial render
    * target is both stored and resolved. Contents that nobody wants after the
    * resolve are not stored. */
   const bool depth_force = pass_continues || (force_store &&
      !(render->depth_att.resolve_in_pass &&
        render->depth_att.store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE));
   const bool stencil_force = pass_continues || (force_store &&
      !(render->stencil_att.resolve_in_pass &&
        render->stencil_att.store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE));
   if (render->depth_att.iview) {
      depth_store_action = kk_get_attachment_store_op(
         &render->depth_att, depth_force,
         render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_DEPTH_BIT);
   }
   if (render->stencil_att.iview) {
      stencil_store_action = kk_get_attachment_store_op(
         &render->stencil_att, stencil_force,
         render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_STENCIL_BIT);
   }
   bool ds_resolve_dont_care =
      depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE ||
      stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   bool ds_store = depth_store_action == MTL_STORE_ACTION_STORE ||
                   stencil_store_action == MTL_STORE_ACTION_STORE;
   /* Metal does not allow combining MTL_STORE_ACTION_MULTISAMPLE_RESOLVE
    * (so resolve but don't care about the MS data) for depth/stencil with
    * MTL_STORE_ACTION_STORE for the other one of depth/stencil regardless of
    * whether it's the same texture or different ones. */
   bool ds_force_ms_store = ds_resolve_dont_care && ds_store;

   if (render->depth_att.iview) {
      if (depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
          ds_force_ms_store)
         depth_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

      if (render->depth_att.resolve_attached && depth_store_action == MTL_STORE_ACTION_STORE)
         depth_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
      mtl_render_set_depth_store_action(encoder, depth_store_action);
   }
   if (render->stencil_att.iview) {
      if (stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
          ds_force_ms_store)
         stencil_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

      if (render->stencil_att.resolve_attached && stencil_store_action == MTL_STORE_ACTION_STORE)
         stencil_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
      mtl_render_set_stencil_store_action(encoder, stencil_store_action);
   }
   /* Retain the final native setters for this physical pass. Repeated store
    * decisions overwrite the snapshot and are counted only at encoder close. */
   if (unlikely(kk_cmd_buffer_device(cmd)->perf != NULL)) {
      uint32_t stores[10];
      for (unsigned i = 0; i < ARRAY_SIZE(stores); ++i)
         stores[i] = UINT32_MAX;
      for (uint32_t i = 0; i < render->color_att_count; ++i) {
         uint32_t logical_index = render->color_map[i];
         if (render->color_att[i].iview && logical_index != MESA_VK_ATTACHMENT_UNUSED)
            stores[logical_index] = kk_get_attachment_store_op(
               &render->color_att[i], force_store,
               render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_COLOR_BIT);
      }
      if (render->depth_att.iview)
         stores[8] = depth_store_action;
      if (render->stencil_att.iview)
         stores[9] = stencil_store_action;
      kk_perf_render_stores(kk_cmd_buffer_device(cmd)->perf, encoder, stores);
   }
}

bool
kk_attachment_do_renderpass_resolve(const struct kk_attachment *attachment,
                                    bool rendering_to_whole_framebuffer,
                                    VkImageAspectFlags aspect)
{
   if (!rendering_to_whole_framebuffer && !attachment->resolve_in_pass)
      return false;

   if (attachment->resolve_mode == VK_RESOLVE_MODE_NONE ||
       !attachment->resolve_iview || !attachment->iview)
      return false;

   if (attachment->resolve_in_pass &&
       attachment->iview->vk.image->samples <= VK_SAMPLE_COUNT_1_BIT)
      return false;

   /* There appears to be a synchronization bug in Metal.
    * Producer barriers do not synchronize depth render pass resolves
    * properly, even when it's STAGE_ALL -> STAGE_ALL.
    * Force meta resolves for depth and stencil for now. */
   if (!(attachment->resolve_iview->vk.aspects & VK_IMAGE_ASPECT_COLOR_BIT) &&
       !attachment->resolve_in_pass)
      return false;

   /* Dynamic rendering doesn't allow different formats but the Mesa Vulkan
    * runtime does it anyway when emulating legacy render passes.
    * Just fall back to meta resolves instead of creating views on the fly. */
   if (attachment->vk_format != attachment->resolve_iview->vk.view_format)
      return false;

   if (attachment->flags &
       VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR)
      return false;

   enum pipe_format p_format = vk_format_to_pipe_format(attachment->vk_format);
   const struct kk_va_format *format_features = kk_get_va_format(p_format);

   if (!format_features->resolve)
      return false;

   /* From the spec:
    * The aspectMask of any image view specified for pDepthAttachment or
    * pStencilAttachment is ignored. Instead, depth attachments are
    * automatically treated as if VK_IMAGE_ASPECT_DEPTH_BIT was specified
    * for their aspect masks, and stencil attachments are automatically
    * treated as if VK_IMAGE_ASPECT_STENCIL_BIT was specified for their
    * aspect masks.
    *
    * That's why we have an extra parameter for what we use the attachment for.
    */

   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MIN_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MAX_BIT;

   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   } else {
      return attachment->resolve_mode == VK_RESOLVE_MODE_AVERAGE_BIT;
   }
}

/* VK_AMD_buffer_marker */
VKAPI_ATTR void VKAPI_CALL
kk_CmdWriteMarkerToMemoryAMD(VkCommandBuffer commandBuffer,
                             const VkMemoryMarkerInfoAMD *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct libkk_imm_write write;

   /* We accept breaking render passes here because this is a debugging tool.
    * Batching writes to execute them at the end of the render pass would defeat
    * the purpose. */
   struct mtl_compute_encoder *enc = cs_get_compute(cmd);

   enum mtl_stages marker_stages = vk_pipeline_stages_to_mtl_stages(
      pInfo->stage, true, dev->vk.enabled_features.conditionalRendering);
   marker_stages |= MTL_STAGE_DISPATCH; // The order between marker writes needs
                                        // to be preserved

   enum mtl_stages used_stages = mtl_compute_used_stages(enc);
   if (used_stages & marker_stages)
      KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, 
         enc, marker_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
         MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   KK_CMD_BARRIER(cmd, mtl_barrier_after_queue_stages, enc, marker_stages, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   write.value = pInfo->marker;
   write.address = pInfo->dstRange.address;
   kk_cmd_write(cmd, write);
}

void
kk_cmd_buffer_set_label(struct kk_cmd_buffer *cmd, const char *label)
{
   if (cmd->metal.cmd_buf)
      mtl_command_buffer_set_label(cmd->metal.cmd_buf, label);

   if (cmd->metal.compute)
      mtl_encoder_set_label(cmd->metal.compute, label);

   if (cmd->metal.render)
      mtl_encoder_set_label(cmd->metal.render, label);
}

/* VK_EXT_debug_utils */
VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                              const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);

   vk_common_CmdBeginDebugUtilsLabelEXT(_commandBuffer, pLabelInfo);

   if (cmd->metal.render)
      mtl_encoder_push_debug_group(cmd->metal.render, pLabelInfo->pLabelName);
   else if (cmd->metal.compute)
      mtl_encoder_push_debug_group(cmd->metal.compute, pLabelInfo->pLabelName);
   else
      mtl_command_buffer_push_debug_group(cmd->metal.cmd_buf,
                                          pLabelInfo->pLabelName);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   vk_common_CmdEndDebugUtilsLabelEXT(_commandBuffer);

   if (cmd->metal.render)
      mtl_encoder_pop_debug_group(cmd->metal.render);
   else if (cmd->metal.compute)
      mtl_encoder_pop_debug_group(cmd->metal.compute);
   else
      mtl_command_buffer_pop_debug_group(cmd->metal.cmd_buf);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                               const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (pdev->settings.gpu_capture_enabled &&
       !pdev->settings.gpu_capture_immediately) {
      if (strcmp(pLabelInfo->pLabelName, "capture-marker,begin_capture") == 0) {
         mtl_start_gpu_capture(dev->mtl_handle, pdev->settings.gpu_capture_dir);
         return;
      }

      if (strcmp(pLabelInfo->pLabelName, "capture-marker,end_capture") == 0) {
         mtl_stop_gpu_capture(dev->mtl_handle);
         return;
      }
   }

   /* We purposely don't call the common implementation here. It makes
    * debug regions that last until the next vkCmdInsertDebugUtilsLabelEXT()
    * or vkCmdBeginDebugUtilsLabelEXT() call.
    * The Metal debug signpost does not need this, and it interferes
    * with propagating the begin/end debug regions to all of the
    * Metal command buffers and encoders. */
   if (cmd->metal.render)
      mtl_encoder_insert_debug_signpost(cmd->metal.render,
                                        pLabelInfo->pLabelName);

   if (cmd->metal.compute)
      mtl_encoder_insert_debug_signpost(cmd->metal.compute,
                                        pLabelInfo->pLabelName);
}

#include "kk_whole_pass.h"

/* Installed once for RT-enabled devices. Ordinary descriptor commands retain
 * their original handlers, with no RT branch or allocation. */
static VKAPI_ATTR void VKAPI_CALL
kk_rt_CmdBindDescriptorSets2KHR(VkCommandBuffer commandBuffer, const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   if (pBindDescriptorSetsInfo->stageFlags & KK_RT_STAGES) {
      struct kk_descriptor_state *rt = kk_rt_descriptors(cmd);
      if (rt) kk_bind_descriptor_sets(rt, pBindDescriptorSetsInfo);
   }
   kk_CmdBindDescriptorSets2KHR(commandBuffer, pBindDescriptorSetsInfo);
}

static VKAPI_ATTR void VKAPI_CALL
kk_rt_CmdPushDescriptorSet2KHR(VkCommandBuffer commandBuffer, const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   if (pPushDescriptorSetInfo->stageFlags & KK_RT_STAGES) {
      struct kk_descriptor_state *rt = kk_rt_descriptors(cmd);
      if (rt) kk_push_descriptor_set(cmd, rt, pPushDescriptorSetInfo);
   }
   kk_CmdPushDescriptorSet2KHR(commandBuffer, pPushDescriptorSetInfo);
}

static VKAPI_ATTR void VKAPI_CALL
kk_rt_CmdPushConstants2KHR(VkCommandBuffer commandBuffer, const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   if (pPushConstantsInfo->stageFlags & KK_RT_STAGES) {
      struct kk_descriptor_state *rt = kk_rt_descriptors(cmd);
      if (rt) kk_push_constants(cmd, rt, pPushConstantsInfo);
   }
   kk_CmdPushConstants2KHR(commandBuffer, pPushConstantsInfo);
}

void
kk_rt_descriptor_dispatch_init(struct kk_device *dev)
{
   dev->vk.dispatch_table.CmdBindDescriptorSets2KHR = kk_rt_CmdBindDescriptorSets2KHR;
   dev->vk.dispatch_table.CmdPushDescriptorSet2KHR = kk_rt_CmdPushDescriptorSet2KHR;
   dev->vk.dispatch_table.CmdPushConstants2KHR = kk_rt_CmdPushConstants2KHR;
}
