/* SPDX-License-Identifier: MIT
 * Included after the common queue commit helpers. */

/* Metal continues a render pass across command buffers only if its suspending
 * and resuming encoders are consecutive in one commit. */
#define KK_STITCH_MAX_CHAIN 32

/* Order whatever follows behind the attachment stores and resolves of the
 * chain: Metal's barriers do not cover depth/stencil resolves. */
static VkResult
kk_stitch_wait(struct kk_queue *queue)
{
   if (!queue->stitch_event) {
      queue->stitch_event = mtl_new_event(kk_queue_device(queue)->mtl_handle);
      if (!queue->stitch_event)
         return vk_error(queue, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   queue->stitch_value++;
   mtl_signal_event(queue->mtl_handle, queue->stitch_event, queue->stitch_value);
   mtl_wait_for_event(queue->mtl_handle, queue->stitch_event, queue->stitch_value);
   return VK_SUCCESS;
}

/* Whether the recording can be committed as it is, outside the ordinary path
 * that handles drawables, scenes, interlock and sparse accounting. */
static bool
kk_stitch_plain(struct kk_device *dev, const struct kk_cmd_buffer *cmd)
{
   return cmd->metal.cmd_buf && !cmd->submitted && !cmd->enqueue_commands &&
          !cmd->deferred_render_chain && !cmd->uses_indirect_mesh &&
          !cmd->drawable &&
          !cmd->submit_drawables.size && !cmd->temporal_records.size &&
          !cmd->interlock_segments && !cmd->scene_flights &&
          !cmd->scene_reserved_submission && !cmd->uses_sparse_buffers &&
          !(kk_sparse_residency_used(dev) & ~cmd->sparse_guarded);
}

static VkResult
kk_stitch_commit(struct kk_queue *queue, struct kk_cmd_buffer *cmd,
                 mtl_command_buffer **buffers, uint32_t count)
{
   struct kk_device *dev = kk_queue_device(queue);
   mtl_commit_options *options = mtl_new_commit_options();
   if (!options)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
   mtl_feedback_handler_callback callback = commit_callback;
   void *data = dev;
   if (unlikely(kk_commit_labels()))
      kk_commit_diag_begin(cmd, buffers, count, &callback, &data);
   if (unlikely(dev->perf))
      mtl_commit_options_add_tracked_feedback_handler(
         options, callback, data, kk_queue_gpu_range, dev->perf,
         kk_perf_frame_id(dev->perf), count, buffers);
   else
      mtl_commit_options_add_feedback_handler(options, callback, data);
   mtl_command_queue_commit(queue->mtl_handle, buffers, count, options);
   mtl_release(options);
   return VK_SUCCESS;
}

/* Submit the chain of command buffers that starts at commands[0]. *span
 * receives how many command buffers it covers. Without *stitched, nothing was
 * committed and the caller has to replay all of them without stitching. */
static VkResult
kk_stitch_submit(struct kk_queue *queue, struct vk_command_buffer **commands,
                 uint32_t count, uint32_t *span, bool *stitched)
{
   struct kk_device *dev = kk_queue_device(queue);
   struct kk_cmd_buffer *others[KK_STITCH_MAX_CHAIN];
   mtl_command_buffer *buffers[KK_STITCH_MAX_CHAIN];
   uint32_t chained = 0, other_count = 0;
   uint64_t serial = 0;
   struct kk_cmd_buffer *last = NULL;
   bool ok = true, open = true;

   *stitched = false;
   for (*span = 0; *span < count && *span < KK_STITCH_MAX_CHAIN && open; ++*span) {
      struct kk_cmd_buffer *cmd =
         container_of(commands[*span], struct kk_cmd_buffer, vk);
      ok &= kk_stitch_plain(dev, cmd);
      const bool recorded = cmd->chain_head || cmd->chain_tail;
      if (recorded)
         open = cmd->chain_tail;
      ok &= recorded == (cmd->stitch.starts_resumed || cmd->stitch.ends_suspended);
      if (!recorded) {
         /* Vulkan allows no action or synchronization between the segments,
          * so this one can follow the chain. */
         others[other_count++] = cmd;
         continue;
      }
      ok &= !cmd->stitch.violation && !cmd->stitch.fdm_mixed &&
            cmd->stitch.starts_resumed == (chained > 0);
      if (cmd->stitch.fdm_serial) {
         ok &= !serial || serial == cmd->stitch.fdm_serial;
         serial = cmd->stitch.fdm_serial;
      }
      if (!cmd->stitch.ends_suspended) {
         last = cmd;
         ok &= cmd->stitch.head_parts == 1;
      } else {
         ok &= cmd->native_submit.count == 1;
      }
      if (ok)
         buffers[chained] = cmd->native_submit.buffers[0];
      chained++;
   }
   /* Diagnostic: exercise the replay path. */
   static int fallback = -1;
   if (fallback < 0)
      fallback = debug_get_bool_option("KK_STITCH_FALLBACK", false);
   if (!ok || !last || chained < 2 || fallback) {
      kk_stitch_count(KK_STITCH_FALLBACK);
      return VK_SUCCESS;
   }

   kk_stitch_count(KK_STITCH_CHAIN);
   *stitched = true;
   VkResult result = kk_stitch_commit(queue, last, buffers, chained);
   if (result == VK_SUCCESS)
      result = kk_stitch_wait(queue);
   if (result == VK_SUCCESS && last->stitch.encoders > last->stitch.head_encoders)
      result = kk_stitch_commit(queue, last, last->native_submit.buffers + 1,
                                last->native_submit.count - 1);
   for (uint32_t i = 0; i < other_count && result == VK_SUCCESS; i++)
      result = kk_queue_commit(queue, others[i], commit_callback, dev);
   for (uint32_t i = 0; i < *span; i++)
      container_of(commands[i], struct kk_cmd_buffer, vk)->submitted = true;
   return result;
}
