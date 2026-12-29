/*
 * SPDX-License-Identifier: MIT
 */

/* hoist_tess: run tessellation kernels before the render pass that draws them.
 *
 * Vulkan tessellation runs as compute kernels (vertex and control shaders, the
 * tessellator) that write the indices of an indirect draw. A Metal command
 * buffer has one encoder at a time, so kernels in the middle of a render pass
 * split it: each such draw stores every attachment and loads it again.
 *
 * Two command buffers can be recorded side by side. When a pass that draws
 * patches starts its encoder, this ends the native command buffer in front of
 * it and starts another for the pass. The kernels are recorded in a third one,
 * with an allocator of its own, which is submitted between the two:
 *
 *    [earlier encoders] [kernels] [render pass and later encoders]
 *
 * Vulkan lets nothing in a render pass write what a vertex or tessellation
 * shader of the same pass reads, unless a barrier in the pass says so. From
 * such a barrier on, draws split the pass as usual.
 *
 * The kernels wait for what the application's barriers before the pass name,
 * and for earlier draws that may still read the heap that they write to. The
 * vertex stage of the pass waits for the kernels. */

#include "kk_cmd_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_debug.h"
#include "kk_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

/* Stages that read what the kernels write: indices, draw arguments, control
 * shader outputs. */
#define KK_TESS_READERS                                                        \
   (MTL_STAGE_VERTEX | MTL_STAGE_OBJECTS | MTL_STAGE_MESH | MTL_STAGE_DISPATCH)

/* Called with no encoder open, right before the render encoder of a pass. */
void
kk_tess_ahead_open(struct kk_cmd_buffer *cmd)
{
   struct kk_tess_ahead *ahead = &cmd->tess_ahead;
   assert(!cmd->metal.render && !cmd->metal.compute && !ahead->open);

   mtl_command_buffer *next = kk_cmd_pool_get_cmd_buf(kk_cmd_buffer_pool(cmd));
   if (unlikely(!next))
      return; /* The draws split the pass. */

   mtl_end_command_buffer(cmd->metal.cmd_buf);
   util_dynarray_append(&cmd->mesh_command_buffers, cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = next;
   cmd->ts_writes = 0;
   cmd->encoders_in_part = 0;
   /* The ended part's commands stay in the shared allocator until reset. */
   mtl_begin_command_buffer(next, cmd->metal.allocator);
   if (cmd->vk.base.object_name)
      mtl_command_buffer_set_label(next, cmd->vk.base.object_name);

   ahead->open = true;
   ahead->position = util_dynarray_num_elements(&cmd->mesh_command_buffers,
                                                mtl_command_buffer *);
   /* The kernels read what the vertex stage of the pass waits for. Its first
    * draw clears the chain. */
   ahead->after = KK_TESS_READERS |
                  cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_VERTEX)];
   if (cmd->barrier.pending.before & MTL_STAGE_VERTEX)
      ahead->after |= cmd->barrier.pending.after;
}

mtl_compute_encoder *
kk_tess_ahead_encoder(struct kk_cmd_buffer *cmd)
{
   struct kk_tess_ahead *ahead = &cmd->tess_ahead;
   assert(ahead->open && ahead->routing);
   if (ahead->encoder)
      return ahead->encoder;

   ahead->encoder = mtl_new_compute_command_encoder(ahead->cmd_buf);
   if (unlikely(kk_cmd_buffer_device(cmd)->perf != NULL))
      kk_perf_add(kk_cmd_buffer_device(cmd)->perf, KK_PERF_COMPUTE_ENCODER_BEGIN, 0);
   if (cmd->vk.base.object_name)
      mtl_encoder_set_label(ahead->encoder, cmd->vk.base.object_name);
   KK_CMD_BARRIER(cmd, mtl_barrier_after_queue_stages, ahead->encoder,
                  ahead->after & kk_enabled_stages(kk_cmd_buffer_device(cmd)),
                  MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   mtl_compute_set_argument_table(ahead->encoder, cmd->argument_table);
   return ahead->encoder;
}

/* Internal compute work goes in front of the pass until kk_tess_ahead_end. */
bool
kk_tess_ahead_begin(struct kk_cmd_buffer *cmd)
{
   struct kk_tess_ahead *ahead = &cmd->tess_ahead;
   if (!ahead->open || ahead->blocked || !cmd->metal.render)
      return false;

   if (!ahead->cmd_buf) {
      struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);
      mtl_command_allocator *allocator = kk_cmd_pool_get_allocator(pool);
      if (unlikely(!allocator))
         return false;
      mtl_command_buffer *cmd_buf = kk_cmd_pool_get_cmd_buf(pool);
      if (unlikely(!cmd_buf)) {
         kk_cmd_pool_return_allocator(pool, allocator);
         return false;
      }
      util_dynarray_append(&cmd->mesh_allocators, allocator);
      mtl_begin_command_buffer(cmd_buf, allocator);
      ahead->cmd_buf = cmd_buf;
   }
   ahead->routing = true;
   return true;
}

void
kk_tess_ahead_end(struct kk_cmd_buffer *cmd)
{
   cmd->tess_ahead.routing = false;
}

/* A barrier in the pass. What it orders behind earlier draws of the pass can
 * no longer run in front of it. */
void
kk_tess_ahead_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages dst)
{
   if (dst & ~(MTL_STAGE_FRAGMENT | MTL_STAGE_TILE))
      cmd->tess_ahead.blocked = true;
}

/* The render encoder ended. */
void
kk_tess_ahead_close(struct kk_cmd_buffer *cmd)
{
   struct kk_tess_ahead *ahead = &cmd->tess_ahead;
   assert(!ahead->routing);
   if (ahead->encoder) {
      /* A barrier in the pass may name the stages that these kernels stand in
       * for, and its encoder cannot wait for them again. */
      KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, ahead->encoder, MTL_STAGE_DISPATCH,
                     kk_enabled_stages(kk_cmd_buffer_device(cmd)),
                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      mtl_end_encoding(ahead->encoder);
      mtl_release(ahead->encoder);
   }
   if (ahead->cmd_buf) {
      mtl_end_command_buffer(ahead->cmd_buf);
      struct util_dynarray *parts = &cmd->mesh_command_buffers;
      const uint32_t count = util_dynarray_num_elements(parts, mtl_command_buffer *);
      assert(ahead->position <= count);
      util_dynarray_append(parts, ahead->cmd_buf);
      mtl_command_buffer **part = util_dynarray_begin(parts);
      memmove(&part[ahead->position + 1], &part[ahead->position],
              (count - ahead->position) * sizeof(*part));
      part[ahead->position] = ahead->cmd_buf;
   }
   *ahead = (struct kk_tess_ahead){
      .wanted = ahead->wanted,
      .subpass = ahead->subpass,
   };
}
