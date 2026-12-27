/*
 * SPDX-License-Identifier: MIT
 */

/* hoist_unroll: rewrite index buffers before the render pass that draws them.
 *
 * Metal has no triangle fans, no 8-bit indices, and strips that always restart
 * at the highest index. Such draws need a compute kernel that writes a new
 * index buffer, and a compute kernel in the middle of a render pass splits it:
 * every attachment is stored and loaded again. Direct3D 9 has no primitive
 * restart, so each indexed 16-bit triangle strip that DXVK draws does this.
 *
 * Nothing can write an index buffer during the pass that draws it, so when the
 * pass starts, this reads ahead in the recorded commands and runs the kernels
 * of its direct draws first. The results are only a cache: a draw takes one
 * when everything that the kernel read from the command matches, and splits
 * the pass as usual otherwise.
 *
 * Included by kk_cmd_draw.c. */

#ifndef KK_UNROLL_AHEAD_H
#define KK_UNROLL_AHEAD_H

/* Larger draws keep the shared heap; their pass has other costs. */
#define KK_UNROLL_AHEAD_MAX_INDICES (1u << 20)

struct kk_unrolled_ahead {
   struct kk_addr_range index_buffer;
   VkDrawIndexedIndirectCommand draw;
   enum mesa_prim prim;
   uint32_t restart_index;
   uint8_t index_buffer_el_size_B;
   bool restart, flatshade_first, emulate_flatshade_last;

   uint64_t out_draw;
   struct kk_addr_range out_indices;
};

/* The state that decides whether and how a draw is unrolled. */
struct kk_unroll_ahead_state {
   struct kk_shader *vs, *fs;
   struct kk_addr_range index;
   uint32_t restart_index;
   VkPrimitiveTopology topology;
   VkProvokingVertexModeEXT provoking;
   uint8_t bytes_per_index;
   bool restart, conditional;
};

static struct kk_unrolled_ahead
kk_unroll_ahead_key(const struct kk_draw_command *data, bool emulate_flatshade_last)
{
   return (struct kk_unrolled_ahead){
      .index_buffer = data->index_buffer,
      .draw = data->indexed_draws[0],
      .prim = data->prim,
      /* The value that the kernel gets */
      .restart_index = data->restart ? data->restart_index : UINT32_MAX,
      .index_buffer_el_size_B = data->index_buffer_el_size_B,
      .restart = data->restart,
      .flatshade_first = data->flatshade_first,
      .emulate_flatshade_last = emulate_flatshade_last,
   };
}

static const struct kk_unrolled_ahead *
kk_unroll_ahead_find(const struct kk_cmd_buffer *cmd,
                     const struct kk_unrolled_ahead *key)
{
   util_dynarray_foreach(&cmd->unrolled_ahead, struct kk_unrolled_ahead, it) {
      if (it->index_buffer.addr == key->index_buffer.addr &&
          it->index_buffer.range == key->index_buffer.range &&
          !memcmp(&it->draw, &key->draw, sizeof(key->draw)) &&
          it->prim == key->prim && it->restart_index == key->restart_index &&
          it->index_buffer_el_size_B == key->index_buffer_el_size_B &&
          it->restart == key->restart &&
          it->flatshade_first == key->flatshade_first &&
          it->emulate_flatshade_last == key->emulate_flatshade_last)
         return it;
   }
   return NULL;
}

static bool
kk_unroll_ahead_direct(const struct kk_draw_command *data)
{
   return data->indexed && !data->indirect && data->draw_count == 1u &&
          !data->predicate_count &&
          data->indexed_draws[0].indexCount <= KK_UNROLL_AHEAD_MAX_INDICES;
}

/* Points the draw at a result from before the pass, if there is one. */
static bool
kk_unroll_ahead_use(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                    bool emulate_flatshade_last)
{
   if (!cmd->unrolled_ahead.size || !kk_unroll_ahead_direct(data))
      return false;
   const struct kk_unrolled_ahead key =
      kk_unroll_ahead_key(data, emulate_flatshade_last);
   const struct kk_unrolled_ahead *result = kk_unroll_ahead_find(cmd, &key);
   if (!result)
      return false;

   KK_PASS_TRACE(cmd, "UNROLLED ahead prim%d count%u", data->prim,
                 data->indexed_draws[0].indexCount);
   kk_set_unrolled_draw(cmd, data, u_decomposed_prim(data->prim), result->out_draw,
                        result->out_indices);
   return true;
}

static void
kk_unroll_ahead_draw(struct kk_cmd_buffer *cmd,
                     const struct kk_unroll_ahead_state *state,
                     const struct vk_cmd_draw_indexed *draw)
{
   if (!state->vs || state->conditional || !draw->index_count ||
       !draw->instance_count || !state->bytes_per_index ||
       state->vs->info.has_geometry || state->vs->vk.stage != MESA_SHADER_VERTEX ||
       (state->fs && state->fs->info.fs.emulates_per_vertex_inputs))
      return;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(state->topology),
      .index_buffer = state->index,
      .restart_index = state->restart_index,
      .index_buffer_el_size_B = state->bytes_per_index,
      .indexed = true,
      .restart = state->restart,
      .flatshade_first =
         state->provoking == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
      .draw_count = 1,
      .indexed_draws[0] =
         {
            .indexCount = draw->index_count,
            .instanceCount = draw->instance_count,
            .firstIndex = draw->first_index,
            .vertexOffset = draw->vertex_offset,
            .firstInstance = draw->first_instance,
         },
   };
   const bool flat = !data.flatshade_first && state->fs &&
                     state->fs->info.fs.uses_flat_varyings;
   if (data.prim == MESA_PRIM_PATCHES || mesa_prim_has_adjacency(data.prim) ||
       !kk_unroll_ahead_direct(&data) ||
       !(data.prim == MESA_PRIM_TRIANGLE_FAN || requires_unroll_index_promotion(&data) ||
         requires_unroll_robustness(cmd, &data) ||
         requires_unroll_restart(cmd, &data) || flat))
      return;

   /* kk_draw_one_view always asks for this. */
   struct kk_unrolled_ahead result = kk_unroll_ahead_key(&data, true);
   if (kk_unroll_ahead_find(cmd, &result))
      return;

   /* A heap of its own. The shared heap starts over with each render pass and
    * each secondary command buffer, which the other unrolls of a pass outlive
    * no longer than one draw. */
   const uint32_t bytes = 3u * data.indexed_draws[0].indexCount * sizeof(uint32_t) + 16u;
   struct kk_ptr heap = kk_pool_alloc(cmd, sizeof(struct poly_heap) + bytes, 16u);
   struct kk_ptr out = kk_pool_alloc(cmd, sizeof(VkDrawIndexedIndirectCommand), 4u);
   if (unlikely(!heap.cpu || !out.gpu))
      return;
   const uint64_t base = heap.gpu + sizeof(struct poly_heap);
   *(struct poly_heap *)heap.cpu = (struct poly_heap){.base = base, .size = bytes};
   result.out_draw = out.gpu;
   result.out_indices = (struct kk_addr_range){.addr = base, .range = bytes};

   if (kk_dispatch_unroll(cmd, &data, true, heap.gpu, out.gpu))
      util_dynarray_append(&cmd->unrolled_ahead, result);
}

static void
kk_unroll_ahead_bind(struct kk_unroll_ahead_state *state, VkPipeline handle)
{
   VK_FROM_HANDLE(vk_pipeline, pipeline, handle);
   state->vs = state->fs = NULL;
   const struct vk_dynamic_graphics_state *dyn =
      pipeline ? vk_graphics_pipeline_get_dynamic_state(pipeline) : NULL;
   if (!dyn || pipeline->stages & ~(VK_SHADER_STAGE_VERTEX_BIT |
                                    VK_SHADER_STAGE_FRAGMENT_BIT))
      return;
   struct vk_shader *vs = vk_pipeline_get_shader(pipeline, MESA_SHADER_VERTEX);
   struct vk_shader *fs = vk_pipeline_get_shader(pipeline, MESA_SHADER_FRAGMENT);
   state->vs = vs ? container_of(vs, struct kk_shader, vk) : NULL;
   state->fs = fs ? container_of(fs, struct kk_shader, vk) : NULL;
   if (BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY))
      state->topology = dyn->ia.primitive_topology;
   if (BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE))
      state->restart = dyn->ia.primitive_restart_enable;
   if (BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_INDEX))
      state->restart_index = dyn->ia.primitive_restart_index;
   if (BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX))
      state->provoking = dyn->rs.provoking_vertex;
}

static void
kk_unroll_ahead_index(struct kk_unroll_ahead_state *state, VkBuffer handle,
                      VkDeviceSize offset, VkDeviceSize size, VkIndexType type)
{
   VK_FROM_HANDLE(vk_buffer, buffer, handle);
   const VkDeviceAddressRangeKHR range = vk_device_address_range(buffer, offset, size);
   state->index = (struct kk_addr_range){.addr = range.address, .range = range.size};
   state->bytes_per_index = vk_index_type_to_bytes(type);
   state->restart_index = vk_index_to_restart(type);
}

static void
kk_unroll_ahead_command(struct kk_cmd_buffer *cmd, struct kk_unroll_ahead_state *state,
                        const struct vk_cmd_queue_entry *e)
{
   switch (e->type) {
   case VK_CMD_BIND_PIPELINE:
      if (e->u.bind_pipeline.pipeline_bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
         kk_unroll_ahead_bind(state, e->u.bind_pipeline.pipeline);
      break;
   case VK_CMD_BIND_SHADERS_EXT:
      state->vs = state->fs = NULL;
      break;
   case VK_CMD_BIND_INDEX_BUFFER:
      kk_unroll_ahead_index(state, e->u.bind_index_buffer.buffer,
                            e->u.bind_index_buffer.offset, VK_WHOLE_SIZE,
                            e->u.bind_index_buffer.index_type);
      break;
   case VK_CMD_BIND_INDEX_BUFFER2:
      kk_unroll_ahead_index(state, e->u.bind_index_buffer2.buffer,
                            e->u.bind_index_buffer2.offset,
                            e->u.bind_index_buffer2.size,
                            e->u.bind_index_buffer2.index_type);
      break;
   case VK_CMD_BIND_INDEX_BUFFER3_KHR: {
      const VkBindIndexBuffer3InfoKHR *info = e->u.bind_index_buffer3_khr.info;
      state->index = (struct kk_addr_range){.addr = info->addressRange.address,
                                            .range = info->addressRange.size};
      state->bytes_per_index = vk_index_type_to_bytes(info->indexType);
      state->restart_index = vk_index_to_restart(info->indexType);
      break;
   }
   case VK_CMD_SET_PRIMITIVE_TOPOLOGY:
      state->topology = e->u.set_primitive_topology.primitive_topology;
      break;
   case VK_CMD_SET_PRIMITIVE_RESTART_ENABLE:
      state->restart = e->u.set_primitive_restart_enable.primitive_restart_enable;
      break;
   case VK_CMD_SET_PRIMITIVE_RESTART_INDEX_EXT:
      state->restart_index = e->u.set_primitive_restart_index_ext.primitive_restart_index;
      break;
   case VK_CMD_SET_PROVOKING_VERTEX_MODE_EXT:
      state->provoking = e->u.set_provoking_vertex_mode_ext.provoking_vertex_mode;
      break;
   case VK_CMD_BEGIN_CONDITIONAL_RENDERING_EXT:
   case VK_CMD_BEGIN_CONDITIONAL_RENDERING2_EXT:
      state->conditional = true;
      break;
   case VK_CMD_END_CONDITIONAL_RENDERING_EXT:
      state->conditional = false;
      break;
   case VK_CMD_DRAW_INDEXED:
      kk_unroll_ahead_draw(cmd, state, &e->u.draw_indexed);
      break;
   case VK_CMD_EXECUTE_COMMANDS:
      for (uint32_t i = 0; i < e->u.execute_commands.command_buffer_count; i++) {
         VK_FROM_HANDLE(vk_command_buffer, secondary,
                        e->u.execute_commands.command_buffers[i]);
         list_for_each_entry(struct vk_cmd_queue_entry, inner,
                             &secondary->cmd_queue.cmds, cmd_link)
            kk_unroll_ahead_command(cmd, state, inner);
      }
      break;
   default:
      break;
   }
}

/* Runs before the render encoder of the pass that starts at "begin". With
 * merge_passes the encoder may hold several passes. */
void
kk_unroll_ahead(struct kk_cmd_buffer *cmd, const struct vk_cmd_queue *queue,
                const struct vk_cmd_queue_entry *begin, uint32_t passes)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_unroll_ahead_state state = {
      .vs = cmd->state.shaders[MESA_SHADER_TESS_EVAL] || kk_geometry_shader(cmd)
               ? NULL : cmd->state.shaders[MESA_SHADER_VERTEX],
      .fs = cmd->state.shaders[MESA_SHADER_FRAGMENT],
      .index = cmd->state.gfx.index.gpu,
      .bytes_per_index = cmd->state.gfx.index.bytes_per_index,
      .restart_index = dyn->ia.primitive_restart_index,
      .topology = dyn->ia.primitive_topology,
      .provoking = dyn->rs.provoking_vertex,
      .restart = dyn->ia.primitive_restart_enable,
      .conditional = cmd->state.cond_render.enabled,
   };

   assert(!cmd->metal.render);
   cs_end(cmd);
   const struct kk_barrier_scope before = cmd->pending_barrier;
   cmd->unrolled_ahead.size = 0;

   for (const struct list_head *link = begin->cmd_link.next;
        passes && link != &queue->cmds; link = link->next) {
      const struct vk_cmd_queue_entry *e =
         container_of(link, struct vk_cmd_queue_entry, cmd_link);
      if (e->type == VK_CMD_END_RENDERING || e->type == VK_CMD_END_RENDERING2_KHR)
         passes--;
      else
         kk_unroll_ahead_command(cmd, &state, e);
   }

   if (!cmd->unrolled_ahead.size)
      return;
   /* The render encoder waits for the kernels and for what they waited for. */
   cs_end(cmd);
   cmd->pending_barrier.src |= before.src;
   cmd->pending_barrier.dst |= before.dst;
   cmd->pending_barrier.visibility =
      MAX2(cmd->pending_barrier.visibility, before.visibility);
}

#endif
