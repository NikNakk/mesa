/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_query_pool.h"

#include "kosmickrisp/libkk/kk_query.h"

#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_query_table.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "util/log.h"
#include "vk_enum_to_str.h"

struct kk_query_report {
   uint64_t value;
};

uint16_t *
kk_pool_index_ptr(const struct kk_query_pool *pool)
{
   return (uint16_t *)((uint8_t *)pool->bo->cpu + pool->index_start);
}

static uint32_t
kk_reports_per_query(struct kk_query_pool *pool)
{
   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      return util_bitcount(pool->vk.pipeline_statistics);
   case VK_QUERY_TYPE_OCCLUSION:
   case VK_QUERY_TYPE_TIMESTAMP:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
      return 1;
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      return 2;
   default:
      UNREACHABLE("Unsupported query type");
   }
}

static uint32_t *
kk_query_available_map(struct kk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return (uint32_t *)pool->bo->cpu + query;
}

static uint64_t
kk_query_offset(struct kk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return pool->query_start + query * pool->query_stride;
}

static inline bool
kk_pool_is_oq(struct kk_query_pool *pool)
{
   return pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION;
}

static inline bool
kk_pool_is_ts(struct kk_query_pool *pool)
{
   return pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP;
}

/* The visibility slot of an occlusion query, or LIBKK_OQ_LOCAL* when its
 * report is in the pool. A slot never changes once taken. */
static inline uint16_t
kk_oq_slot(const struct kk_query_pool *pool, uint32_t query)
{
   return p_atomic_read(&kk_pool_index_ptr(pool)[query]);
}

static inline bool
kk_oq_slot_is_local(uint16_t slot)
{
   return slot >= LIBKK_OQ_LOCAL_VISIBLE;
}

static uint64_t
kk_query_report_addr(struct kk_device *dev, struct kk_query_pool *pool,
                     uint32_t query)
{
   if (kk_pool_is_oq(pool)) {
      uint16_t slot = kk_oq_slot(pool, query);
      if (!kk_oq_slot_is_local(slot))
         return dev->occlusion_queries.bo->gpu + slot * sizeof(uint64_t);
   }

   uint32_t index = query * kk_reports_per_query(pool);
   return pool->bo->gpu + pool->query_start + (index * sizeof(uint64_t));
}

static uint64_t
kk_query_available_addr(struct kk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return pool->bo->gpu + query * sizeof(uint32_t);
}

static struct kk_query_report *
kk_query_report_map(struct kk_device *dev, struct kk_query_pool *pool,
                    uint32_t query)
{
   if (kk_pool_is_oq(pool)) {
      uint16_t slot = kk_oq_slot(pool, query);
      if (!kk_oq_slot_is_local(slot))
         return (struct kk_query_report *)dev->occlusion_queries.bo->cpu + slot;
   }

   uint64_t *queries = (uint64_t *)(pool->bo->cpu + pool->query_start);
   uint32_t index = query * kk_reports_per_query(pool);

   return (struct kk_query_report *)&queries[index];
}

static void
host_zero_queries(struct kk_device *dev, struct kk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   for (uint32_t i = 0; i < num_queries; i++) {
      struct kk_query_report *reports =
         kk_query_report_map(dev, pool, first_index + i);

      /* Timestamp pools have no availability word: an unavailable query is
       * the sentinel sitting in the report, which the resolve overwrites. */
      uint64_t value = 0;
      if (kk_pool_is_ts(pool)) {
         value = set_available ? 0 : LIBKK_QUERY_UNAVAILABLE;
      } else {
         uint32_t *available = kk_query_available_map(pool, first_index + i);
         *available = set_available;
      }

      for (unsigned j = 0; j < kk_reports_per_query(pool); ++j) {
         reports[j].value = value;
      }
   }
}

#include "kk_timestamp_heaps.h"

/* Every out-of-memory pool creation leaves one line on standard error, so a
 * failure inside an application leaves a trace in its log. */
static VkResult
kk_query_pool_oom(struct kk_device *dev, const VkQueryPoolCreateInfo *info,
                  VkResult result, const char *reason)
{
   mesa_logw("kk: vkCreateQueryPool of %u %s queries failed: %s (%s)",
             info->queryCount, vk_QueryType_to_str(info->queryType), reason,
             vk_Result_to_str(result));
   return vk_error(dev, result);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateQueryPool(VkDevice device, const VkQueryPoolCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_query_pool *pool;
   VkResult result = VK_SUCCESS;

   /* Core statistics come from actual draw data, Poly stages, and
    * fragment execution. Additional statistic families are not exposed. */
   if (pCreateInfo->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS &&
       (pCreateInfo->pipelineStatistics == 0 ||
        (pCreateInfo->pipelineStatistics &
         ~(0x7ffu | VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT |
           VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT))))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   if (pCreateInfo->queryType == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
      result = kk_device_init_primitives_generated_lib(dev);
      if (result == VK_ERROR_OUT_OF_HOST_MEMORY ||
          result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
         return kk_query_pool_oom(dev, pCreateInfo, result,
                                  "primitives generated library");
      if (result != VK_SUCCESS)
         return result;
   }

   pool =
      vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return kk_query_pool_oom(dev, pCreateInfo, VK_ERROR_OUT_OF_HOST_MEMORY,
                               "pool object");

   /* VUID-VkQueryPoolCreateInfo-queryCount-02763: queryCount must be greater
    * than 0 */
   assert(pool->vk.query_count > 0);

   /* We place the availability, then index, and then data (if in this buffer).
    * Timestamp pools carry availability in the report itself, so they need no
    * availability array. */
   uint64_t availability_size = 0;
   uint64_t index_size = 0;
   if (!kk_pool_is_ts(pool)) {
      availability_size = (uint64_t)pool->vk.query_count * sizeof(uint32_t);
      if (kk_pool_is_oq(pool))
         index_size = sizeof(uint16_t) * pool->vk.query_count;
   }

   uint64_t index_start = align(availability_size, sizeof(struct kk_query_report));
   uint64_t bo_size =
      align(index_start + index_size, sizeof(struct kk_query_report));
   if (bo_size > UINT32_MAX) {
      kk_DestroyQueryPool(device, kk_query_pool_to_handle(pool), pAllocator);
      return kk_query_pool_oom(dev, pCreateInfo, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                               "report buffer over 4 GiB");
   }
   pool->index_start = index_start;

   uint32_t reports_per_query = kk_reports_per_query(pool);
   pool->query_stride = reports_per_query * sizeof(struct kk_query_report);
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      uint8_t offset = 0;
      u_foreach_bit(stat, pool->vk.pipeline_statistics) {
         pool->statistic_offsets[stat] = offset;
         offset += sizeof(struct kk_query_report);
      }
   }

   /* Occlusion pools keep local reports too: a query reports here until its
    * first begin takes a visibility slot, or for good if none is free. */
   pool->query_start = bo_size;
   bo_size += (uint64_t)pool->query_stride * pool->vk.query_count;

   if (bo_size > UINT32_MAX) {
      kk_DestroyQueryPool(device, kk_query_pool_to_handle(pool), pAllocator);
      return kk_query_pool_oom(dev, pCreateInfo, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                               "report buffer over 4 GiB");
   }
   result = kk_alloc_bo(dev, &dev->vk.base, bo_size, 8, &pool->bo);
   if (result != VK_SUCCESS) {
      kk_DestroyQueryPool(device, kk_query_pool_to_handle(pool), pAllocator);
      return kk_query_pool_oom(dev, pCreateInfo, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                               "report buffer");
   }

   if (kk_pool_is_oq(pool)) {
      /* Talos VR creates four pools of 16384, twice the visibility buffer.
       * Slots are taken on first begin, so only queries the application
       * uses hold one. */
      simple_mtx_init(&pool->oq.mutex, mtx_plain);
      uint16_t *remap_index = kk_pool_index_ptr(pool);
      for (unsigned i = 0; i < pool->vk.query_count; ++i)
         remap_index[i] = LIBKK_OQ_LOCAL;
   } else if (kk_pool_is_ts(pool)) {
      /* Timestamps are sampled into a Metal counter heap (one entry per query)
       * and resolved into `bo` after the GPU writes them. */
      result = kk_timestamp_alloc_heaps(dev, pool, pAllocator);
      if (result != VK_SUCCESS) {
         kk_DestroyQueryPool(device, kk_query_pool_to_handle(pool), pAllocator);
         return kk_query_pool_oom(dev, pCreateInfo, result,
                                  result == VK_ERROR_OUT_OF_HOST_MEMORY
                                     ? "timestamp chunk table"
                                     : "no free timestamp heap entries");
      }
   }

   if (pCreateInfo->flags & VK_QUERY_POOL_CREATE_RESET_BIT_KHR)
      host_zero_queries(dev, pool, 0, pool->vk.query_count, false);

   *pQueryPool = kk_query_pool_to_handle(pool);

   return result;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyQueryPool(VkDevice device, VkQueryPool queryPool,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   if (!pool)
      return;

   if (kk_pool_is_oq(pool) && pool->bo) {
      uint16_t *remap_index = kk_pool_index_ptr(pool);
      for (unsigned i = 0; i < pool->vk.query_count; ++i) {
         if (!kk_oq_slot_is_local(remap_index[i]))
            kk_query_table_remove(dev, &dev->occlusion_queries, remap_index[i]);
      }
      simple_mtx_destroy(&pool->oq.mutex);
   } else if (kk_pool_is_ts(pool)) {
      kk_timestamp_free_heaps(dev, pool, pAllocator);
   }

   if (pool->bo)
      kk_destroy_bo(dev, pool->bo);

   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
kk_ResetQueryPool(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
                  uint32_t queryCount)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   host_zero_queries(dev, pool, firstQuery, queryCount, false);
}

static void
emit_zero_queries(struct kk_cmd_buffer *cmd, struct kk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   const bool oq = kk_pool_is_oq(pool);
   uint64_t local = pool->bo->gpu + pool->query_start;

   struct libkk_reset_query_args info = {
      .availability = kk_pool_is_ts(pool) ? 0u : pool->bo->gpu,
      .results = oq ? dev->occlusion_queries.bo->gpu : local,
      .own_reports = local,
      .oq_index = oq ? pool->bo->gpu + pool->index_start : 0u,

      .first_query = first_index,
      .reports_per_query = kk_reports_per_query(pool),
      .set_available = set_available,
   };
   libkk_reset_query_struct(cmd, kk_grid_1d(num_queries), false, info);
}

static uint32_t
kk_mv_query_count(struct kk_cmd_buffer *cmd)
{
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   return render->view_mask ? util_bitcount(render->view_mask) : 1;
}

static enum mtl_stages
kk_query_stages(struct kk_query_pool *pool)
{
   enum mtl_stages stages = 0u;

   /* The resolveCounterHeap runs on the blit stage and it needs to be available
    * for the compute job to copy results to the bo. */
   if (kk_pool_is_ts(pool))
      stages |= MTL_STAGE_BLIT;

   /* kk_cmd_write executions for query availability, timestamps or
    * CopyQueryResults. */
   stages |= MTL_STAGE_DISPATCH;

   /* Occlusion queries */
   if (kk_pool_is_oq(pool))
      stages |= MTL_STAGE_FRAGMENT;

   return stages;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                     uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   assert(cmd->metal.render == NULL);

   /* A prior timestamp write may have a resolve still pending. Land it before
    * the reset zeroes the pool BO, otherwise the deferred resolve would clobber
    * the reset and leave the query spuriously available. */
   if (util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve) > 0)
      cs_end(cmd);

   /* The Vulkan spec section on vkCmdResetQueryPool states:
    * This command defines an execution dependency between other query commands
    * that reference the same query.
    *
    * The first synchronization scope includes all commands which reference
    * the queries in queryPool indicated by firstQuery and queryCount that
    * occur earlier in submission order.
    *
    * The second synchronization scope includes all commands which reference
    * the queries in queryPool indicated by firstQuery and queryCount that
    * occur later in submission order.
    *
    * The operation of this command happens after the first scope and happens
    * before the second scope. */

   struct mtl_compute_encoder *encoder = cs_get_compute(cmd);
   enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
   enum mtl_stages query_stages = kk_query_stages(pool);

   KK_CMD_BARRIER(cmd, mtl_barrier_after_queue_stages, encoder, query_stages, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   if (query_stages & used_stages) {
      KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, encoder, query_stages & used_stages,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   emit_zero_queries(cmd, pool, firstQuery, queryCount, false);

   if (query_stages & MTL_STAGES_ALL_COMPUTE_ENCODER) {
      KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, 
         encoder, MTL_STAGE_DISPATCH,
         query_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
         MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, encoder, MTL_STAGE_DISPATCH, query_stages,
                            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

typedef struct {
   VkPipelineStageFlags2 vk_flags;
   enum mtl_render_stages stage;
} StageMapping;

/* This table is sorted in reverse pipeline order so that we pick the latest
 * metal stage if given a mask of more than one vulkan stage */
static const StageMapping stage_lut[] = {
   {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
       VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
    MTL_RENDER_STAGE_TILE},

   {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
       VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
    MTL_RENDER_STAGE_FRAGMENT},

   {VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT, MTL_RENDER_STAGE_MESH},

   {VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT, MTL_RENDER_STAGE_OBJECT},

   {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
       VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
       VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
       VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
       VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
       VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
       VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
       VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
       VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    MTL_RENDER_STAGE_VERTEX},
};

static enum mtl_render_stages
kk_pipeline_stages_to_mtl_render_stage(VkPipelineStageFlags2 vk_flags)
{
   /* `stage` is a first synchronization scope, where TOP_OF_PIPE and NONE both
    * mean no stage of execution. */
   if (vk_flags == VK_PIPELINE_STAGE_2_NONE)
      return MTL_RENDER_STAGE_VERTEX;

   for (size_t i = 0; i < ARRAY_SIZE(stage_lut); ++i) {
      if (vk_flags & stage_lut[i].vk_flags) {
         return stage_lut[i].stage;
      }
   }

   /* There are currently no restrictions on non-renderpass stages being passed
    * to vkCmdWriteTimestamp*() in a renderpass, map them to the last stage */
   return MTL_RENDER_STAGE_TILE;
}

/* Adjacent native samples and query destinations can resolve as one range.
 * Reused relaxed/render samples must remain separate destination writes. */
static void
kk_queue_timestamp_resolve(struct kk_cmd_buffer *cmd, mtl_counter_heap *heap,
                           uint32_t index, struct kk_bo *bo, uint64_t dst_addr)
{
   if (util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve)) {
      struct kk_ts_resolve *last =
         util_dynarray_top_ptr(&cmd->ts_resolves, struct kk_ts_resolve);
      if (last->heap == heap && last->index + last->count == index &&
          last->dst_addr + last->count * sizeof(uint64_t) == dst_addr) {
         last->count++;
         return;
      }
   }
   struct kk_ts_resolve resolve = {
      .bo = bo, .heap = heap, .index = index, .count = 1, .dst_addr = dst_addr,
   };
   util_dynarray_append(&cmd->ts_resolves, resolve);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                      VkPipelineStageFlags2 stage, VkQueryPool queryPool,
                      uint32_t query)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(kk_pool_is_ts(pool) && pool->ts.chunks);

   uint32_t count = kk_mv_query_count(cmd);
   enum mtl_render_stages mtl_stage =
      kk_pipeline_stages_to_mtl_render_stage(stage);

   uint32_t heap_index;
   mtl_counter_heap *heap;

   if (cmd->metal.render) {
      /* Metal samples each render stage once per render encoder, and records
       * only a few samples per encoder; later writes stay 0. The first write
       * at a stage takes the sample, and later writes at that stage, from any
       * pool, resolve it again. Each query is written once per render pass,
       * so no later write in the encoder replaces that entry. */
      bool reused = false;
      util_dynarray_foreach(&cmd->ts_stage_map, struct kk_ts_stage_entry,
                            entry) {
         if (entry->stage == mtl_stage) {
            heap = entry->heap;
            heap_index = entry->index;
            reused = true;
            break;
         }
      }

      if (!reused) {
         /* A reused stage already carries its actual heap and local index.
          * Map a logical query only when a new native sample is needed. */
         heap = kk_timestamp_query_heap(pool, query, &heap_index);
         struct kk_ts_stage_entry entry = {.heap = heap,
                                           .stage = mtl_stage,
                                           .index = heap_index};
         util_dynarray_append(&cmd->ts_stage_map, entry);

         mtl_render_write_timestamp(cmd->metal.render, mtl_stage, heap,
                                    heap_index);
      }
   } else {
      if (!kk_cmd_count_ts_writes(cmd, count))
         return;
      /* EndRendering can close the render encoder without ordering it
       * against the next compute encoder. A timestamp that opens one must
       * wait for the requested graphics stages before its sample. */
      if (!cmd->metal.compute) {
         enum mtl_stages src = kk_barrier_stages(stage, true) &
                               cmd->closed_render_stages;
         if (src) {
            cmd->barrier.pending.after |= src;
            cmd->barrier.pending.before |= MTL_STAGE_DISPATCH;
         }
      }
      /* compute encoder active or nothing active. If the latter, the write will
       * create a new compute encoder.  The timestamp write needs compute work
       * in the encoder to trigger it.  Rewrite the low half of the sentinel the
       * report already holds, which leaves the query unavailable until the
       * resolve lands. */
      libkk_write_u32(cmd, kk_grid_1d(1), true,
                      kk_query_report_addr(dev, pool, query),
                      (uint32_t)LIBKK_QUERY_UNAVAILABLE);

      /* A compute encoder records only its first four relaxed timestamps, all
       * one value; later entries keep earlier contents. Without
       * precise_timestamps, every timestamp in the encoder reports its first
       * sample, so none is 0 or stale. A precise timestamp waits for the
       * encoder's earlier work and records its own time. */
      const bool precise = kk_device_physical(dev)->precise_timestamps;
      if (precise || !cmd->ts_compute_sampled) {
         heap = kk_timestamp_query_heap(pool, query, &heap_index);
         mtl_compute_write_timestamp(cmd->metal.compute, heap, heap_index,
                                     precise);
         if (!precise) {
            cmd->ts_compute_sample = (struct kk_ts_stage_entry){
               .heap = heap, .index = heap_index};
            cmd->ts_compute_sampled = true;
         }
      } else {
         heap = cmd->ts_compute_sample.heap;
         heap_index = cmd->ts_compute_sample.index;
      }
   }

   /* Resolve the Metal timestamp value to all multiview query indices so that
    * they all become available. */
   for (uint32_t i = 0; i < count; i++) {
      kk_queue_timestamp_resolve(cmd, heap, heap_index, pool->bo,
                                 kk_query_report_addr(dev, pool, query + i));
   }
}

/* Snapshot destinations only when the active query set changes. Older draws
 * retain their immutable table through the command pool, including after End. */
static void
kk_update_xfb_generated_reports(struct kk_cmd_buffer *cmd)
{
   uint64_t reports[POLY_MAX_VERTEX_STREAMS] = {0};
   bool active = false;
   for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; i++) {
      if (!cmd->state.gfx.xfb_query[i]) continue;
      reports[i] = cmd->state.gfx.xfb_query[i] + sizeof(uint64_t);
      active = true;
   }
   cmd->state.gfx.xfb_generated_counters = active ?
      kk_pool_upload(cmd, reports, sizeof(reports), 8).gpu : 0;
}

/* Give an occlusion query a visibility slot on its first begin. Its report
 * moves from the pool to the slot, which starts at zero, as a reset leaves
 * it. Nothing has counted into a query before its first begin, so no
 * submitted work loses a result. If the buffer is full the query stays local
 * and reports itself visible from then on: switching it later could leave
 * work already recorded reading the wrong report. */
static uint16_t
kk_oq_bind_slot(struct kk_device *dev, struct kk_query_pool *pool,
                uint32_t query)
{
   uint16_t slot = kk_oq_slot(pool, query);
   if (slot != LIBKK_OQ_LOCAL)
      return slot;

   simple_mtx_lock(&pool->oq.mutex);
   uint16_t *remap = &kk_pool_index_ptr(pool)[query];
   slot = *remap;
   if (slot == LIBKK_OQ_LOCAL) {
      uint32_t index;
      if (kk_query_table_add(dev, &dev->occlusion_queries, 0, &index) ==
          VK_SUCCESS) {
         slot = index;
      } else {
         static bool warned;
         if (!warned) {
            warned = true;
            mesa_logw("kk: visibility buffer full; queries that begin from "
                      "now without a slot report visible");
         }
         slot = LIBKK_OQ_LOCAL_VISIBLE;
      }
      p_atomic_set(remap, slot);
   }
   simple_mtx_unlock(&pool->oq.mutex);
   return slot;
}

static void
kk_begin_query(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
               uint32_t query, VkQueryControlFlags flags, uint32_t index)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      uint64_t addr = kk_query_report_addr(kk_cmd_buffer_device(cmd), pool, query);
      unsigned mask = pool->vk.pipeline_statistics;
      cmd->state.pipeline_statistics = addr;
      cmd->state.pipeline_statistics_flags = mask;
      cmd->state.pipeline_statistic_offsets = pool->statistic_offsets;
      cmd->state.compute_statistic = (mask & VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT) ?
         addr + pool->statistic_offsets[10] : 0;
      if (mask & VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT) {
         cmd->state.gfx.descriptors.root.draw.fragment_statistic =
            addr + pool->statistic_offsets[7];
         cmd->state.gfx.descriptors.root_dirty = true;
         cmd->state.gfx.dirty |= KK_DIRTY_FRAGMENT_STATISTICS;
      }
      return;
   }
   if (pool->vk.query_type == VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT) {
      cmd->state.gfx.mesh_primitives_query = kk_query_report_addr(kk_cmd_buffer_device(cmd), pool, query);
      return;
   }
   if (pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      cmd->state.gfx.xfb_query[index] = kk_query_report_addr(kk_cmd_buffer_device(cmd), pool, query);
      cmd->state.gfx.geometry_query_mask |= BITFIELD_BIT(POLY_MAX_VERTEX_STREAMS + index);
      kk_update_xfb_generated_reports(cmd);
      return;
   }
   if (pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
      cmd->state.gfx.primitives_query[index] = kk_query_report_addr(kk_cmd_buffer_device(cmd), pool, query);
      cmd->state.gfx.geometry_query_mask |= BITFIELD_BIT(index);
      return;
   }
   uint16_t slot = kk_oq_bind_slot(kk_cmd_buffer_device(cmd), pool, query);
   if (kk_oq_slot_is_local(slot))
      return;
   cmd->state.gfx.occlusion.mode = flags & VK_QUERY_CONTROL_PRECISE_BIT
                                      ? MTL_VISIBILITY_RESULT_MODE_COUNTING
                                      : MTL_VISIBILITY_RESULT_MODE_BOOLEAN;
   cmd->state.gfx.dirty |= KK_DIRTY_OCCLUSION;
   cmd->state.gfx.occlusion.index = slot;
   cmd->state.gfx.occlusion.counted = false;
}

static void
kk_end_query(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
             uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      cmd->state.compute_statistic = 0;
      cmd->state.pipeline_statistics = 0;
      cmd->state.pipeline_statistics_flags = 0;
      if (cmd->state.gfx.descriptors.root.draw.fragment_statistic) {
         cmd->state.gfx.descriptors.root.draw.fragment_statistic = 0;
         cmd->state.gfx.descriptors.root_dirty = true;
         cmd->state.gfx.dirty |= KK_DIRTY_FRAGMENT_STATISTICS;
      }
   } else if (pool->vk.query_type == VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT) {
      cmd->state.gfx.mesh_primitives_query = 0;
   } else if (pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      cmd->state.gfx.xfb_query[index] = 0;
      cmd->state.gfx.geometry_query_mask &= ~BITFIELD_BIT(POLY_MAX_VERTEX_STREAMS + index);
      kk_update_xfb_generated_reports(cmd);
   } else if (pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
      cmd->state.gfx.primitives_query[index] = 0;
      cmd->state.gfx.geometry_query_mask &= ~BITFIELD_BIT(index);
   } else if (kk_oq_slot(pool, query) == LIBKK_OQ_LOCAL_VISIBLE) {
      /* No visibility slot: report visible, before availability. Multiview
       * results are distributed across the views, so the first carries it. */
      uint64_t r = kk_query_report_addr(kk_cmd_buffer_device(cmd), pool, query);
      kk_cmd_write(cmd, (struct libkk_imm_write){r, 1});
      kk_cmd_write(cmd, (struct libkk_imm_write){r + 4, 0});
   } else {
      cmd->state.gfx.occlusion.mode = MTL_VISIBILITY_RESULT_MODE_DISABLED;
      cmd->state.gfx.occlusion.counted = false;
      cmd->state.gfx.dirty |= KK_DIRTY_OCCLUSION;
   }

   /* Make the query available. The Vulkan spec states:
    * If queries are used while executing a render pass instance that has
    * multiview enabled, the query uses N consecutive query indices in the
    * query pool (starting at query) where N is the number of bits set in the
    * view mask in the subpass the query is used in. How the numerical
    * results of the query are distributed among the queries is
    * implementation-dependent.
    * ...
    * Queries used with multiview rendering must not span subpasses, i.e.
    * they must begin and end in the same subpass.
    */
   uint64_t addr = kk_query_available_addr(pool, query);
   uint32_t count = kk_mv_query_count(cmd);
   for (uint32_t i = 0; i < count; i++) {
      kk_cmd_write(cmd, (struct libkk_imm_write){addr, true});
      addr += sizeof(uint32_t);
   }
}

static bool
kk_query_is_available(struct kk_device *dev, struct kk_query_pool *pool,
                      uint32_t query)
{
   if (kk_pool_is_ts(pool)) {
      /* The resolve of the sampled value is what makes the query available. */
      const struct kk_query_report *report =
         kk_query_report_map(dev, pool, query);
      return p_atomic_read((const uint64_t *)&report->value) !=
             LIBKK_QUERY_UNAVAILABLE;
   }

   uint32_t *available = kk_query_available_map(pool, query);
   return p_atomic_read(available) != 0;
}

#define KK_QUERY_TIMEOUT 2000000000ull

static VkResult
kk_query_wait_for_available(struct kk_device *dev, struct kk_query_pool *pool,
                            uint32_t query)
{
   uint64_t abs_timeout_ns = os_time_get_absolute_timeout(KK_QUERY_TIMEOUT);

   while (os_time_get_nano() < abs_timeout_ns) {
      if (kk_query_is_available(dev, pool, query))
         return VK_SUCCESS;

      VkResult status = vk_device_check_status(&dev->vk);
      if (status != VK_SUCCESS)
         return status;
   }

   /* The device still reports healthy, so this is a stall or a result that
    * never landed, not a lost device. Losing the device here takes every
    * later fence, semaphore and present with it. Report the query as not
    * ready instead; the application can skip it. */
   static bool warned;
   if (!warned) {
      warned = true;
      mesa_logw("kk: query %u not available after %.1f s; reporting "
                "VK_NOT_READY", query, KK_QUERY_TIMEOUT / 1e9);
   }
   return VK_NOT_READY;
}

static void
cpu_write_query_result(void *dst, uint32_t idx, VkQueryResultFlags flags,
                       uint64_t result)
{
   if (flags & VK_QUERY_RESULT_64_BIT) {
      uint64_t *dst64 = dst;
      dst64[idx] = result;
   } else {
      uint32_t *dst32 = dst;
      dst32[idx] = result;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetQueryPoolResults(VkDevice device, VkQueryPool queryPool,
                       uint32_t firstQuery, uint32_t queryCount,
                       size_t dataSize, void *pData, VkDeviceSize stride,
                       VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   VkResult status = VK_SUCCESS;
   bool timed_out = false;
   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t query = firstQuery + i;

      bool available = kk_query_is_available(dev, pool, query);

      /* After one timeout, do not wait again for each later query. */
      if (!available && (flags & VK_QUERY_RESULT_WAIT_BIT) && !timed_out) {
         VkResult wait = kk_query_wait_for_available(dev, pool, query);
         if (wait == VK_SUCCESS)
            available = true;
         else if (wait == VK_NOT_READY)
            timed_out = true;
         else
            return wait;
      }

      bool write_results = available || (flags & VK_QUERY_RESULT_PARTIAL_BIT);

      const struct kk_query_report *src = kk_query_report_map(dev, pool, query);
      assert(i * stride < dataSize);
      void *dst = (char *)pData + i * stride;

      uint32_t reports = kk_reports_per_query(pool);
      if (write_results) {
         for (uint32_t j = 0; j < reports; j++) {
            cpu_write_query_result(dst, j, flags, src[j].value);
         }
      }

      if (!write_results)
         status = VK_NOT_READY;

      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         cpu_write_query_result(dst, reports, flags, available);
   }

   return status;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyQueryPoolResultsToMemoryKHR(
   VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
   uint32_t queryCount, const VkStridedDeviceAddressRangeKHR *pDstRange,
   VkAddressCommandFlagsKHR dstFlags, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Timestamp results are resolved into the pool BO on a deferred command
    * buffer; make sure any pending resolve lands before this copy reads it.
    * This also gives VK_QUERY_RESULT_WAIT_BIT its meaning for timestamps. */
   if (util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve) > 0)
      cs_end(cmd);

   enum mtl_stages after_stages = kk_query_stages(pool);

   /* We have no way to check availability of query results, so always sync. */
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   KK_CMD_BARRIER(cmd, mtl_barrier_after_queue_stages, encoder, after_stages, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
   if (used_stages & after_stages)
      KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, 
         encoder, after_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
         MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   const bool oq = kk_pool_is_oq(pool);
   uint64_t local = pool->bo->gpu + pool->query_start;

   struct libkk_copy_queries_args args = {
      .availability = kk_pool_is_ts(pool) ? 0u : pool->bo->gpu,
      .results = oq ? dev->occlusion_queries.bo->gpu : local,
      .own_reports = local,
      .oq_index = oq ? pool->bo->gpu + pool->index_start : 0u,
      .dst_addr = pDstRange->address,
      .dst_stride = pDstRange->stride,
      .first_query = firstQuery,
      .flags = flags,
      .reports_per_query = kk_reports_per_query(pool),
   };
   libkk_copy_queries_struct(cmd, kk_grid_1d(queryCount), false, args);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, 
      cmd->metal.compute, MTL_STAGE_DISPATCH,
      enabled_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
      MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   KK_CMD_BARRIER(cmd, mtl_barrier_after_stages, cmd->metal.compute, MTL_STAGE_DISPATCH,
                            enabled_stages,
                            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginQuery(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
   uint32_t query, VkQueryControlFlags flags)
{
   kk_begin_query(commandBuffer, queryPool, query, flags, 0);
}
VKAPI_ATTR void VKAPI_CALL
kk_CmdEndQuery(VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query)
{
   kk_end_query(commandBuffer, queryPool, query, 0);
}
VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
   uint32_t query, VkQueryControlFlags flags, uint32_t index)
{
   kk_begin_query(commandBuffer, queryPool, query, flags, index);
}
VKAPI_ATTR void VKAPI_CALL
kk_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
   uint32_t query, uint32_t index)
{
   kk_end_query(commandBuffer, queryPool, query, index);
}
