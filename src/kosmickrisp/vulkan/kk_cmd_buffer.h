/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_CMD_BUFFER_H
#define KK_CMD_BUFFER_H 1
#include "gallium/include/pipe/p_defines.h"
#include "poly/geometry.h"

#include "kk_private.h"
#include "kk_perf.h"

#include "kk_descriptor_set.h"
#include "kk_image.h"
#include "kk_nir_lower_vbo.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kosmickrisp/libkk/kk_query.h"

#include "util/u_dynarray.h"

#include "kk_barrier.h"
#include "vk_command_buffer.h"
#include "vk_util.h"

#include <stdio.h>
#include <string.h>

struct kk_query_pool;
struct kk_rt_command_state;
struct kk_descriptor_state *kk_rt_descriptors(struct kk_cmd_buffer *cmd);

struct kk_root_descriptor_table {
   uint64_t addr;

   union {
      struct {
         /* Vertex input state */
         uint32_t buffer_strides[KK_MAX_VBUFS];
         uint64_t attrib_base[KK_MAX_ATTRIBS];
         uint32_t attrib_clamps[KK_MAX_ATTRIBS];
         uint64_t vertex_input;

         uint64_t fragment_statistic;
         float blend_constant[4];
         float clip_z_coeff;

         float viewport_z_range[KK_MAX_VIEWPORTS * 2];
         bool emulate_depth_clamp;
         bool emulate_viewport_z;
         uint8_t sample_mask;
         uint8_t alpha_to_coverage;
      } draw;
      struct {
         uint32_t base_group[3];
         /* KK_IMPLICIT_COMPACT: the application's group counts, and the rate
          * parameters of the foveated image the dispatch covers (0 when the
          * dispatch runs as recorded). */
         uint32_t compact_groups[3];
         uint64_t compact_params;
         /* Coordinates, not a lane map: a native load owns distribution. */
         uint16_t matrix_coordinates[64];
      } cs;
   };

   /* Descriptor set base addresses */
   union {
      uint64_t sets[KK_MAX_SETS];
      struct {
         uint64_t heap_resource, heap_sampler;
         uint64_t heap_embedded_samplers[MESA_ALL_SHADER_STAGES];
      };
   };

   /* Immutable dynamic buffer bindings, refreshed only when bindings change. */
   uint64_t dynamic_buffers;

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[KK_MAX_SETS];

   uint64_t sparse_state;
   /* Non-constant zero load used by the device-scope barrier workaround. */
   uint64_t device_barrier_zero;
   uint64_t fdm_rate_params;

   /* MTLResourceIDs of the multisampled attachments that a custom resolve's
    * input attachments read: colour by index, then depth, then stencil. */
   uint64_t custom_resolve_inputs[KK_MAX_RTS + 2];
   /* Resolve images that a tile kernel writes (tile_resolve). */
   uint64_t custom_resolve_outputs[KK_MAX_RTS];

   /* Client push constants: upload only the bound pipeline range. */
   uint8_t push[KK_MAX_PUSH_SIZE];

   /* VK_KHR_fragment_shading_rate state. Only quad-group fragment shaders
    * read it; their push range extends through this tail. */
   struct kk_root_fsr {
      /* MTLResourceID of the rate attachment, 0 without one. */
      uint64_t attachment;
      /* Dynamic pipeline rate in bits 0-3, combiner ops in 4-6 and 8-10. */
      uint32_t state;
      /* Multisampled fragments that write memory: a serial unique to the
       * draw and the per-fragment slots they run once across samples with. */
      uint32_t serial;
      uint64_t slots;
   } fsr;
};

#define KK_FSR_PUSH_SIZE (KK_MAX_PUSH_SIZE + sizeof(struct kk_root_fsr))
static_assert(offsetof(struct kk_root_descriptor_table, fsr) ==
                 offsetof(struct kk_root_descriptor_table, push) + KK_MAX_PUSH_SIZE,
              "the rate tail directly follows push constants");

static_assert(KK_MAX_SAMPLES <= 8, "dynamic sample mask fits the draw tail");

static_assert(2u + MESA_ALL_SHADER_STAGES <= KK_MAX_SETS,
              "embedded stage bindings fit the existing heap root union");
static_assert(sizeof(((struct kk_root_descriptor_table *)0)->sets) ==
                 KK_MAX_SETS * sizeof(uint64_t), "unchanged root union extent");

struct kk_descriptor_state {
   bool root_dirty;
   uint32_t push_size;
   struct kk_root_descriptor_table root;
   struct kk_buffer_address dynamic_buffers[KK_MAX_DYNAMIC_BUFFERS];
   uint32_t dynamic_buffer_count;
   bool dynamic_buffers_dirty;
   uint64_t heap_resource, heap_sampler;
   bool descriptor_heap;
   uint64_t heap_embedded_samplers[MESA_ALL_SHADER_STAGES];

   uint32_t set_sizes[KK_MAX_SETS];
   struct kk_descriptor_set *sets[KK_MAX_SETS];

   uint32_t push_dirty;
   struct kk_push_descriptor_set *push[KK_MAX_SETS];
};

/* Set bindings stay in CPU state. Heap aliases belong only to a snapshot. */
static inline void
kk_descriptor_root_apply_heap(const struct kk_descriptor_state *desc,
                              struct kk_root_descriptor_table *snapshot)
{
   if (desc->descriptor_heap) {
      snapshot->heap_resource = desc->heap_resource;
      snapshot->heap_sampler = desc->heap_sampler;
      memcpy(snapshot->heap_embedded_samplers, desc->heap_embedded_samplers,
             sizeof(snapshot->heap_embedded_samplers));
   }
}

static inline void
kk_descriptor_push_update(struct kk_descriptor_state *desc, uint32_t offset,
                           const void *data, size_t size)
{
   assert(offset <= KK_MAX_PUSH_SIZE && size <= KK_MAX_PUSH_SIZE - offset);
   if (size && memcmp(desc->root.push + offset, data, size)) {
      /* Keep inactive bytes for a later pipeline with a larger push range. */
      if (offset < desc->push_size) {
         size_t active_size = desc->push_size - offset;
         desc->root_dirty |= size <= active_size ||
            memcmp(desc->root.push + offset, data, active_size) != 0;
      }
      memcpy(desc->root.push + offset, data, size);
   }
}

/* The four adjacent GS/clip producers are the only Poly scratch reports. */
#define KK_GEOMETRY_STAT_FIRST PIPE_STAT_QUERY_GS_INVOCATIONS
#define KK_GEOMETRY_STAT_COUNT (PIPE_STAT_QUERY_C_PRIMITIVES - KK_GEOMETRY_STAT_FIRST + 1)
#define KK_GEOMETRY_QUERY_BITS \
   (VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)

struct kk_per_draw_data {
   uint32_t draw_id;
   uint32_t index_size;
   /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
   uint64_t vertex_outputs;

   /* Address of vertex param buffer if geom/tess is used, else 0 */
   uint64_t vertex_params;

   /* Address of tessellation param buffer if tessellation used, else 0 */
   uint64_t tess_params;

   uint64_t base_vertex_addr;
   uint64_t base_instance_addr;

   /* Address of geometry param buffer if a GS is used, else 0 */
   uint64_t geometry_params;

   /* Whether the last vertex of a primitive is its provoking vertex */
   uint32_t provoking_last;
   uint32_t rasterization_stream;

   /* PerVertexKHR emulation. Index buffer of the draw, 0 if non-indexed. */
   uint64_t per_vertex_index_addr;
   uint32_t per_vertex_index_size;
   uint32_t per_vertex_first_vertex;
   int32_t per_vertex_base_vertex;
   uint32_t per_vertex_topology;
   /* Number of index buffer elements. */
   uint32_t per_vertex_index_count;
   /* The original indirect command is drawn, so vertex IDs start at its first
    * vertex/index plus vertex offset. */
   uint32_t per_vertex_raw_indirect;
   /* Original indirect command of the draw, 0 for direct draws. */
   uint64_t per_vertex_indirect_addr;
   /* Heap the PerVertexKHR buffer is allocated from, 0 if unused. */
   uint64_t per_vertex_heap;
   /* Optional Poly multiview tail. Ordinary draws do not upload it. */
   uint64_t multiview_index;

   /* Only a statistics-enabled Poly pipeline consumes this optional tail. */
   uint64_t geometry_statistics[KK_GEOMETRY_STAT_COUNT];
};

struct kk_depth_stencil_record;

struct kk_attachment {
   VkRenderingAttachmentFlagsKHR flags;
   VkFormat vk_format;
   /* merge_passes: the format that this pass of the chain names, which can
    * differ in its transfer function from the attached one. */
   VkFormat pass_format;
   struct kk_image_view *iview;

   VkResolveModeFlagBits resolve_mode;
   struct kk_image_view *resolve_iview;

   VkImageLayout image_layout;
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkClearValue clear_value;

   /* Resolve depth or stencil with the pass's store action (ds_resolve). */
   bool resolve_in_pass;
   /* The render pass descriptor has the resolve texture. */
   bool resolve_attached;

   /* Implicit foveation: the application's resolve target, replaced for the pass
    * by the source's hidden foveated image. */
   struct kk_image_view *implicit_dst;
};

struct kk_rendering_state {
   bool layered_bc;
   uint32_t layered_bc_layer;
   uint32_t layered_bc_view_mask;
   bool attachmentless;
   bool msrtss;
   VkRenderingFlagBits flags;

   struct {
      VkExtent2D texel;
      bool pipeline_rate;
   } vrs_note;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   uint32_t samples;

   uint32_t color_att_count;
   struct kk_attachment color_att[KK_MAX_RTS];
   uint8_t color_map[KK_MAX_RTS];
   struct kk_attachment depth_att;
   struct kk_attachment stencil_att;
   struct kk_attachment fsr_att;

   bool ms_bresenham_lines;
   /* Barrier tracking to understand if we need to split render passes. */
   bool write_available;
   bool ds_write_available;
   bool storage_write_available;
   bool sample_locations_enable;
   uint32_t sample_locations_count;
   VkSampleLocationEXT sample_locations[KK_MAX_SAMPLES];
   bool force_attachment_store;
   bool writable_msaa_loaded;
   uint32_t writable_msaa_attachments;
   bool writable_msaa_inputs;
   bool rendering_to_whole_framebuffer;
   /* Suspend and resume the Metal render pass itself (stitch_passes). */
   bool stitch;
   /* Encoders started for this pass. Only the first can resume. */
   uint32_t encoders;
   /* tile_resolve: a custom resolve of this pass can run as a tile kernel.
    * Zero without one; every segment of the pass sets the same size. */
   uint8_t tile_px;
   bool tile_possible;  /* This is the segment that can resolve. */
   bool tile_active;    /* vkCmdBeginCustomResolveEXT was called. */
   bool tile_split;     /* A barrier was put off until the next draw. */
   struct kk_barrier_scope tile_split_scope;
   bool fdm_discard_depth;
   /* Shading-rate slot epoch of this render pass in the low byte; bit 8
    * marks it as assigned. */
   uint32_t fsr_epoch;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum kk_dirty {
   KK_DIRTY_VB = BITFIELD_BIT(0),
   KK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
   KK_DIRTY_FRAGMENT_STATISTICS = BITFIELD_BIT(2),
};

#include "kk_poly_layer_replay_types.h"
#include "kk_poly_retained_raster_types.h"

/* Canonical immutable native depth/stencil state; no references or bounds. */
struct kk_depth_stencil_key {
   uint32_t ops;
   uint32_t front_read, front_write, back_read, back_write;
};

struct kk_graphics_state {
   struct kk_poly_layer_replay_state layer_replay;
   struct kk_poly_retained_state poly_retained;
   struct kk_shader *shader;
   uint64_t mesh_primitives_query;
   uint64_t mesh_payloads, mesh_records, mesh_batch, mesh_slices;
   uint32_t mesh_payload_capacity;
   uint32_t amplification_view_mask;
   uint64_t mesh_native_batch, mesh_native_slices;
   uint64_t mesh_retained_outputs, mesh_retained_output_bytes;
   uint64_t mesh_per_draw_address;
   /* Zero mesh parameters shared by native draws while no query is active. */
   uint64_t mesh_idle_params;
   struct kk_mesh_retained_consumer mesh_retained_consumer;
   bool polygon_points;
   bool poly_replay_active;
   bool conservative;
   /* The coarse variant of a dynamic shading-rate pipeline is bound. */
   bool fsr_coarse;
   bool rasterizer_discard;
   uint64_t polygon_capture;
   struct kk_ptr interlock_capture;
   uint32_t interlock_source_view;
   uint32_t interlock_source_view_ordinal;
   struct kk_rendering_state render;


   struct {
      struct kk_image *density;
      bool carry;
   } fdm;

   bool seq_log;
   bool in_custom_resolve;
   struct {
      const struct kk_image_view *view;
      const struct kk_image_view *depth_view;
      VkRect2D area;
   } dump;
   struct kk_descriptor_state descriptors;
   struct kk_per_draw_data per_draw_data;
   uint32_t indirect_draw_id;
   bool dgc_icb;
   uint64_t dgc_linked_vs_buffer, dgc_linked_fs_buffer;
   uint64_t generated_root;
   uint64_t generated_heap_floor;
   struct kk_addr_range xfb[POLY_MAX_SO_BUFFERS];
   uint64_t xfb_offsets;
   uint64_t xfb_query[POLY_MAX_VERTEX_STREAMS];
   uint64_t xfb_generated_counters;
   uint64_t primitives_query[POLY_MAX_VERTEX_STREAMS];
   /* PG streams, followed by XFB streams; maintained at query Begin/End. */
   uint32_t geometry_query_mask;
   bool xfb_enabled;

   mtl_depth_stencil_state *depth_stencil_state;
   struct kk_depth_stencil_key dynamic_ds_key;
   mtl_render_pass_descriptor *render_pass_descriptor;
   bool is_depth_stencil_dynamic;
   bool is_cull_front_and_back;
   bool need_to_start_render_pass;
   bool encoder_dirty;
   uint8_t sampler_emulation;

   enum kk_dirty dirty;
   uint32_t pipeline_sample_count;

   struct {
      enum mtl_visibility_result_mode mode;

      /* If enabled, index of the current occlusion query in the occlusion heap.
       * There can only be one active at a time (hardware constraint).
       */
      uint16_t index;

      /* The active query has counted in an earlier encoder or may have done:
       * encoders started before it ends must add to its slot. */
      bool counted;
   } occlusion;

   /* Index buffer */
   struct {
      struct kk_addr_range gpu;
      uint8_t bytes_per_index;
      uint64_t null_addr;
      /* uint32 0, 1, 2, ... for PerVertexKHR emulated indirect draws. */
      struct kk_addr_range identity;
   } index;

   /* Vertex buffers */
   struct {
      struct kk_addr_range addr_range[KK_MAX_VBUFS];
   } vb;

   /* Tessellation state */
   struct {
      /* Grid buffer for when the draw is indirect */
      struct kk_ptr indirect_ptr;
      uint64_t out_draws_addr;
      struct kk_tess_info info;
      enum mesa_prim prim;
   } tess;

   /* Rasterization draw of the GS output */
   struct {
      struct kk_addr_range index;
      uint32_t index_count;
      uint32_t instance_count;
   } gs;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
};

struct kk_compute_state {
   struct kk_descriptor_state descriptors;
   mtl_compute_pipeline_state *bound_pipeline;
   bool matrix_coordinates_initialized;
};

struct kk_conditional_rendering_state {
   uint64_t address;
   bool inverted;
   bool enabled;
};

struct kk_encoder;

struct kk_uploader {
   /** List of kk_cmd_bo */
   struct list_head bos;

   /* Current addresses */
   struct kk_bo *bo;
   uint32_t offset;
};

/* A pending resolve of one timestamp counter-heap entry into a query pool BO.
 * Recorded by vkCmdWriteTimestamp2 and flushed on the GPU timeline at cs_end. */
struct kk_ts_resolve {
   struct kk_bo *bo;
   mtl_counter_heap *heap;
   uint32_t index;
   uint32_t count;
   uint64_t dst_addr;
};

struct kk_ts_stage_entry {
   mtl_counter_heap *heap;
   enum mtl_render_stages stage;
   uint32_t index;
};

struct kk_msrtss_image {
   VkImage image;
   VkDeviceMemory memory;
   struct kk_image_view *source;
   VkImageView view;
   VkSampleCountFlagBits samples;
   bool transient;
};

struct kk_whole_pass_state {
   bool suspended;
   VkRect2D area;
   uint32_t layers, view_mask, color_count;
   VkImageView colors[KK_MAX_RTS], depth, stencil;
   VkSampleCountFlagBits implicit_samples;
};

/* merge_passes, see kk_pass_merge.c. Valid while the commands are replayed. */
struct kk_merge_pass;
struct kk_pass_merge {
   const struct vk_cmd_queue *queue;
   struct util_dynarray passes; /* struct kk_merge_pass, in recorded order */
   struct util_dynarray chains; /* struct kk_merge_chain * */
   /* For hoist_tess: bool per subpass of render pass objects, in recorded
    * order. Their VkRenderingInfo exists only while they are replayed. */
   struct util_dynarray subpasses;
   struct kk_merge_pass *current;
   uint32_t next, next_subpass;
   bool planned;
   bool held; /* Between two passes of a chain, with the encoder open */
};

/* hoist_tess, see kk_tess_ahead.c. */
struct kk_tess_ahead {
   bool wanted;  /* The current pass draws patches */
   bool subpass; /* The current subpass of a render pass object does */
   bool open;    /* The render encoder starts its native command buffer */
   bool blocked; /* Kernels have to stay behind draws of this encoder */
   bool routing; /* Internal compute work goes to this encoder */
   bool uses_heap; /* This encoder has emptied the heap */
   uint32_t position; /* In mesh_command_buffers */
   enum mtl_stages after; /* What the kernels wait for */
   mtl_command_buffer *cmd_buf;
   mtl_compute_encoder *encoder;
};

/* A leased descriptor may be retained by suspended rendering or meta state. */
#define KK_RENDER_PASS_CACHE_SIZE 4
struct kk_render_pass_cache {
   mtl_render_pass_descriptor *descriptor;
   mtl_render_pass_attachment_descriptor *color[KK_MAX_RTS], *depth, *stencil;
   uint8_t color_mask;
   bool leased;
};

#include "kk_mesh_expand.h"

struct kk_cmd_buffer {
   struct vk_command_buffer vk;
   struct kk_queue *scene_queue;
   struct kk_scene_record *scene_records;
   struct kk_scene_flight *scene_flights;
   struct kk_scene_flight *scene_storage_flights;
   struct kk_scene_submission *scene_reserved_submission;
   struct kk_depth_stencil_record *depth_stencil_records;
   struct kk_interlock_segment *interlock_segments;
   struct kk_interlock_heap *interlock_heap;
   bool interlock_heap_active;
   bool interlock_heap_used;
   struct kk_whole_pass_state whole_pass;
   struct kk_pass_merge merge;
   /* hoist_unroll: struct kk_unrolled_ahead of the current render encoder */
   struct util_dynarray unrolled_ahead;
   struct kk_tess_ahead tess_ahead;
   /* KK_PASS_TRACE: draws since the last traced event, and those whose
    * fragment shader reads the attachment. */
   uint32_t trace_draws, trace_reads;
   /* stitch_passes: how this recording joins render passes suspended and
    * resumed in other command buffers. Metal wants the resuming encoder first
    * and the suspending encoder last. A recording that breaks this is
    * replayed without stitching at submission. */
   struct {
      uint32_t encoders;
      /* mtl_render_encoder_options of the open render encoder. */
      uint32_t options;
      bool starts_resumed;
      bool ends_suspended;
      bool violation;
      /* Native parts up to the end of the last resumed pass, 0 for none, and
       * the encoders in them. The rest waits for the whole chain. */
      uint32_t head_parts;
      uint32_t head_encoders;
      uint64_t fdm_serial;
      bool fdm_mixed;
   } stitch;
   bool no_stitch;
   /* From the recorded flags: whether the first render pass resumes and the
    * last one suspends. */
   bool chain_recorded, chain_head, chain_tail;
   /* Recorded at rendering/secondary enqueue, consumed without an End scan. */
   bool deferred_render_chain;
   bool uses_indirect_mesh;
   struct kk_mesh_pass *mesh_pass;
   const uint32_t *mesh_prepared_grid;
   uint32_t mesh_prepared_draw;
   /* Complete recording, including secondary queries, before native replay. */
   bool uses_occlusion_queries;
   bool transient_candidate;
   bool transient_preflight_done;
   bool transient_safe;

   struct {
      mtl_command_allocator *allocator;
      mtl_command_buffer *cmd_buf;
      mtl_render_encoder *render;
      mtl_compute_encoder *compute;
   } metal;
   struct kk_render_pass_cache render_pass_cache[KK_RENDER_PASS_CACHE_SIZE];
   mtl_argument_table *compute_bound_table;
   /* The open render encoder writes occlusion results. */
   bool encoder_occlusion;
   /* Stages of render encoders already closed in this command buffer. A
    * timestamp that opens a compute encoder waits for only these. */
   enum mtl_stages closed_render_stages;
   /* Recorded once, immutable until reset. Ordinary commands use the inline
    * native handle; split Mesh commands use the existing parts allocation. */
   struct {
      mtl_command_buffer **buffers;
      uint32_t count;
   } native_submit;
   /* KK_COMMIT_LABELS diagnostic: a short summary of each encoder recorded. */
   char diag_passes[1536];
   uint32_t diag_passes_len, diag_encoders;
   struct util_dynarray mesh_command_buffers;
   struct util_dynarray mesh_allocators;
   uint32_t mesh_batches_in_part, mesh_draws_in_part;
   /* Nonzero only in a submit-owned, bounded Task/Mesh continuation. */
   struct {
      bool active;
      uint32_t groups, base, draw, maximum;
      struct kk_mesh_exact_batch exact;
   } mesh_chunk;
   VkBuffer zero_image_upload; /* Meta-owned; valid until command-buffer reset. */
   /* Pending timestamp resolves (struct kk_ts_resolve), flushed at cs_end. */
   bool writable_msaa_meta;
   uint32_t writable_msaa_render_attachments;
   uint32_t writable_msaa_render_writes;
   uint32_t writable_msaa_draw_writes;
   struct util_dynarray msrtss_images;
   struct util_dynarray ts_resolves;
   /* Timestamps already sampled by the current render encoder. (struct
    * kk_ts_stage_entry). */
   struct util_dynarray ts_stage_map;
   /* The current compute encoder's relaxed timestamp sample, which every
    * timestamp written in that encoder reports while precise_timestamps is
    * off. */
   struct kk_ts_stage_entry ts_compute_sample;
   bool ts_compute_sampled;
   /* Timestamp destinations recorded in the current native command buffer. */
   uint32_t ts_writes;
   /* Render and compute encoders created in the current native command buffer. */
   uint32_t encoders_in_part;
   /* Deferred writes due to being mid render encoder */
   struct util_dynarray post_render_writes;

   void *drawable;
   struct util_dynarray submit_drawables;
   /* Temporal frames forwarded between native parts (struct kk_temporal_record *), freed at reset. */
   struct util_dynarray temporal_records;
   mtl_argument_table *argument_table;
   mtl_argument_table *mesh_table;

   struct {
      struct kk_graphics_state gfx;
      struct kk_compute_state cs;
      struct kk_rt_command_state *rt;
      uint64_t compute_statistic;
      uint64_t pipeline_statistics;
      const uint8_t *pipeline_statistic_offsets;
      VkQueryPipelineStatisticFlags pipeline_statistics_flags;
      struct kk_conditional_rendering_state cond_render;
      struct kk_shader *shaders[MESA_ALL_SHADER_STAGES];
      /* Address of the binding 0 for when compute dispatches modify it.
       * We are trying to be nice to ourselves. */
      uint64_t root_addr;
      mtl_argument_table *root_table;
      /* Only tracks graphics shaders since compute is always bound for now. */
      uint32_t dirty_shaders;
   } state;

   struct kk_uploader uploader;

   /* Owned large BOs */
   struct util_dynarray large_bos;
   struct util_dynarray fdm_params;
   const struct list_head *fdm_scan_head;
   const struct list_head *fdm_scan_next;
   VkOffset2D fdm_offsets[8];
   struct util_dynarray dgc_commands;

   /* Does the command buffer use the geometry heap? */
   bool uses_heap;
   /* Set at vkBeginCommandBuffer. One-time-submit buffers skip command
    * enqueueing in the trampolines since they can never be replayed. */
   const struct vk_device_dispatch_table *record_dispatch;
   bool scene_native_tail;
   bool enqueue_commands;
   bool one_time_submit;
   uint32_t sparse_guarded;
   bool uses_sparse_buffers;
   /* Metal command buffers are single-shot: a resubmission must re-record
    * by replaying the enqueued commands (see rerecord_cmd_buffer). */
   bool submitted;

   struct {
      struct {
         enum mtl_stages before;
         enum mtl_stages after;
      } pending;
      enum mtl_stages needs_consumer_barrier[10];
      enum mtl_stages chained_stages[10];
   } barrier;
};

VK_DEFINE_HANDLE_CASTS(kk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops kk_cmd_buffer_ops;

static inline struct kk_device *
kk_cmd_buffer_device(struct kk_cmd_buffer *cmd)
{
   return (struct kk_device *)cmd->vk.base.device;
}

static inline struct kk_cmd_pool *
kk_cmd_buffer_pool(struct kk_cmd_buffer *cmd)
{
   return (struct kk_cmd_pool *)cmd->vk.pool;
}

static inline struct kk_descriptor_state *
kk_get_descriptors_state(struct kk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmd->state.cs.descriptors;
   case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR:
      return kk_rt_descriptors(cmd);
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void cs_start_render(struct kk_cmd_buffer *cmd);
enum kk_stitch_stat {
   KK_STITCH_CHAIN,
   KK_STITCH_FALLBACK,
   KK_STITCH_TILE_RESOLVE,
   KK_STITCH_SEPARATE_RESOLVE,
   KK_STITCH_STAT_COUNT,
};
void kk_stitch_count(enum kk_stitch_stat stat);
void kk_cmd_record_render_chain(struct kk_cmd_buffer *cmd, VkRenderingFlags flags);
bool kk_commit_labels(void);
void kk_diag_note_encoder(struct kk_cmd_buffer *cmd, void *encoder, bool render);
mtl_render_encoder *cs_get_render(struct kk_cmd_buffer *cmd);
void kk_cmd_buffer_apply_view_mask(struct kk_cmd_buffer *cmd);
uint32_t kk_mesh_rendering_chain_length(struct kk_cmd_buffer *, struct vk_command_buffer **, uint32_t, bool);
void kk_mesh_execute_command_buffers(struct vk_command_buffer **, uint32_t,
   VkCommandBuffer, const struct vk_device_dispatch_table *);
void kk_mesh_execute_command_queue(struct vk_cmd_queue *, VkCommandBuffer,
   const struct vk_device_dispatch_table *);
mtl_compute_encoder *cs_get_compute(struct kk_cmd_buffer *cmd);
mtl_compute_encoder *cs_get_compute_for_dispatch(struct kk_cmd_buffer *cmd);
/* Internal implementation boundaries retain their ordering contract. */
void kk_cmd_buffer_end_native_recording(struct kk_cmd_buffer *cmd);
void cs_end(struct kk_cmd_buffer *cmd);
void cs_end_unordered(struct kk_cmd_buffer *cmd);
void kk_cmd_pipeline_barriers(struct kk_cmd_buffer *cmd, uint32_t count,
                              const VkDependencyInfo *dependencies);
bool kk_mesh_split_command_buffer(struct kk_cmd_buffer *cmd);
bool kk_cmd_count_ts_writes(struct kk_cmd_buffer *cmd, uint32_t writes);
VkResult kk_cmd_buffer_defer_native_recording(struct kk_cmd_buffer *cmd);
VkResult kk_cmd_buffer_record_occlusion_query(struct kk_cmd_buffer *cmd);
VkResult kk_cmd_buffer_resume_native_recording(struct kk_cmd_buffer *cmd);
void kk_cmd_bind_compute_arguments(struct kk_cmd_buffer *cmd,
   mtl_compute_encoder *encoder, mtl_argument_table *table);
void kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd,
                                        uint64_t addr);

/**
 * Emits a simple pipeline barrier with Metal stage flags
 * It takes care of Metal barrier types and works both with or without an active
 * compute encoder. It must not be called with an active render encoder (inside
 * a render pass). It also does not follow the rules for Vulkan execution
 * dependency chains.
 */
void kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
                    enum mtl_stages before_stages);

/**
 * Turns a single MTLStage into an index.
 */
static inline uint
mtl_stage_to_index(enum mtl_stages stage)
{
   assert(__builtin_popcount(stage) == 1u);
   uint index = ffs(stage) - 1u;
   /* The MTLStage bit mask has a large gap. MTL_STAGE_RESOURCE_STATE is bit 27
    * and there are no entries for bits 5-26. So subtract those 21 bits. */
   if (index >= 26u)
      index -= 21;
   return index;
}

/**
 * There has been work for the given Metal stage.
 * Clear the mask of stages we'd otherwise have to wait for in the next barrier.
 */
static inline void
kk_cmd_barrier_chain_clear_stage(struct kk_cmd_buffer *cmd,
                                 enum mtl_stages stage)
{
   /* We have seen work for the given stage.
    * Clear the mask of stages which we'd have to wait for otherwise. */
   uint index = mtl_stage_to_index(stage);
   cmd->barrier.chained_stages[index] = 0u;
}

/**
 * Add `after_stages` to the mask of stages a future barrier, that waits for
 * `before_stages` will also need to wait for.
 * Also returns the mask of additional stages the current barrier
 * (`after_stages` -> `before_stages`) also needs to wait for.
 */
enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages);

static inline void
kk_cmd_buffer_invalidate_gfx_encoder(struct kk_cmd_buffer *cmd)
{
   /* Native encoder state is fresh; Vulkan state and uploaded data survive. */
   cmd->state.gfx.encoder_dirty = true;
   cmd->uses_heap = false;
}

static void
kk_cmd_buffer_dirty_all_gfx(struct kk_cmd_buffer *cmd)
{
   /* Ensure we flush all graphics state */
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
   cmd->state.dirty_shaders = ~0u;
   cmd->state.gfx.dirty = ~0u;
   cmd->state.gfx.descriptors.root_dirty = true;

   /* We just flushed out the heap use. If we want to use it again, we'll need
    * to queue a free for it again.
    */
   cmd->uses_heap = false;
}

void kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd);

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil);

mtl_depth_stencil_state *
kk_update_dynamic_ds_state(struct kk_device *device,
                           const struct vk_depth_stencil_state *ds,
                           bool has_depth, bool has_stencil,
                           struct kk_depth_stencil_key *previous_key,
                           mtl_depth_stencil_state *previous_state);

void kk_meta_expand_msrtss(struct kk_cmd_buffer *cmd, struct kk_image_view *src,
                           VkImage dst, VkImageAspectFlags aspects);

void kk_meta_resolve_rendering(struct kk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

void kk_zero_init_image(struct kk_cmd_buffer *cmd, struct kk_image *image);

struct kk_ptr kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size,
                            uint32_t alignment);

/* Shader eligibility is compiled once. Refresh the selector at bind or on a
 * conservative-mode state change, never by re-evaluating every draw. */
static inline void
kk_cmd_buffer_update_conservative(struct kk_cmd_buffer *cmd,
                                 const struct kk_shader *shader)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   bool active = shader->info.conservative && dyn->rs.conservative_mode ==
      VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
   if (active != cmd->state.gfx.conservative) {
      cmd->state.gfx.conservative = active;
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_POLYGON_MODE);
   }
}

struct kk_ptr kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data,
                             uint32_t size, uint32_t alignment);

uint64_t kk_upload_descriptor_root_data(struct kk_cmd_buffer *cmd,
   const struct kk_root_descriptor_table *root, uint32_t size,
   struct kk_descriptor_state *dynamic_state);

uint64_t kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);

void kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                          struct kk_descriptor_state *desc);

void kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool force_store);
void kk_cmd_scoped_barrier(struct kk_cmd_buffer *cmd, struct kk_barrier_scope scope);
void kk_tile_resolve_split(struct kk_cmd_buffer *cmd);

bool kk_attachment_do_renderpass_resolve(const struct kk_attachment *attachment,
                                         bool rendering_to_whole_framebuffer,
                                         VkImageAspectFlags aspect);

enum kk_grid_mode {
   KK_GRID_DIRECT = 0u,
   KK_GRID_INDIRECT,
   /* Thread counts, then threadgroup size, like poly's grids */
   KK_GRID_INDIRECT_LOCAL,
};
struct kk_grid {
   enum kk_grid_mode mode;
   union {
      struct mtl_size size;
      uint64_t addr;
   };
};

static struct kk_grid
kk_grid_3d(uint32_t x, uint32_t y, uint32_t z)
{
   return (struct kk_grid){
      .mode = KK_GRID_DIRECT,
      .size = {x, y, z},
   };
}

static struct kk_grid
kk_grid_2d(uint32_t x, uint32_t y)
{
   return kk_grid_3d(x, y, 1u);
}

static struct kk_grid
kk_grid_1d(uint32_t x)
{
   return kk_grid_3d(x, 1u, 1u);
}

static struct kk_grid
kk_grid_indirect(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT,
      .addr = addr,
   };
}

static struct kk_grid
kk_grid_indirect_local(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT_LOCAL,
      .addr = addr,
   };
}

static bool
kk_grid_is_indirect(struct kk_grid grid)
{
   return grid.mode != KK_GRID_DIRECT;
}

void kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                         bool pre_gfx, enum libkk_program idx, void *data,
                         size_t data_size);

void kk_dispatch_precompiled_shader(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                                     bool pre_gfx, const struct kk_precompiled_shader *program,
                                     void *data, size_t data_size);

#define MESA_DISPATCH_PRECOMP kk_dispatch_precomp

void kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write);

static inline bool
kk_dependency_info_is_empty(const VkDependencyInfo *dependency)
{
   return dependency->pNext == NULL && dependency->dependencyFlags == 0 &&
          dependency->memoryBarrierCount == 0 &&
          dependency->bufferMemoryBarrierCount == 0 &&
          dependency->imageMemoryBarrierCount == 0;
}

void kk_cmd_buffer_set_label(struct kk_cmd_buffer *cb, const char *label);


void kk_cmd_record_rendering_attachments(struct kk_cmd_buffer *,
                                          const VkRenderingInfo *);
bool kk_whole_pass_transient_safe(struct vk_command_buffer **, uint32_t);
void kk_whole_pass_command_boundary(struct kk_cmd_buffer *cmd);
VKAPI_ATTR void VKAPI_CALL
kk_begin_rendering(VkCommandBuffer, const VkRenderingInfo *);
void kk_whole_pass_flush_suspended(struct kk_cmd_buffer *cmd);
VkAccessFlags2 kk_whole_pass_attachment_access(VkAccessFlags2, VkPipelineStageFlags2);
bool kk_whole_pass_attachment_barrier(const VkDependencyInfo *dep);
enum kk_whole_pass_barrier_scope {
   KK_WHOLE_PASS_BARRIER_NONE = 0,
   KK_WHOLE_PASS_BARRIER_LOCAL = 1,
   KK_WHOLE_PASS_BARRIER_ATTACHMENT = 2,
};
enum kk_whole_pass_barrier_scope
kk_whole_pass_classify_barrier(const VkDependencyInfo *dep);
void kk_init_rendering_locations(struct kk_cmd_buffer *cmd, const VkRenderingInfo *info);
enum kk_merge_begin {
   KK_MERGE_BEGIN_ALONE,
   KK_MERGE_BEGIN_CHAIN,     /* Begin with the replacement info */
   KK_MERGE_BEGIN_CONTINUED, /* Already begun */
};
struct vk_cmd_queue;
bool kk_cmd_only_sets_state(uint32_t vk_cmd_type);
void kk_pass_merge_plan(struct kk_cmd_buffer *cmd, const struct vk_cmd_queue *queue);
void kk_pass_merge_finish(struct kk_cmd_buffer *cmd);
enum kk_merge_begin kk_pass_merge_begin(struct kk_cmd_buffer *cmd,
                                        const VkRenderingInfo *info,
                                        const VkRenderingInfo **replacement);
void kk_pass_merge_begun(struct kk_cmd_buffer *cmd, const VkRenderingInfo *info);
bool kk_pass_merge_hold(struct kk_cmd_buffer *cmd);
void kk_pass_merge_ended(struct kk_cmd_buffer *cmd);

void kk_tess_ahead_open(struct kk_cmd_buffer *cmd);
mtl_compute_encoder *kk_tess_ahead_encoder(struct kk_cmd_buffer *cmd);
bool kk_tess_ahead_begin(struct kk_cmd_buffer *cmd);
void kk_tess_ahead_end(struct kk_cmd_buffer *cmd);
void kk_tess_ahead_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages dst);
void kk_tess_ahead_close(struct kk_cmd_buffer *cmd);
void kk_unroll_ahead(struct kk_cmd_buffer *cmd, const struct vk_cmd_queue *queue,
                     const struct vk_cmd_queue_entry *begin, uint32_t passes);
/* KK_PASS_TRACE=file: log passes, barriers and encoder breaks in order. */
extern int kk_pass_trace_on;
void kk_pass_trace(struct kk_cmd_buffer *cmd, const char *format, ...) PRINTFLIKE(2, 3);
void kk_pass_trace_barrier(struct kk_cmd_buffer *cmd, const VkDependencyInfo *dep);
#define KK_PASS_TRACE(...)                                                     \
   do {                                                                        \
      if (unlikely(kk_pass_trace_on))                                          \
         kk_pass_trace(__VA_ARGS__);                                           \
   } while (0)
VKAPI_ATTR void VKAPI_CALL kk_whole_pass_begin_rendering(VkCommandBuffer, const VkRenderingInfo *);
VKAPI_ATTR void VKAPI_CALL kk_whole_pass_end_rendering(VkCommandBuffer);
VKAPI_ATTR void VKAPI_CALL kk_whole_pass_end_rendering2(VkCommandBuffer, const VkRenderingEndInfoKHR *);

#endif
