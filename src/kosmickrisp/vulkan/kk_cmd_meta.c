#include "kosmickrisp/bridge/mtl_gpu_timing.h"
/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_private.h"
#include "kk_fdm.h"
#include "kk_format.h"

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_multiview_clear.h"
#include "kk_physical_device.h"
#include "kk_image.h"
#include "kk_image_view.h"
#include "kk_format.h"
#include "kk_zero_init.h"
#include "kk-writable-msaa.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_rate_map.h"

#include "kk_entrypoints.h"

static VkResult
kk_cmd_bind_map_buffer(struct vk_command_buffer *vk_cmd,
                       struct vk_meta_device *meta, VkBuffer _buffer,
                       void **map_out)
{
   struct kk_cmd_buffer *cmd = container_of(vk_cmd, struct kk_cmd_buffer, vk);
   VK_FROM_HANDLE(kk_buffer, buffer, _buffer);

   assert(buffer->vk.size < UINT_MAX);
   struct kk_ptr buf = kk_pool_alloc(cmd, buffer->vk.size, 16u);
   if (unlikely(!buf.gpu))
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   /* Need to retain since VkBuffers release the metal.handle too */
   mtl_retain(buf.buffer);
   buffer->metal.handle = buf.buffer;
   buffer->metal.offset = buf.offset;
   buffer->vk.device_address = buf.gpu;
   *map_out = buf.cpu;

   return VK_SUCCESS;
}

VkResult
kk_device_init_meta(struct kk_device *dev)
{
   VkResult result = vk_meta_device_init(&dev->vk, &dev->meta);
   if (result != VK_SUCCESS)
      return result;

   dev->meta.use_gs_for_layer = false;
   dev->meta.use_stencil_export = true;
   dev->meta.use_rect_list_pipeline = true;
   dev->meta.cmd_bind_map_buffer = kk_cmd_bind_map_buffer;
   dev->meta.max_bind_map_buffer_size_B = 64 * 1024;

   for (unsigned i = 0; i < VK_META_BUFFER_CHUNK_SIZE_COUNT; ++i) {
      dev->meta.buffer_access.optimal_wg_size[i] = 64;
   }

   return VK_SUCCESS;
}

void
kk_device_finish_meta(struct kk_device *dev)
{
   vk_meta_device_finish(&dev->vk, &dev->meta);
}

struct kk_meta_save {
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
   struct vk_dynamic_graphics_state dynamic;
   struct kk_shader *shaders[MESA_ALL_SHADER_STAGES];
   struct kk_shader *graphics_shader;
   uint32_t push_size;
   struct {
      union {
         struct {
            mtl_render_pipeline_state *ps;
            mtl_depth_stencil_state *ds;
            enum mtl_visibility_result_mode occlusion;
            bool is_ds_dynamic;
         } gfx;
      };
   } pipeline;
   struct kk_conditional_rendering_state cond_render;
   struct kk_descriptor_set *desc0;
   struct kk_push_descriptor_set *push_desc0;
   struct kk_addr_range vb0;
   struct kk_buffer_address desc0_set_addr;
   bool push0_dirty;
   uint8_t push[VK_META_PUSH_CONSTANTS_SIZE];
};

static void
kk_meta_begin(struct kk_cmd_buffer *cmd, struct kk_meta_save *save,
              VkPipelineBindPoint bind_point, const char *debug_label)
{
   if (__atomic_load_n(&mtl_gpu_timing_enabled, __ATOMIC_ACQUIRE))
      mtl_gpu_timing_meta(cmd->metal.cmd_buf, true);
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      save->dynamic = cmd->vk.dynamic_graphics_state;
      save->_dynamic_vi = cmd->state.gfx._dynamic_vi;
      save->_dynamic_sl = cmd->state.gfx._dynamic_sl;

      for (uint32_t stage = 0u; stage < MESA_SHADER_MESH_STAGES; ++stage) {
         if (stage == MESA_SHADER_COMPUTE) continue;
         save->shaders[stage] = cmd->state.shaders[stage];
      }

      save->pipeline.gfx.ds = cmd->state.gfx.depth_stencil_state;
      save->pipeline.gfx.occlusion = cmd->state.gfx.occlusion.mode;
      save->pipeline.gfx.is_ds_dynamic =
         cmd->state.gfx.is_depth_stencil_dynamic;

      cmd->state.gfx.is_depth_stencil_dynamic = false;
      cmd->state.gfx.depth_stencil_state = NULL;
      cmd->state.gfx.occlusion.mode = MTL_VISIBILITY_RESULT_MODE_DISABLED;
      cmd->state.gfx.dirty |= KK_DIRTY_OCCLUSION;
      desc->root_dirty = true;
   } else {
      save->shaders[MESA_SHADER_COMPUTE] =
         cmd->state.shaders[MESA_SHADER_COMPUTE];
   }

   save->graphics_shader = cmd->state.gfx.shader;
   save->push_size = desc->push_size;
   save->cond_render = cmd->state.cond_render;
   cmd->state.cond_render.enabled = false;

   save->vb0 = cmd->state.gfx.vb.addr_range[0];

   save->desc0 = desc->sets[0];
   save->push_desc0 = desc->push[0];
   save->desc0_set_addr = (struct kk_buffer_address){
      .base_addr = desc->root.sets[0],
      .size = desc->set_sizes[0],
   };
   save->push0_dirty = desc->push_dirty & BITFIELD_BIT(0);
   /* Blits and resolves push their own set zero. Writing it through the
    * application's push storage would replace the application's descriptor
    * bytes, so internal pushes allocate separate storage (heap, because push
    * storage grows with vk_realloc); kk_meta_end frees it. */
   desc->push[0] = NULL;
   desc->push_dirty &= ~BITFIELD_BIT(0);

   /* Meta only overwrites the bounded prefix; inactive client bytes above it
    * must stay untouched for a later pipeline with a larger push range. */
   static_assert(sizeof(save->push) <= sizeof(desc->root.push),
                 "meta push prefix fits the client push state");
   memcpy(save->push, desc->root.push, sizeof(save->push));

   if (kk_device_physical(kk_cmd_buffer_device(cmd))
          ->settings.gpu_capture_enabled) {
      VkDebugUtilsLabelEXT label_info = {.pLabelName = debug_label};
      kk_CmdBeginDebugUtilsLabelEXT(kk_cmd_buffer_to_handle(cmd), &label_info);
   }
}

static void
kk_meta_end(struct kk_cmd_buffer *cmd, struct kk_meta_save *save,
            VkPipelineBindPoint bind_point)
{
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);
   desc->root_dirty = true;

   if (kk_device_physical(kk_cmd_buffer_device(cmd))
          ->settings.gpu_capture_enabled) {
      kk_CmdEndDebugUtilsLabelEXT(kk_cmd_buffer_to_handle(cmd));
   }

   /* Restore set zero exactly: the bound set or push storage, its uploaded
    * address and size, and a pending upload, without uploading again. */
   if (desc->push[0] != save->push_desc0)
      vk_free(&cmd->vk.pool->alloc, desc->push[0]);
   desc->sets[0] = save->desc0;
   desc->push[0] = save->push_desc0;
   desc->root.sets[0] = save->desc0_set_addr.base_addr;
   desc->set_sizes[0] = save->desc0_set_addr.size;
   desc->push_dirty &= ~BITFIELD_BIT(0);
   if (save->push0_dirty)
      desc->push_dirty |= BITFIELD_BIT(0);

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      /* Restore the dynamic state */
      assert(save->dynamic.vi == &cmd->state.gfx._dynamic_vi);
      assert(save->dynamic.ms.sample_locations == &cmd->state.gfx._dynamic_sl);
      cmd->vk.dynamic_graphics_state = save->dynamic;
      cmd->state.gfx._dynamic_vi = save->_dynamic_vi;
      cmd->state.gfx._dynamic_sl = save->_dynamic_sl;
      memcpy(cmd->vk.dynamic_graphics_state.dirty,
             cmd->vk.dynamic_graphics_state.set,
             sizeof(cmd->vk.dynamic_graphics_state.set));

      for (uint32_t stage = 0u; stage < MESA_SHADER_MESH_STAGES; ++stage) {
         if (stage == MESA_SHADER_COMPUTE) continue;
         cmd->state.shaders[stage] = save->shaders[stage];
      }
      cmd->state.dirty_shaders |= BITFIELD_MASK(MESA_SHADER_MESH_STAGES) &
         ~BITFIELD_BIT(MESA_SHADER_COMPUTE);
      cmd->state.gfx.shader = save->graphics_shader;

      if (cmd->state.gfx.is_depth_stencil_dynamic)
         mtl_release(cmd->state.gfx.depth_stencil_state);
      cmd->state.gfx.depth_stencil_state = save->pipeline.gfx.ds;
      /* The saved native reference did not use the meta draw's cache key. */
      cmd->state.gfx.dynamic_ds_key.ops = UINT32_MAX;
      cmd->state.gfx.is_depth_stencil_dynamic =
         save->pipeline.gfx.is_ds_dynamic;

      cmd->state.gfx.vb.addr_range[0] = save->vb0;
      cmd->state.gfx.dirty |= KK_DIRTY_VB;

      cmd->state.gfx.occlusion.mode = save->pipeline.gfx.occlusion;
      cmd->state.gfx.dirty |= KK_DIRTY_OCCLUSION;

      desc->root_dirty = true;
   } else {
      kk_cmd_bind_compute_shader(cmd, save->shaders[MESA_SHADER_COMPUTE]);
   }

   desc->push_size = save->push_size;
   cmd->state.cond_render = save->cond_render;

   memcpy(desc->root.push, save->push, sizeof(save->push));
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyMemoryKHR(VkCommandBuffer commandBuffer,
                    const VkCopyDeviceMemoryInfoKHR *info)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE,
                 "meta:vkCmdCopyMemoryKHR");
   vk_meta_copy_memory(&cmd->vk, &dev->meta, info);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdFillMemoryKHR(VkCommandBuffer commandBuffer,
                    const VkDeviceAddressRangeKHR *dstRange,
                    VkAddressCommandFlagsKHR dstFlags, uint32_t data)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE,
                 "meta:vkCmdFillMemoryKHR");
   vk_meta_fill_memory(&cmd->vk, &dev->meta, dstRange, dstFlags, data);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdUpdateMemoryKHR(VkCommandBuffer commandBuffer,
                      const VkDeviceAddressRangeKHR *pDstRange,
                      VkAddressCommandFlagsKHR dstFlags, VkDeviceSize dataSize,
                      const void *pData)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE,
                 "meta:vkCmdUpdateMemoryKHR");
   vk_meta_update_memory(&cmd->vk, &dev->meta, pDstRange, dstFlags, dataSize,
                         pData);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBlitImage2(VkCommandBuffer commandBuffer,
                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   VK_FROM_HANDLE(kk_image, dst, pBlitImageInfo->dstImage);
   if (unlikely(kk_image_is_standard_3d(dst))) {
      kk_standard_3d_blit(cmd, pBlitImageInfo);
      return;
   }
   struct kk_meta_save save;
   kk_implicit_trace("blit", vk_image_from_handle(pBlitImageInfo->srcImage), vk_image_from_handle(pBlitImageInfo->dstImage));
   kk_fdm_note_use(vk_image_from_handle(pBlitImageInfo->srcImage), "blit source");
   kk_fdm_note_use(vk_image_from_handle(pBlitImageInfo->dstImage), "blit destination");
   const struct kk_image *blit_src =
      container_of(vk_image_from_handle(pBlitImageInfo->srcImage), struct kk_image, vk);
   const bool raw = blit_src->implicit_fdm && pBlitImageInfo->srcImage == pBlitImageInfo->dstImage;
   for (uint32_t r = 0; r < pBlitImageInfo->regionCount; r++)
      kk_implicit_fov_op("blit", blit_src,
                         container_of(vk_image_from_handle(pBlitImageInfo->dstImage), struct kk_image, vk),
                         pBlitImageInfo->pRegions[r].srcSubresource.mipLevel,
                         raw ? "raw into itself" : "translated");
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:vkCmdBlitImage2");
   if (raw)
      kk_implicit_set_raw(true);
   vk_meta_blit_image2(&cmd->vk, &dev->meta, pBlitImageInfo);
   if (raw)
      kk_implicit_set_raw(false);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdResolveImage2(VkCommandBuffer commandBuffer,
                    const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   VK_FROM_HANDLE(kk_image, src, pResolveImageInfo->srcImage);
   VK_FROM_HANDLE(kk_image, dst, pResolveImageInfo->dstImage);
   kk_implicit_trace("resolve", &src->vk, &dst->vk);
   if (src->implicit_fdm && debug_get_bool_option("KK_IMPLICIT_SKIP_EXPLICIT", false))
      return;
   kk_fdm_note_use(&src->vk, "resolve source");
   kk_fdm_note_use(&dst->vk, "resolve destination");
   kk_implicit_fov_op("resolve", src, dst, pResolveImageInfo->pRegions[0].srcSubresource.mipLevel,
                      "resolve");

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:vkCmdResolveImage2");
   vk_meta_resolve_image2(&cmd->vk, &dev->meta, pResolveImageInfo);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

static void
kk_meta_init_render(struct kk_cmd_buffer *cmd,
                    struct vk_meta_rendering_info *info)
{
   const struct kk_rendering_state *render = &cmd->state.gfx.render;

   *info = (struct vk_meta_rendering_info){
      .samples = MAX2(render->samples, 1),
      .view_mask = render->view_mask,
      .color_attachment_count = render->color_att_count,
      .depth_attachment_format = render->depth_att.vk_format,
      .stencil_attachment_format = render->stencil_att.vk_format,
   };
   for (uint32_t a = 0; a < render->color_att_count; a++) {
      info->color_attachment_formats[a] =
         render->color_att[a].pass_format ? render->color_att[a].pass_format
                                          : render->color_att[a].vk_format;
      info->color_attachment_write_masks[a] =
         VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount, const VkClearRect *pRects)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct vk_meta_rendering_info render_info;
   kk_meta_init_render(cmd, &render_info);

   uint32_t view_mask = cmd->state.gfx.render.view_mask;
   uint32_t views = util_bitcount(view_mask);
   if (views && rectCount > UINT32_MAX / views) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   uint32_t count = views ? rectCount * views : rectCount;
   STACK_ARRAY(VkClearRect, layered_rects, views ? count : 0);
   if (views && !layered_rects) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   const VkClearRect *rects = pRects;
   if (views) {
      count = kk_multiview_clear_rects(view_mask, rectCount, pRects, layered_rects);
      rects = layered_rects;
      render_info.view_mask = 0;
   }
   uint32_t layer = 0;
   mtl_set_vertex_amplification_count(cs_get_render(cmd), &layer, 1);
   cmd->state.gfx.amplification_view_mask = 0;

   struct kk_conditional_rendering_state cond_render = cmd->state.cond_render;
   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:vkCmdClearAttachments");
   cmd->state.cond_render = cond_render;
   cmd->state.gfx.render.view_mask = 0;
   vk_meta_clear_attachments(&cmd->vk, &dev->meta, &render_info,
                             attachmentCount, pAttachments, count, rects);
   cmd->state.gfx.render.view_mask = view_mask;
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   /* A Mesh pipeline, or no bound pipeline yet, stays at one native view. */
   kk_cmd_buffer_apply_view_mask(cmd);
   STACK_ARRAY_FINISH(layered_rects);
}

void
kk_meta_resolve_rendering(struct kk_cmd_buffer *cmd,
                          const VkRenderingInfo *pRenderingInfo)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:resolve_rendering");
   vk_meta_resolve_rendering(&cmd->vk, &dev->meta, pRenderingInfo);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

void
kk_meta_expand_msrtss(struct kk_cmd_buffer *cmd, struct kk_image_view *src,
                     VkImage dst, VkImageAspectFlags aspects)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   VK_FROM_HANDLE(kk_image, dst_image, dst);
   const VkExtent3D extent = vk_image_mip_level_extent(src->vk.image,
                                                     src->vk.base_mip_level);
   const VkImageBlit2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = {aspects, src->vk.base_mip_level,
                         src->vk.base_array_layer, src->vk.layer_count},
      .srcOffsets = {{0, 0, 0}, {extent.width, extent.height, 1}},
      .dstSubresource = {aspects, 0, 0, src->vk.layer_count},
      .dstOffsets = {{0, 0, 0}, {extent.width, extent.height, 1}},
   };
   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS, "meta:MSRTSS load");
   vk_meta_blit_image(&cmd->vk, &dev->meta, src->vk.image,
      src->vk.view_format, VK_IMAGE_LAYOUT_GENERAL, &dst_image->vk,
      src->vk.view_format, VK_IMAGE_LAYOUT_GENERAL, 1, &region, VK_FILTER_NEAREST);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

#include "kk-writable-msaa-meta.h"
#include "kk_standard_sparse_3d_meta.h"

#include "kk_zero_init_image.h"
