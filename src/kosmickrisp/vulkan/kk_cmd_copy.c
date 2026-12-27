/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_buffer.h"
#include "kk_fdm.h"
#include "kosmickrisp/bridge/mtl_rate_map.h"
#include "kk-writable-msaa.h"

#include "kk_bo.h"
#include "kk_sparse.h"
#include "kk_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "vk_format.h"
#include "vk_common_entrypoints.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "util/format/u_format.h"

VKAPI_ATTR void VKAPI_CALL
kk_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                  VkDeviceSize dstOffset, VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, dst, dstBuffer);

   /* Native fill repeats one byte. Keep arbitrary uint32 patterns and sparse
    * address adaptation on the common path. In particular, zero clears do not
    * need a meta pipeline, push constants or shader dispatch. */
   const uint8_t byte = data;
   if (!dst->metal.handle ||
       (dst->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) ||
       data != (uint32_t)byte * 0x01010101u) {
      vk_common_CmdFillBuffer(commandBuffer, dstBuffer, dstOffset, size, data);
      return;
   }

   const uint64_t bytes = vk_buffer_range(&dst->vk, dstOffset, size) & ~3ull;
   if (!bytes)
      return;
   mtl_fill_buffer(cs_get_compute(cmd), dst->metal.handle,
                    kk_buffer_mtl_offset(dst, dstOffset), bytes, byte);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                  const VkCopyBufferInfo2 *info)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, src, info->srcBuffer);
   VK_FROM_HANDLE(kk_buffer, dst, info->dstBuffer);

   /* Sparse/address-only storage still needs the common address adapter.
    * Concrete Metal buffers can copy without meta shader/root preparation. */
   if (!src->metal.handle || !dst->metal.handle ||
       ((src->vk.create_flags | dst->vk.create_flags) &
        VK_BUFFER_CREATE_SPARSE_BINDING_BIT)) {
      vk_common_CmdCopyBuffer2(commandBuffer, info);
      return;
   }

   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (uint32_t i = 0; i < info->regionCount; ++i) {
      const VkBufferCopy2 *region = &info->pRegions[i];
      mtl_copy_from_buffer_to_buffer(
         encoder, src->metal.handle,
         kk_buffer_mtl_offset(src, region->srcOffset), dst->metal.handle,
         kk_buffer_mtl_offset(dst, region->dstOffset), region->size);
   }
}

struct kk_buffer_image_copy_info {
   struct mtl_buffer_image_copy mtl_data;
   size_t buffer_slice_size_B;
};

static struct kk_buffer_image_copy_info
vk_buffer_image_copy_to_mtl_buffer_image_copy(
   const VkBufferImageCopy2 *region, const struct kk_image_plane *plane)
{
   struct kk_buffer_image_copy_info copy;
   enum pipe_format p_format = plane->layout.format.pipe;
   if (region->imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      copy.mtl_data.options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
      p_format = util_format_get_depth_only(p_format);
   } else if (region->imageSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      copy.mtl_data.options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
      p_format = PIPE_FORMAT_S8_UINT;
   } else
      copy.mtl_data.options = MTL_BLIT_OPTION_NONE;

   const uint32_t buffer_width = region->bufferRowLength
                                    ? region->bufferRowLength
                                    : region->imageExtent.width;
   const uint32_t buffer_height = region->bufferImageHeight
                                     ? region->bufferImageHeight
                                     : region->imageExtent.height;

   const uint32_t buffer_stride_B =
      util_format_get_stride(p_format, buffer_width);
   const uint32_t buffer_size_2d_B =
      util_format_get_2d_size(p_format, buffer_stride_B, buffer_height);

   /* Metal requires this value to be 0 for 2D images, otherwise the number of
    * bytes between each 2D image of a 3D texture */
   copy.mtl_data.buffer_2d_image_size_B =
      plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   copy.mtl_data.buffer_stride_B = buffer_stride_B;
   copy.mtl_data.image_size = vk_extent_3d_to_mtl_size(&region->imageExtent);
   copy.mtl_data.image_origin =
      vk_offset_3d_to_mtl_origin(&region->imageOffset);
   copy.mtl_data.image_level = region->imageSubresource.mipLevel;
   copy.buffer_slice_size_B = buffer_size_2d_B;

   return copy;
}

#include "kk_rgb32_copy.h"

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, buffer, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(kk_image, image, pCopyBufferToImageInfo->dstImage);
   if (unlikely(kk_image_is_standard_3d(image))) {
      kk_standard_3d_copy_buffer_to_image(cmd, pCopyBufferToImageInfo);
      return;
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   if (kk_format_is_rgb32(vk_format_to_pipe_format(image->vk.format))) {
      if (!kk_prepare_rgb32_copy(cmd))
         return;
      for (uint32_t r = 0; r < pCopyBufferToImageInfo->regionCount; ++r)
         kk_copy_rgb32_buffer_image(cmd, buffer, image,
                                   &pCopyBufferToImageInfo->pRegions[r], true);
      return;
   }
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (int r = 0; r < pCopyBufferToImageInfo->regionCount; r++) {
      const VkBufferImageCopy2 *region = &pCopyBufferToImageInfo->pRegions[r];
      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];
      struct kk_buffer_image_copy_info info =
         vk_buffer_image_copy_to_mtl_buffer_image_copy(region, plane);
      info.mtl_data.buffer = buffer->metal.handle;
      info.mtl_data.image = plane->mtl_handle;
      size_t buffer_offset = kk_buffer_mtl_offset(buffer, region->bufferOffset);

      kk_fdm_capture(image,
                     (const uint8_t *)mtl_get_contents(buffer->metal.handle) +
                        buffer_offset,
                     region->bufferRowLength, region->bufferImageHeight,
                     &region->imageSubresource, region->imageOffset,
                     region->imageExtent);

      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         info.mtl_data.buffer_offset_B = buffer_offset;
         mtl_copy_from_buffer_to_texture(encoder, &info.mtl_data);
         buffer_offset += info.buffer_slice_size_B;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_image, image, pCopyImageToBufferInfo->srcImage);
   VK_FROM_HANDLE(kk_buffer, buffer, pCopyImageToBufferInfo->dstBuffer);
   bool level0 = true;
   for (uint32_t r = 0; r < pCopyImageToBufferInfo->regionCount; r++)
      level0 &= pCopyImageToBufferInfo->pRegions[r].imageSubresource.mipLevel == 0;
   VkImage unwarp = level0 ? kk_implicit_unwarp_for_copy(cmd, image, pCopyImageToBufferInfo->srcImageLayout, NULL)
                           : VK_NULL_HANDLE;
   for (uint32_t r = 0; r < pCopyImageToBufferInfo->regionCount; r++)
      kk_implicit_fov_op("copy to buffer", image, NULL,
                         pCopyImageToBufferInfo->pRegions[r].imageSubresource.mipLevel,
                         unwarp ? "unwarped" : "RAW");
   if (unwarp != VK_NULL_HANDLE) {
      VkCopyImageToBufferInfo2 info = *pCopyImageToBufferInfo;
      info.srcImage = unwarp;
      info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
      kk_CmdCopyImageToBuffer2(commandBuffer, &info);
      return;
   }
   kk_fdm_note_use(&image->vk, "copy to buffer source");
   if (unlikely(kk_image_is_standard_3d(image))) {
      kk_standard_3d_copy_image_to_buffer(cmd, pCopyImageToBufferInfo);
      return;
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   if (kk_format_is_rgb32(vk_format_to_pipe_format(image->vk.format))) {
      if (!kk_prepare_rgb32_copy(cmd))
         return;
      for (uint32_t r = 0; r < pCopyImageToBufferInfo->regionCount; ++r)
         kk_copy_rgb32_buffer_image(cmd, buffer, image,
                                   &pCopyImageToBufferInfo->pRegions[r], false);
      return;
   }
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (unsigned r = 0; r < pCopyImageToBufferInfo->regionCount; r++) {
      const VkBufferImageCopy2 *region = &pCopyImageToBufferInfo->pRegions[r];
      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];
      struct kk_buffer_image_copy_info info =
         vk_buffer_image_copy_to_mtl_buffer_image_copy(region, plane);
      info.mtl_data.buffer = buffer->metal.handle;
      info.mtl_data.image = plane->mtl_handle;
      size_t buffer_offset = kk_buffer_mtl_offset(buffer, region->bufferOffset);

      kk_fdm_capture(image,
                     (const uint8_t *)mtl_get_contents(buffer->metal.handle) +
                        buffer_offset,
                     region->bufferRowLength, region->bufferImageHeight,
                     &region->imageSubresource, region->imageOffset,
                     region->imageExtent);

      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         info.mtl_data.buffer_offset_B = buffer_offset;
         mtl_copy_from_texture_to_buffer(encoder, &info.mtl_data);
         buffer_offset += info.buffer_slice_size_B;
      }
   }
}

/* Copies images by doing a texture->buffer->texture transfer. Returns the new
 * buffer offset for subsequent copies. */
static size_t
copy_through_buffer(struct kk_cmd_buffer *cmd, struct kk_image *src,
                    uint32_t src_index, struct kk_image *dst,
                    uint32_t dst_index, mtl_buffer *buffer,
                    size_t buffer_offset, const VkImageCopy2 *region)
{
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];

   /* Handle depth/stencil for copies to/from compatible color formats */
   enum pipe_format src_format = src_plane->layout.format.pipe;
   enum mtl_blit_options src_options = MTL_BLIT_OPTION_NONE;
   if (region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      src_format = util_format_get_depth_only(src_format);
      src_options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
   } else if (region->srcSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      src_format = PIPE_FORMAT_S8_UINT;
      src_options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
   }

   enum pipe_format dst_format = dst_plane->layout.format.pipe;
   enum mtl_blit_options dst_options = MTL_BLIT_OPTION_NONE;
   if (region->dstSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      dst_format = util_format_get_depth_only(dst_format);
      dst_options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
   } else if (region->dstSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      dst_format = PIPE_FORMAT_S8_UINT;
      dst_options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
   }

   bool is_src_compressed = util_format_is_compressed(src_format);
   bool is_dst_compressed = util_format_is_compressed(dst_format);

   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   const uint32_t buffer_stride_B =
      util_format_get_stride(src_format, region->extent.width);
   const uint32_t buffer_size_2d_B = util_format_get_2d_size(
      src_format, buffer_stride_B, region->extent.height);

   struct kk_buffer_image_copy_info info;

   /* Metal requires this value to be 0 for 2D images, otherwise the number
    * of bytes between each 2D image of a 3D texture */
   info.mtl_data.buffer_2d_image_size_B =
      src_plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   info.mtl_data.buffer_stride_B = buffer_stride_B;
   info.mtl_data.buffer = buffer;
   info.buffer_slice_size_B = buffer_size_2d_B;

   struct mtl_size src_size = vk_extent_3d_to_mtl_size(&region->extent);
   struct mtl_size dst_size = vk_extent_3d_to_mtl_size(&region->extent);
   /* Need to adjust size to block dimensions */
   if (is_src_compressed) {
      dst_size.x = util_format_get_nblocksx(src_format, dst_size.x);
      dst_size.y = util_format_get_nblocksy(src_format, dst_size.y);
      dst_size.z = util_format_get_nblocksz(src_format, dst_size.z);
   }
   if (is_dst_compressed) {
      dst_size.x *= util_format_get_blockwidth(dst_format);
      dst_size.y *= util_format_get_blockheight(dst_format);
      dst_size.z *= util_format_get_blockdepth(dst_format);
   }

   /* After adjusting for compression, stop the destination extent at the
    * destination mip level's edge. A block expanded into a compressed mip
    * tail can cover fewer texels than the block (one RG32 texel copied into a
    * 1x1 BC1 level), which Vulkan allows and Metal rejects. This also keeps
    * 1D and 2D destinations at a height or depth of 1. */
   const VkExtent3D dst_extent =
      vk_image_mip_level_extent(&dst->vk, region->dstSubresource.mipLevel);
   dst_size.x = MIN2(dst_size.x, dst_extent.width - region->dstOffset.x);
   dst_size.y = MIN2(dst_size.y, dst_extent.height - region->dstOffset.y);
   dst_size.z = MIN2(dst_size.z, dst_extent.depth - region->dstOffset.z);

   struct mtl_origin src_origin =
      vk_offset_3d_to_mtl_origin(&region->srcOffset);
   struct mtl_origin dst_origin =
      vk_offset_3d_to_mtl_origin(&region->dstOffset);

   bool src_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   bool dst_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   uint32_t layers = MAX2(
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource),
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource));
   if (src_3d != dst_3d)
      src_size.z = dst_size.z = 1;

   /* Texture->Buffer->Texture */
   for (uint32_t slice_idx = 0; slice_idx < layers; ++slice_idx) {
      info.mtl_data.image = src_plane->mtl_handle;
      info.mtl_data.image_size = src_size;
      info.mtl_data.image_origin = src_origin;
      info.mtl_data.image_slice =
         src_3d ? 0 : region->srcSubresource.baseArrayLayer + slice_idx;
      info.mtl_data.buffer_2d_image_size_B = src_3d ? buffer_size_2d_B : 0;
      info.mtl_data.image_level = region->srcSubresource.mipLevel;
      info.mtl_data.buffer_offset_B = buffer_offset;
      info.mtl_data.options = src_options;
      mtl_copy_from_texture_to_buffer(encoder, &info.mtl_data);

      KK_CMD_BARRIER(cmd, mtl_barrier_after_encoder_stages, encoder, MTL_STAGE_BLIT, MTL_STAGE_BLIT,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      info.mtl_data.image = dst_plane->mtl_handle;
      info.mtl_data.image_size = dst_size;
      info.mtl_data.image_origin = dst_origin;
      info.mtl_data.image_slice =
         dst_3d ? 0 : region->dstSubresource.baseArrayLayer + slice_idx;
      info.mtl_data.buffer_2d_image_size_B = dst_3d ? buffer_size_2d_B : 0;
      info.mtl_data.image_level = region->dstSubresource.mipLevel;
      info.mtl_data.options = dst_options;
      mtl_copy_from_buffer_to_texture(encoder, &info.mtl_data);

      buffer_offset += (size_t)buffer_size_2d_B * src_size.z;
      if (src_3d != dst_3d) {
         if (src_3d) src_origin.z++;
         if (dst_3d) dst_origin.z++;
      }
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   return buffer_offset;
}

static bool
can_do_image_to_image_copy(struct kk_image *src, uint32_t src_index,
                           struct kk_image *dst, uint32_t dst_index)
{
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];
   enum pipe_format src_format = src_plane->layout.format.pipe;
   enum pipe_format dst_format = dst_plane->layout.format.pipe;

   /* Metal validation fails for image-to-image copies if the dimension is
    * relevant to the image type and not a multiple of the block dimension.
    * Since 1D textures are emulated as 2D, this causes problems with
    * compressed 1D textures.
    *
    * However, Metal documentation also states:
    *
    *    If the block extends outside the bounds of the texture, clamp
    *    sourceSize to the edge of the texture.
    *
    * So this may be a bug in the validation layer. Routing to the buffer copy
    * path avoids it.
    */
   if (src->vk.image_type == VK_IMAGE_TYPE_1D &&
       util_format_is_compressed(src_format))
      return false;

   return src_format == dst_format && src_plane->layout.sample_count_sa ==
                                         dst_plane->layout.sample_count_sa;
}

#include "kk_copy_views.h"

/* Copies images through Metal's texture->texture copy mechanism */
static void
copy_image(struct kk_cmd_buffer *cmd, struct kk_image *src,
           mtl_texture *src_texture, struct kk_image *dst,
           mtl_texture *dst_texture, const VkImageCopy2 *region)
{
   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   /* From the Vulkan 1.3.217 spec:
    *
    *    "When copying between compressed and uncompressed formats the
    *    extent members represent the texel dimensions of the source image
    *    and not the destination."
    */
   const VkExtent3D extent_px =
      vk_image_sanitize_extent(&src->vk, region->extent);

   size_t src_slice = region->srcSubresource.baseArrayLayer;
   size_t src_level = region->srcSubresource.mipLevel;
   struct mtl_origin src_origin =
      vk_offset_3d_to_mtl_origin(&region->srcOffset);
   struct mtl_size size = {.x = extent_px.width,
                           .y = extent_px.height,
                           .z = extent_px.depth};
   size_t dst_slice = region->dstSubresource.baseArrayLayer;
   size_t dst_level = region->dstSubresource.mipLevel;
   struct mtl_origin dst_origin =
      vk_offset_3d_to_mtl_origin(&region->dstOffset);

   /* When copying 3D to 2D layered or vice-versa, we need to change the 3D
    * size to 2D and iterate on the layer count of the 2D image (which is the
    * same as the depth of the 3D) and adjust origin and slice accordingly */
   uint32_t layer_count =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t dst_layer_count =
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
   size_t *src_increase = &src_slice;
   size_t *dst_increase = &dst_slice;

   if (layer_count < dst_layer_count) { /* 3D to 2D layered */
      layer_count = dst_layer_count;
      src_increase = &src_origin.z;
      size.z = 1u;
   } else if (dst_layer_count < layer_count) { /* 2D layered to 3D */
      dst_increase = &dst_origin.z;
      size.z = 1u;
   }
   for (uint32_t l = 0; l < layer_count;
        ++l, ++(*src_increase), ++(*dst_increase)) {
      mtl_copy_from_texture_to_texture(
         encoder, src_texture, src_slice, src_level, src_origin, size,
         dst_texture, dst_slice, dst_level, dst_origin);
   }
}

static bool
kk_copy_covers_images(const struct kk_image *src, const struct kk_image *dst,
                      const VkImageCopy2 *region)
{
   return region->srcSubresource.mipLevel == 0 && region->dstSubresource.mipLevel == 0 &&
          !region->srcOffset.x && !region->srcOffset.y && !region->srcOffset.z &&
          !region->dstOffset.x && !region->dstOffset.y && !region->dstOffset.z &&
          region->extent.width == src->vk.extent.width &&
          region->extent.height == src->vk.extent.height &&
          region->extent.width == dst->vk.extent.width &&
          region->extent.height == dst->vk.extent.height;
}

static bool
kk_copy_can_translate(const struct kk_image *src, const struct kk_image *dst,
                      const VkCopyImageInfo2 *info)
{
   if (info->pNext || src == dst || !src->implicit_fdm || !dst->implicit_fdm ||
       !src->rate_ref || !src->rate_ref->map || !dst->rate_ref || !dst->rate_ref->map ||
       src->vk.format != dst->vk.format ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !(src->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
       !(dst->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
      return false;

   for (uint32_t r = 0; r < info->regionCount; r++) {
      const VkImageCopy2 *region = &info->pRegions[r];
      if (region->pNext || region->srcSubresource.mipLevel != 0 ||
          region->dstSubresource.mipLevel != 0 ||
          region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
         return false;
   }
   return true;
}

static void
kk_copy_foveated_regions(VkCommandBuffer cmd, const VkCopyImageInfo2 *info)
{
   for (uint32_t r = 0; r < info->regionCount; r++) {
      const VkImageCopy2 *region = &info->pRegions[r];
      const VkImageBlit2 blit = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = region->srcSubresource,
         .srcOffsets = {
            region->srcOffset,
            {region->srcOffset.x + region->extent.width,
             region->srcOffset.y + region->extent.height, 1},
         },
         .dstSubresource = region->dstSubresource,
         .dstOffsets = {
            region->dstOffset,
            {region->dstOffset.x + region->extent.width,
             region->dstOffset.y + region->extent.height, 1},
         },
      };
      const VkBlitImageInfo2 blit_info = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = info->srcImage,
         .srcImageLayout = info->srcImageLayout,
         .dstImage = info->dstImage,
         .dstImageLayout = info->dstImageLayout,
         .regionCount = 1,
         .pRegions = &blit,
         .filter = VK_FILTER_NEAREST,
      };
      kk_CmdBlitImage2(cmd, &blit_info);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_image, src, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(kk_image, dst, pCopyImageInfo->dstImage);

   if (debug_get_bool_option("KK_METAL_FOVEATION", false)) {
      void *src_map = mtl_texture_copy_rate_map(src->planes[0].mtl_handle);
      void *dst_map = mtl_texture_copy_rate_map(dst->planes[0].mtl_handle);
      if (src_map || dst_map) {
         if (src_map) mtl_release(src_map);
         if (dst_map) mtl_release(dst_map);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   }
   kk_implicit_trace("copy", &src->vk, &dst->vk);
   if (dst->implicit_fdm && !src->implicit_fdm && !dst->implicit_unwarp_logged) {
      dst->implicit_unwarp_logged = true;
      mesa_logw("kk-implicit: raw copy of an ordinary image into foveated %p", (void *)dst);
   }
   bool level0 = true;
   for (uint32_t r = 0; r < pCopyImageInfo->regionCount; r++)
      level0 &= pCopyImageInfo->pRegions[r].srcSubresource.mipLevel == 0;
   const bool whole_image = pCopyImageInfo->regionCount == 1 &&
                            kk_copy_covers_images(src, dst, pCopyImageInfo->pRegions);
   const bool translate = !whole_image && kk_copy_can_translate(src, dst, pCopyImageInfo);
   VkImage unwarp = level0 && !translate
      ? kk_implicit_unwarp_for_copy(cmd, src, pCopyImageInfo->srcImageLayout, dst)
      : VK_NULL_HANDLE;
   if (src->implicit_fdm && getenv("XRT_SESSION_RECORD_DIR")) {
      for (uint32_t r = 0; r < pCopyImageInfo->regionCount; r++) {
         const VkImageCopy2 *region = &pCopyImageInfo->pRegions[r];
         const char *path = unwarp ? "unwarped" : "RAW";
         if (translate)
            path = "translated (subregion)";
         else if (!unwarp && dst->implicit_fdm)
            path = whole_image ? "as stored (whole image)" : "as stored (subregion)";
         if (kk_implicit_fov_op("copy", src, dst, region->srcSubresource.mipLevel, path)) {
            mesa_logi("kk-copy: %p -> %p region %u: src level %u layer %u off %d,%d "
                      "dst level %u layer %u off %d,%d extent %ux%u; %s",
                      (void *)src, (void *)dst, r, region->srcSubresource.mipLevel,
                      region->srcSubresource.baseArrayLayer, region->srcOffset.x,
                      region->srcOffset.y, region->dstSubresource.mipLevel,
                      region->dstSubresource.baseArrayLayer, region->dstOffset.x,
                      region->dstOffset.y, region->extent.width, region->extent.height, path);
         }
      }
   }
   if (unwarp != VK_NULL_HANDLE) {
      VkCopyImageInfo2 info = *pCopyImageInfo;
      info.srcImage = unwarp;
      info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
      kk_CmdCopyImage2(commandBuffer, &info);
      kk_implicit_dump_after_copy(cmd, src, dst);
      return;
   }
   if (translate) {
      kk_copy_foveated_regions(commandBuffer, pCopyImageInfo);
      kk_implicit_dump_after_copy(cmd, src, dst);
      return;
   }
   kk_fdm_note_use(&src->vk, "copy source");
   kk_fdm_note_use(&dst->vk, "copy destination");
   const bool carry_map = src->implicit_fdm && dst->implicit_fdm && whole_image;

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   if (unlikely(kk_image_is_standard_3d(src) || kk_image_is_standard_3d(dst))) {
      kk_standard_3d_copy_image(cmd, pCopyImageInfo);
      return;
   }
   if ((src->writable_msaa || dst->writable_msaa) &&
       kk_writable_msaa_copy_image(cmd, pCopyImageInfo))
      return;

   size_t buffer_size = 0u;
   STACK_ARRAY(bool, copied, pCopyImageInfo->regionCount);

   /* Copy as much as we can through Metal's image to image copy that only
    * supports same format and sample count while getting the required buffer
    * size for image->buffer->image copy. */
   for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
      const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
      uint8_t src_index =
         kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
      uint8_t dst_index =
         kk_image_aspects_to_plane(dst, region->dstSubresource.aspectMask);

      struct kk_image_plane *src_plane = &src->planes[src_index];
      struct kk_image_plane *dst_plane = &dst->planes[dst_index];
      mtl_texture *src_texture = src_plane->mtl_handle;
      mtl_texture *dst_texture = dst_plane->mtl_handle;
      copied[i] =
         can_do_image_to_image_copy(src, src_index, dst, dst_index) ||
         kk_copy_through_view(src, src_plane, dst, dst_plane, region,
                              &src_texture, &dst_texture);
      KK_PASS_TRACE(cmd, "COPY %s %s>%s %ux%u levels%u>%u samples%u>%u",
                    !copied[i] ? "buffer"
                    : src_texture != src_plane->mtl_handle ||
                      dst_texture != dst_plane->mtl_handle ? "view" : "direct",
                    util_format_short_name(src_plane->layout.format.pipe),
                    util_format_short_name(dst_plane->layout.format.pipe),
                    region->extent.width, region->extent.height,
                    region->srcSubresource.mipLevel,
                    region->dstSubresource.mipLevel,
                    src_plane->layout.sample_count_sa,
                    dst_plane->layout.sample_count_sa);
      if (copied[i])
         copy_image(cmd, src, src_texture, dst, dst_texture, region);
      else {
         enum pipe_format src_format = src_plane->layout.format.pipe;
         const uint32_t buffer_stride_B =
            util_format_get_stride(src_format, region->extent.width);
         const uint32_t buffer_size_2d_B = util_format_get_2d_size(
            src_format, buffer_stride_B, region->extent.height);
         const uint32_t layer_count =
            vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
         buffer_size += (size_t)buffer_size_2d_B *
                        MAX2(layer_count, region->extent.depth);
      }
   }

   /* Copy source image to buffer then to the destination image for those
    * regions that image to image was not possible. */
   if (buffer_size) {
      struct kk_ptr buf = kk_pool_alloc(cmd, buffer_size, 8);
      if (unlikely(!buf.gpu)) {
         STACK_ARRAY_FINISH(copied);
         return;
      }

      size_t buffer_offset = buf.offset;
      for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
         const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
         uint8_t src_index =
            kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
         uint8_t dst_index =
            kk_image_aspects_to_plane(dst, region->dstSubresource.aspectMask);
         if (!copied[i])
            buffer_offset =
               copy_through_buffer(cmd, src, src_index, dst, dst_index,
                                   buf.buffer, buffer_offset, region);
      }
   }
   STACK_ARRAY_FINISH(copied);
   if (carry_map)
      kk_implicit_copy_map(cmd, src, dst);
}

#include "kk_address_copy.h"
