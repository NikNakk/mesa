/*
 * SPDX-License-Identifier: MIT
 */

/* compress_targets: lossless compression for attachments that might be read
 * while they are drawn.
 *
 * A draw that samples its own render target reads memory that the same pass
 * writes. Vulkan defines the result for texels that the pass leaves alone, but
 * Metal compresses blocks of texels, and a block whose other texels are being
 * written decodes to garbage. So images with the feedback loop usage are
 * normally not compressed at all. DXVK (Direct3D 9) and Zink ask for that
 * usage on nearly every render target, because any of them could end up in a
 * loop. Very few ever do.
 *
 * Applications announce a real loop with a layout. The image stays compressed
 * in every other layout, and the first time it is used in the loop layout it
 * gets a second, uncompressed image. Descriptors and attachments that name the
 * loop layout use that one, and barriers into and out of the layout copy the
 * contents across.
 *
 * Loops are also legal in the GENERAL layout, where nothing tells them apart
 * from other uses. Applications have little reason for that while the driver
 * does not offer VK_KHR_unified_image_layouts, so this option hides it.
 *
 * Copies cost time in an application that enters and leaves a loop every
 * frame. If its draws only ever read the pixel that they write, which is what
 * OpenGL's glTextureBarrier is for, the compressed image is safe: a tile reads
 * all of its pixels before it stores any. compress_general is a promise of
 * that. It offers the extension again, Zink then uses GENERAL for everything,
 * and no image needs a copy. */

#include "kk_feedback_loop.h"

#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_fdm.h"

#include "vk_format.h"
#include "vk_log.h"

#include "util/simple_mtx.h"
#include "util/u_atomic.h"

/* Taken only to create the second image or view, a few times per run. */
static simple_mtx_t kk_loop_lock = SIMPLE_MTX_INITIALIZER;

/* Whether a second image could stand in for this one. */
bool
kk_loop_image_supported(const struct vk_image *image)
{
   return vk_format_get_plane_count(image->format) == 1 &&
          !(image->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) &&
          !(image->samples > 1 && (image->usage & VK_IMAGE_USAGE_STORAGE_BIT));
}

static bool
kk_loop_image_needed(const struct kk_image *image)
{
   return KK_EXPERIMENTAL(COMPRESS_TARGETS) &&
          (image->vk.usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT) &&
          image->planes[0].layout.optimized_layout;
}

static VkResult
kk_loop_image_create(struct kk_device *dev, const struct kk_image *image,
                     VkImage *image_out, VkDeviceMemory *memory_out)
{
   VkDevice device = kk_device_to_handle(dev);
   VkImageCompressionControlEXT compression = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT,
      .flags = VK_IMAGE_COMPRESSION_DISABLED_EXT,
   };
   VkImageStencilUsage2CreateInfoKHR stencil_usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_2_CREATE_INFO_KHR,
      .pNext = &compression,
      .stencilUsage = image->vk.stencil_usage,
   };
   const VkImageUsageFlags2CreateInfoKHR usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR,
      .pNext = image->vk.stencil_usage ? (void *)&stencil_usage
                                       : (void *)&compression,
      .usage = image->vk.usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &usage,
      /* No memory is shared, and views may use any format of the image. */
      .flags = (image->vk.create_flags &
                ~(VK_IMAGE_CREATE_ALIAS_BIT |
                  (image->implicit_candidate ? VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT : 0))) |
               VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
      .imageType = image->vk.image_type,
      .format = image->vk.format,
      .extent = image->vk.extent,
      .mipLevels = image->vk.mip_levels,
      .arrayLayers = image->vk.array_layers,
      .samples = image->vk.samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage.usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   /* Foveated drawing needs a foveated stand-in. It is one if created alike. */
   const bool internal = kk_implicit_set_internal_image(!image->implicit_candidate);
   VkResult result = kk_CreateImage(device, &info, NULL, image_out);
   kk_implicit_set_internal_image(internal);
   if (result != VK_SUCCESS)
      return result;

   VkMemoryRequirements2 reqs = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
   };
   const VkImageMemoryRequirementsInfo2 reqs_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
      .image = *image_out,
   };
   kk_GetImageMemoryRequirements2(device, &reqs_info, &reqs);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.memoryRequirements.size,
      .memoryTypeIndex = ffs(reqs.memoryRequirements.memoryTypeBits) - 1,
   };
   result = kk_AllocateMemory(device, &alloc, NULL, memory_out);
   if (result == VK_SUCCESS) {
      const VkBindImageMemoryInfo bind = {
         .sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
         .image = *image_out,
         .memory = *memory_out,
      };
      result = kk_BindImageMemory2(device, 1, &bind);
      if (result != VK_SUCCESS)
         kk_FreeMemory(device, *memory_out, NULL);
   }
   if (result != VK_SUCCESS)
      kk_DestroyImage(device, *image_out, NULL);
   return result;
}

/* NULL if it could not be created: the loop then uses the compressed image. */
static struct kk_image *
kk_loop_image_locked(struct kk_device *dev, struct kk_image *image)
{
   if (!image->loop.image && !image->loop.failed) {
      VkImage handle;
      VkDeviceMemory memory;
      VkResult result = kk_loop_image_create(dev, image, &handle, &memory);
      if (result == VK_SUCCESS) {
         image->loop.memory = memory;
         image->loop.image = kk_image_from_handle(handle);
      } else {
         image->loop.failed = true;
         mesa_logw("compress_targets: no memory for a feedback loop on a "
                   "%ux%u image, which may show corruption",
                   image->vk.extent.width, image->vk.extent.height);
      }
   }
   return image->loop.image;
}

void
kk_loop_image_finish(struct kk_device *dev, struct kk_image *image)
{
   if (!image->loop.image)
      return;
   VkDevice device = kk_device_to_handle(dev);
   kk_DestroyImage(device, kk_image_to_handle(image->loop.image), NULL);
   kk_FreeMemory(device, image->loop.memory, NULL);
}

static VkResult
kk_loop_view_create(struct kk_device *dev, const struct kk_image_view *view,
                    struct kk_image *image, VkImageView *view_out)
{
   VkImageViewMinLodCreateInfoEXT min_lod = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
      .minLod = view->vk.min_lod,
   };
   const VkImageViewUsage2CreateInfoKHR usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_2_CREATE_INFO_KHR,
      .pNext = view->vk.min_lod > view->vk.base_mip_level ? &min_lod : NULL,
      .usage = view->vk.usage,
   };
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &usage,
      .flags = view->vk.create_flags,
      .image = kk_image_to_handle(image),
      .viewType = view->vk.view_type,
      .format = view->vk.view_format,
      .components = view->vk.swizzle,
      .subresourceRange = {
         .aspectMask = view->vk.aspects,
         .baseMipLevel = view->vk.base_mip_level,
         .levelCount = view->vk.level_count,
         .baseArrayLayer = view->vk.base_array_layer,
         .layerCount = view->vk.layer_count,
      },
   };
   return kk_CreateImageView(kk_device_to_handle(dev), &info, NULL, view_out);
}

VkImageView
kk_loop_view_slow(VkImageView handle)
{
   VK_FROM_HANDLE(kk_image_view, view, handle);
   if (!view)
      return handle;
   struct kk_image *image = container_of(view->vk.image, struct kk_image, vk);
   if (!kk_loop_image_needed(image))
      return handle;

   VkImageView loop = p_atomic_read(&view->loop_view);
   if (loop != VK_NULL_HANDLE)
      return loop;

   struct kk_device *dev = container_of(view->vk.base.device, struct kk_device, vk);
   simple_mtx_lock(&kk_loop_lock);
   loop = view->loop_view;
   if (loop == VK_NULL_HANDLE) {
      struct kk_image *loop_image = kk_loop_image_locked(dev, image);
      if (loop_image &&
          kk_loop_view_create(dev, view, loop_image, &loop) == VK_SUCCESS)
         p_atomic_set(&view->loop_view, loop);
      else
         loop = handle;
   }
   simple_mtx_unlock(&kk_loop_lock);
   return loop;
}

static bool
kk_loop_attachment(VkRenderingAttachmentInfo *att)
{
   bool changed = false;
   if (kk_is_loop_layout(att->imageLayout)) {
      const VkImageView view = kk_loop_view_slow(att->imageView);
      changed |= view != att->imageView;
      att->imageView = view;
   }
   if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
       kk_is_loop_layout(att->resolveImageLayout)) {
      const VkImageView view = kk_loop_view_slow(att->resolveImageView);
      changed |= view != att->resolveImageView;
      att->resolveImageView = view;
   }
   return changed;
}

const VkRenderingInfo *
kk_loop_rendering_slow(const VkRenderingInfo *info,
                       struct kk_loop_rendering *loop)
{
   bool changed = false;
   loop->info = *info;
   for (uint32_t i = 0; i < info->colorAttachmentCount; i++) {
      loop->colors[i] = info->pColorAttachments[i];
      changed |= kk_loop_attachment(&loop->colors[i]);
   }
   loop->info.pColorAttachments = loop->colors;
   if (info->pDepthAttachment) {
      loop->depth = *info->pDepthAttachment;
      changed |= kk_loop_attachment(&loop->depth);
      loop->info.pDepthAttachment = &loop->depth;
   }
   if (info->pStencilAttachment) {
      loop->stencil = *info->pStencilAttachment;
      changed |= kk_loop_attachment(&loop->stencil);
      loop->info.pStencilAttachment = &loop->stencil;
   }
   return changed ? &loop->info : info;
}

/* The barrier itself has been recorded. Its scopes need not include copies. */
static void
kk_loop_full_barrier(struct kk_cmd_buffer *cmd)
{
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask =
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   kk_cmd_pipeline_barriers(cmd, 1, &dep);
}

void
kk_loop_transition(struct kk_cmd_buffer *cmd,
                   const VkImageMemoryBarrier2 *barrier)
{
   VK_FROM_HANDLE(kk_image, image, barrier->image);
   if (barrier->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
       !kk_loop_image_needed(image))
      return;

   simple_mtx_lock(&kk_loop_lock);
   struct kk_image *loop = kk_loop_image_locked(kk_cmd_buffer_device(cmd), image);
   simple_mtx_unlock(&kk_loop_lock);
   if (!loop)
      return;

   const bool enter = kk_is_loop_layout(barrier->newLayout);
   const VkImageSubresourceRange *range = &barrier->subresourceRange;
   const uint32_t levels = vk_image_subresource_level_count(&image->vk, range);
   const bool volume = image->vk.image_type == VK_IMAGE_TYPE_3D;
   VkImageCopy2 regions[16];
   assert(levels <= ARRAY_SIZE(regions));
   for (uint32_t i = 0; i < levels; i++) {
      const uint32_t level = range->baseMipLevel + i;
      const VkImageSubresourceLayers layers = {
         .aspectMask = range->aspectMask & image->vk.aspects,
         .mipLevel = level,
         .baseArrayLayer = volume ? 0 : range->baseArrayLayer,
         .layerCount =
            volume ? 1 : vk_image_subresource_layer_count(&image->vk, range),
      };
      regions[i] = (VkImageCopy2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = layers,
         .dstSubresource = layers,
         .extent = vk_image_mip_level_extent(&image->vk, level),
      };
   }
   struct kk_image *src = enter ? image : loop, *dst = enter ? loop : image;
   const VkCopyImageInfo2 copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = kk_image_to_handle(src),
      .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .dstImage = kk_image_to_handle(dst),
      .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = levels,
      .pRegions = regions,
   };
   kk_loop_full_barrier(cmd);
   if (image->implicit_candidate)
      kk_implicit_match_state(cmd, src, dst);
   kk_CmdCopyImage2(kk_cmd_buffer_to_handle(cmd), &copy);
   /* A copy of just the first level has carried the map along. */
   if (levels > 1 && range->baseMipLevel == 0)
      kk_implicit_copy_map(cmd, src, dst);
   kk_loop_full_barrier(cmd);
}
