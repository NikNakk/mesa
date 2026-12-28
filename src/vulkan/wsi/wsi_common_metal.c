/*
 * Copyright 2024 Autodesk, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include "vk_device.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_util.h"

#include "util/cnd_monotonic.h"
#include "util/os_time.h"
#include "util/timespec.h"
#include "util/u_debug.h"
#include "util/u_vector.h"

#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"
#include "wsi_common_metal_layer.h"
#include "wsi_metal_scaling.h"

#include "vulkan/vulkan_core.h"

#include <assert.h>

DEBUG_GET_ONCE_NUM_OPTION(wsi_metal_present_hz, "MESA_VK_WSI_METAL_PRESENT_HZ", 0)

struct wsi_metal {
   struct wsi_interface base;

   struct wsi_device *wsi;

   const VkAllocationCallbacks *alloc;
   VkPhysicalDevice physical_device;
};

static VkResult
wsi_metal_surface_get_support(VkIcdSurfaceBase *surface,
                                 struct wsi_device *wsi_device,
                                 uint32_t queueFamilyIndex,
                                 VkBool32* pSupported)
{
   *pSupported = true;
   return VK_SUCCESS;
}

static const VkPresentModeKHR present_modes[] = {
   VK_PRESENT_MODE_IMMEDIATE_KHR,
   VK_PRESENT_MODE_FIFO_KHR,
};

static VkResult
wsi_metal_surface_get_capabilities(VkIcdSurfaceBase *surface,
                                 struct wsi_device *wsi_device,
                                 VkSurfaceCapabilities2KHR* caps)
{
   VkIcdSurfaceMetal *metal_surface = (VkIcdSurfaceMetal *)surface;
   assert(metal_surface->pLayer);

   wsi_metal_layer_size(metal_surface->pLayer,
      &caps->surfaceCapabilities.currentExtent.width,
      &caps->surfaceCapabilities.currentExtent.height);

   if (!caps->surfaceCapabilities.currentExtent.width && !caps->surfaceCapabilities.currentExtent.height)
      caps->surfaceCapabilities.currentExtent.width = caps->surfaceCapabilities.currentExtent.height = UINT32_MAX;

   /* CAMetalLayer supports double and triple buffering. */
   caps->surfaceCapabilities.minImageCount = 2;
   caps->surfaceCapabilities.maxImageCount = 3;

   caps->surfaceCapabilities.minImageExtent = (VkExtent2D) { 1, 1 };
   caps->surfaceCapabilities.maxImageExtent = (VkExtent2D) {
      wsi_device->maxImageDimension2D,
      wsi_device->maxImageDimension2D,
   };

   caps->surfaceCapabilities.supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.maxImageArrayLayers = 1;

   caps->surfaceCapabilities.supportedCompositeAlpha =
      VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR |
      VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;

   VkImageUsageFlags image_usage = wsi_caps_get_image_usage();

   VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
   if (pdevice->supported_extensions.EXT_attachment_feedback_loop_layout)
      image_usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   VkImageUsageFlags2CreateInfoKHR *usage2 =
      vk_find_struct(caps->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
   if (usage2) {
      usage2->usage = image_usage;
   } else {
      caps->surfaceCapabilities.supportedUsageFlags = image_usage;
   }

   VkSurfaceCapabilitiesPresentId2KHR *pid2 =
      vk_find_struct(caps->pNext, SURFACE_CAPABILITIES_PRESENT_ID_2_KHR);
   if (pid2)
      pid2->presentId2Supported = VK_TRUE;

   VkSurfaceCapabilitiesPresentWait2KHR *pwait2 =
      vk_find_struct(caps->pNext, SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR);
   if (pwait2)
      pwait2->presentWait2Supported = VK_TRUE;

   return VK_SUCCESS;
}

static VkResult
wsi_metal_surface_get_capabilities2(VkIcdSurfaceBase *surface,
                                       struct wsi_device *wsi_device,
                                       const void *info_next,
                                       VkSurfaceCapabilities2KHR* caps)
{
   assert(caps->sType == VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR);

   const VkSurfacePresentModeKHR *present_mode =
      (const VkSurfacePresentModeKHR *)vk_find_struct_const(info_next, SURFACE_PRESENT_MODE_KHR);

   VkResult result =
      wsi_metal_surface_get_capabilities(surface, wsi_device,
                                      caps);

   vk_foreach_struct(sType, ext, caps->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR: {
         VkSurfaceProtectedCapabilitiesKHR *protected = ext;
         protected->supportsProtected = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR: {
         VkSurfacePresentScalingCapabilitiesKHR *scaling = ext;
         scaling->supportedPresentScaling = wsi_device->sw ? 0 :
            VK_PRESENT_SCALING_ONE_TO_ONE_BIT_KHR |
            VK_PRESENT_SCALING_ASPECT_RATIO_STRETCH_BIT_KHR |
            VK_PRESENT_SCALING_STRETCH_BIT_KHR;
         scaling->supportedPresentGravityX = wsi_device->sw ? 0 :
            VK_PRESENT_GRAVITY_MIN_BIT_KHR | VK_PRESENT_GRAVITY_MAX_BIT_KHR |
            VK_PRESENT_GRAVITY_CENTERED_BIT_KHR;
         scaling->supportedPresentGravityY = scaling->supportedPresentGravityX;
         scaling->minScaledImageExtent = caps->surfaceCapabilities.minImageExtent;
         scaling->maxScaledImageExtent = caps->surfaceCapabilities.maxImageExtent;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR: {
         /* Unsupported, just report the input present mode. */
         VkSurfacePresentModeCompatibilityKHR *compat = ext;
         if (compat->pPresentModes) {
            if (compat->presentModeCount) {
               assert(present_mode);
               compat->pPresentModes[0] = present_mode->presentMode;
               compat->presentModeCount = 1;
            }
         } else {
            if (!present_mode)
               wsi_common_vk_warn_once("Use of VkSurfacePresentModeCompatibilityKHR "
                                       "without a VkSurfacePresentModeKHR set. This is an "
                                       "application bug.\n");
            compat->presentModeCount = 1;
         }
         break;
      }

      case VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT: {
         VkPresentTimingSurfaceCapabilitiesEXT *wait = ext;

         wait->presentStageQueries = 0;
         wait->presentTimingSupported = VK_FALSE;
         wait->presentAtAbsoluteTimeSupported = VK_FALSE;
         wait->presentAtRelativeTimeSupported = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SWAPCHAIN_FLAGS_SURFACE_CAPABILITIES_EXT: {
         VkSwapchainFlagsSurfaceCapabilitiesEXT *surface_caps = ext;
         VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);

         if (pdevice->supported_extensions.EXT_multisampled_render_to_swapchain)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT;
         if (pdevice->supported_extensions.KHR_bind_memory2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_id2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_wait2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_swapchain_mutable_format)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
         if (pdevice->supported_extensions.EXT_present_timing)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
         if (pdevice->supported_extensions.KHR_swapchain_maintenance1 ||
             pdevice->supported_extensions.EXT_swapchain_maintenance1)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_DEFERRED_MEMORY_ALLOCATION_BIT_EXT;
      }
      break;

      default:
         /* Ignored */
         break;
      }
   }

   return result;
}

static const VkFormat available_surface_formats[] = {
   VK_FORMAT_B8G8R8A8_SRGB,
   VK_FORMAT_B8G8R8A8_UNORM,
   VK_FORMAT_R16G16B16A16_SFLOAT,
   VK_FORMAT_A2R10G10B10_UNORM_PACK32,
   VK_FORMAT_A2B10G10R10_UNORM_PACK32,
};

static const VkColorSpaceKHR available_surface_color_spaces[] = {
   VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
   VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT,
   VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT,
   VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT,
   VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT,
   VK_COLOR_SPACE_BT709_NONLINEAR_EXT,
   VK_COLOR_SPACE_BT2020_LINEAR_EXT,
   VK_COLOR_SPACE_HDR10_ST2084_EXT,
   VK_COLOR_SPACE_HDR10_HLG_EXT,
   VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT,
   VK_COLOR_SPACE_PASS_THROUGH_EXT,
   VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT,
};

static void
get_sorted_vk_formats(bool force_bgra8_unorm_first, VkFormat *sorted_formats)
{
   for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++)
      sorted_formats[i] = available_surface_formats[i];

   if (force_bgra8_unorm_first) {
      for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++) {
         if (sorted_formats[i] == VK_FORMAT_B8G8R8A8_UNORM) {
            sorted_formats[i] = sorted_formats[0];
            sorted_formats[0] = VK_FORMAT_B8G8R8A8_UNORM;
            break;
         }
      }
   }
}

static VkResult
wsi_metal_surface_get_formats(VkIcdSurfaceBase *icd_surface,
                                 struct wsi_device *wsi_device,
                                 uint32_t* pSurfaceFormatCount,
                                 VkSurfaceFormatKHR* pSurfaceFormats)
{
   VK_FROM_HANDLE(vk_physical_device, pdev, wsi_device->pdevice);
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device->force_bgra8_unorm_first, sorted_formats);
   unsigned color_space_count =
      pdev->instance->enabled_extensions.EXT_swapchain_colorspace
         ? ARRAY_SIZE(available_surface_color_spaces)
         : 1u;

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats); i++) {
      for (unsigned j = 0; j < color_space_count; j++) {
         vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
            f->format = sorted_formats[i];
            f->colorSpace = available_surface_color_spaces[j];
         }
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_metal_surface_get_formats2(VkIcdSurfaceBase *icd_surface,
                                  struct wsi_device *wsi_device,
                                  const void *info_next,
                                  uint32_t* pSurfaceFormatCount,
                                  VkSurfaceFormat2KHR* pSurfaceFormats)
{
   VK_FROM_HANDLE(vk_physical_device, pdev, wsi_device->pdevice);
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device->force_bgra8_unorm_first, sorted_formats);
   unsigned color_space_count =
      pdev->instance->enabled_extensions.EXT_swapchain_colorspace
         ? ARRAY_SIZE(available_surface_color_spaces)
         : 1u;

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats); i++) {
      for (unsigned j = 0; j < color_space_count; j++) {
         vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
            assert(f->sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR);
            f->surfaceFormat.format = sorted_formats[i];
            f->surfaceFormat.colorSpace = available_surface_color_spaces[j];
         }
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_metal_surface_get_present_modes(VkIcdSurfaceBase *surface,
                                       struct wsi_device *wsi_device,
                                       uint32_t* pPresentModeCount,
                                       VkPresentModeKHR* pPresentModes)
{
   if (pPresentModes == NULL) {
      *pPresentModeCount = ARRAY_SIZE(present_modes);
      return VK_SUCCESS;
   }

   *pPresentModeCount = MIN2(*pPresentModeCount, ARRAY_SIZE(present_modes));
   typed_memcpy(pPresentModes, present_modes, *pPresentModeCount);

   return *pPresentModeCount < ARRAY_SIZE(present_modes) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VkResult
wsi_metal_surface_get_present_rectangles(VkIcdSurfaceBase *surface,
                                            struct wsi_device *wsi_device,
                                            uint32_t* pRectCount,
                                            VkRect2D* pRects)
{
   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, pRects, pRectCount);

   vk_outarray_append_typed(VkRect2D, &out, rect) {
      /* We don't know a size so just return the usual "I don't know." */
      *rect = (VkRect2D) {
         .offset = { 0, 0 },
         .extent = { UINT32_MAX, UINT32_MAX },
      };
   }

   return vk_outarray_status(&out);
}

struct wsi_metal_image {
   struct wsi_image base;
   CAMetalDrawable *drawable;
   /* Acquired without a drawable, because of MESA_VK_WSI_METAL_PRESENT_HZ. */
   bool hidden;
   VkExtent2D drawable_extent;
   VkImageBlit2 blit_region;
   void (*cmd_blit_image)(VkCommandBuffer, const VkBlitImageInfo2 *, bool);
};

struct wsi_metal_timing {
   struct wsi_image_timing_request request;
   void *display_link;
};

struct wsi_metal_present_info {
   /* Present info is ref-counted so that, if a lingering present handler is
    * waiting to execute after the swapchain is freed, we can defer freeing it
    * until after we are done. */
   int ref_count;
   bool has_present_wait, has_timing;
   mtx_t mutex;

   struct u_cnd_monotonic present_id_cond;
   uint64_t present_id;
   /* Protected by mutex; callbacks can outlive the swapchain. */
   struct wsi_metal_swapchain *chain;
   /* Optional tail; refresh queries share the mutex with callback lifetime. */
   struct wsi_metal_timing timing[];
};

struct wsi_metal_swapchain {
   struct wsi_swapchain base;

   VkExtent2D extent;
   VkPresentScalingFlagsKHR scaling;
   VkPresentGravityFlagsKHR gravity_x, gravity_y;
   VkFormat vk_format;

   VkIcdSurfaceMetal *surface;

   struct wsi_metal_layer_blit_context *blit_context;
   struct wsi_metal_present_info *present_info;

   uint32_t current_image_index;

   /* When the last image that is shown was acquired. */
   uint64_t last_shown_ns;

   /* VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR */
   bool opaque_composition;

   struct wsi_metal_image images[0];
};
VK_DEFINE_NONDISP_HANDLE_CASTS(wsi_metal_swapchain, base.base, VkSwapchainKHR,
                               VK_OBJECT_TYPE_SWAPCHAIN_KHR)

static struct wsi_metal_present_info *
wsi_metal_create_present_info(bool present_wait, bool timing)
{
   /* Per spec, we cannot use user-provided allocator callbacks from a thread.
    * Since we may free from a lingering present handler, we need to use the
    * default callbacks instead. */
   const VkAllocationCallbacks *allocator = vk_default_allocator();

   struct wsi_metal_present_info *info =
      vk_zalloc(allocator, sizeof(struct wsi_metal_present_info) +
                           (timing ? sizeof(struct wsi_metal_timing) : 0),
                alignof(struct wsi_metal_present_info),
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (info == NULL)
      return NULL;

   int ret = mtx_init(&info->mutex, mtx_plain);
   if (ret != thrd_success) {
      vk_free(allocator, info);
      return NULL;
   }

   if (present_wait && u_cnd_monotonic_init(&info->present_id_cond) != thrd_success) {
      mtx_destroy(&info->mutex);
      vk_free(allocator, info);
      return NULL;
   }

   info->ref_count = 1;
   info->has_present_wait = present_wait;
   info->has_timing = timing;
   return info;
}

static void
wsi_metal_release_present_info(struct wsi_metal_present_info *info)
{
   if (!info)
      return;

   int ref_count = p_atomic_dec_return(&info->ref_count);
   assert(ref_count >= 0);

   if (ref_count)
      return;

   mtx_destroy(&info->mutex);
   if (info->has_present_wait)
      u_cnd_monotonic_destroy(&info->present_id_cond);
   if (info->has_timing)
      wsi_metal_layer_release_display_link(info->timing[0].display_link);

   /* See `wsi_metal_alloc_present_info` */
   vk_free(vk_default_allocator(), info);
}

static void
wsi_metal_retain_present_info(struct wsi_metal_present_info *info)
{
   p_atomic_inc(&info->ref_count);
}

static struct wsi_image *
wsi_metal_swapchain_get_wsi_image(struct wsi_swapchain *wsi_chain,
                                     uint32_t image_index)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;
   return &chain->images[image_index].base;
}

static VkResult
wsi_metal_resize_blit_image(struct wsi_metal_swapchain *chain,
                            struct wsi_metal_image *image, VkExtent2D extent)
{
   if (image->base.blit.image && image->drawable_extent.width == extent.width &&
       image->drawable_extent.height == extent.height)
      return VK_SUCCESS;
   VkImageCreateInfo create = chain->base.image_info.create;
   create.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   /* This drawable wrapper inherits view formats, without source-memory metadata. */
   VkImageUsageFlags2CreateInfoKHR usage = chain->base.image_info.usage2;
   usage.usage |= VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR | VK_IMAGE_USAGE_2_TRANSFER_DST_BIT_KHR;
   usage.pNext = NULL;
   create.pNext = &usage;
   VkImageFormatListCreateInfo formats = chain->base.image_info.format_list;
   if (formats.viewFormatCount) {
      formats.pNext = create.pNext;
      create.pNext = &formats;
   }
   create.extent = (VkExtent3D){extent.width, extent.height, 1};
   VkImage target;
   VkResult result = chain->base.wsi->CreateImage(chain->base.device, &create,
                                                &chain->base.alloc, &target);
   if (result != VK_SUCCESS)
      return result;
   if (image->base.blit.image)
      chain->base.wsi->DestroyImage(chain->base.device, image->base.blit.image,
                                    &chain->base.alloc);
   image->base.blit.image = target;
   image->drawable_extent = extent;
   image->blit_region = wsi_metal_present_region(chain->extent, extent,
      chain->scaling, chain->gravity_x, chain->gravity_y);
   const VkImageBlit2 *region = &image->blit_region;
   bool borders = region->dstOffsets[0].x || region->dstOffsets[0].y ||
      region->dstOffsets[1].x != extent.width || region->dstOffsets[1].y != extent.height;
   image->cmd_blit_image = borders ? chain->base.wsi->metal.cmd_blit_image_with_borders :
                                    chain->base.wsi->metal.cmd_blit_image;
   return VK_SUCCESS;
}

static VkResult
wsi_cmd_blit_image_to_image(const struct wsi_swapchain *chain,
                            const struct wsi_image_info *info,
                            struct wsi_image *image)
{
   /* Should only be called from non-software backends */
   assert(!chain->wsi->sw);
   
   const struct wsi_device *wsi = chain->wsi;
   const struct wsi_metal_swapchain *metal_chain =
      container_of(chain, struct wsi_metal_swapchain, base);
   struct wsi_metal_image *metal_image = container_of(image, struct wsi_metal_image, base);
   VkResult result;
   int queue_count = chain->blit.queue != NULL ? 1 : wsi->queue_family_count;

   for (uint32_t i = 0; i < queue_count; i++) {
      if (!chain->cmd_pools[i])
         continue;

      /* Acquire waited for this image's previous submission before rebinding
       * the drawable. Begin implicitly resets the completed recording; the
       * Metal command pool permits individual command-buffer reset. */
      if (image->blit.cmd_buffers[i] == VK_NULL_HANDLE) {
         const VkCommandBufferAllocateInfo cmd_buffer_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = chain->cmd_pools[i],
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
         };
         result = wsi->AllocateCommandBuffers(chain->device, &cmd_buffer_info,
                                             &image->blit.cmd_buffers[i]);
         if (result != VK_SUCCESS)
            return result;
      }

      const VkCommandBufferBeginInfo begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      result = wsi->BeginCommandBuffer(image->blit.cmd_buffers[i], &begin_info);
      if (result != VK_SUCCESS)
         return result;

      if (metal_image->hidden) {
         /* Nothing to copy to, but the present still submits this. */
         result = wsi->EndCommandBuffer(image->blit.cmd_buffers[i]);
         if (result != VK_SUCCESS)
            return result;
         continue;
      }

      VkImageMemoryBarrier img_mem_barriers[] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = NULL,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image->image,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = 0,
               .levelCount = 1,
               .baseArrayLayer = 0,
               .layerCount = 1,
            },
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = NULL,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image->blit.image,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = 0,
               .levelCount = 1,
               .baseArrayLayer = 0,
               .layerCount = 1,
            },
         },
      };
      const uint32_t img_mem_barrier_count = 2;
      wsi->CmdPipelineBarrier(image->blit.cmd_buffers[i],
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0,
                              0, NULL,
                              0, NULL,
                              img_mem_barrier_count, img_mem_barriers);

      const VkBlitImageInfo2 blit_info = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = image->image,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = image->blit.image,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &metal_image->blit_region,
         .filter = VK_FILTER_NEAREST,
      };

      /* The reason we perform a blit instead of a copy is because we dropped
       * the alpha when setting up the Metal layer so we need to work around
       * that. This is due to a Metal bug.
       */
      metal_image->cmd_blit_image(image->blit.cmd_buffers[i], &blit_info,
                                  metal_chain->opaque_composition);

      img_mem_barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      img_mem_barriers[0].dstAccessMask = 0;
      img_mem_barriers[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      img_mem_barriers[0].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
      img_mem_barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      img_mem_barriers[1].dstAccessMask = 0;
      img_mem_barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      img_mem_barriers[1].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
      wsi->CmdPipelineBarrier(image->blit.cmd_buffers[i],
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                              0,
                              0, NULL,
                              0, NULL,
                              img_mem_barrier_count, img_mem_barriers);

      result = wsi->EndCommandBuffer(image->blit.cmd_buffers[i]);
      if (result != VK_SUCCESS)
         return result;

      wsi->metal.encode_drawable_present(image->blit.cmd_buffers[i], metal_image->drawable);
   }

   return result;
}

/* Limits how often the window is updated. A VR game's window only mirrors the
 * headset, but the window server composites the desktop again for each of its
 * frames. The other frames are acquired and presented as usual, without a
 * drawable, a copy or a wait for the display. */
static bool
wsi_metal_hide_next_image(const struct wsi_metal_swapchain *chain, uint64_t now)
{
   const int64_t hz = debug_get_option_wsi_metal_present_hz();
   if (hz <= 0 || chain->base.wsi->sw || !chain->last_shown_ns)
      return false;
   return now - chain->last_shown_ns < 1000000000ull / (uint64_t)hz;
}

static VkResult
wsi_metal_swapchain_acquire_next_image(struct wsi_swapchain *wsi_chain,
                                       const VkAcquireNextImageInfoKHR *info,
                                       uint32_t *image_index)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;
   /* The usual infinite acquire does not need a host-clock query. */
   uint64_t deadline = info->timeout == UINT64_MAX ? UINT64_MAX :
      os_time_get_absolute_timeout(info->timeout);

   VkExtent2D target = chain->extent;
   if (chain->scaling) {
      wsi_metal_layer_size(chain->surface->pLayer, &target.width, &target.height);
      if (!target.width || !target.height)
         return info->timeout ? VK_TIMEOUT : VK_NOT_READY;
      wsi_metal_layer_set_drawable_size(chain->surface->pLayer, target.width, target.height);
   }
   uint32_t next = chain->current_image_index;
   while (chain->images[next].drawable || chain->images[next].hidden) {
      next = (next + 1) % chain->base.image_count;
      if (next == chain->current_image_index)
         return info->timeout ? VK_TIMEOUT : VK_NOT_READY;
   }
   /* The previous present fence protects the recorded blit and its image. */
   if (chain->base.fences[next]) {
      VkResult result = chain->base.wsi->WaitForFences(chain->base.device, 1,
         &chain->base.fences[next], true, info->timeout);
      if (result != VK_SUCCESS)
         return result == VK_TIMEOUT && !info->timeout ? VK_NOT_READY : result;
   }
   const uint64_t now = os_time_get_nano();
   if (wsi_metal_hide_next_image(chain, now)) {
      struct wsi_metal_image *image = &chain->images[next];
      image->hidden = true;
      VkResult result = wsi_cmd_blit_image_to_image(wsi_chain, &wsi_chain->image_info, &image->base);
      if (result != VK_SUCCESS) {
         image->hidden = false;
         return result;
      }
      chain->current_image_index = (next + 1) % chain->base.image_count;
      *image_index = next;
      return VK_SUCCESS;
   }
   while (1) {
      /* Try to acquire an drawable. Unfortunately we might block for up to 1 second. */
      CAMetalDrawable *drawable = wsi_metal_layer_acquire_drawable(chain->surface->pLayer);
      if (drawable) {
         uint32_t i = next;
         chain->current_image_index = (i + 1) % chain->base.image_count;
         struct wsi_metal_image *image = &chain->images[i];
         *image_index = i;
         if (!wsi_chain->wsi->sw) {
            VkResult result = wsi_metal_resize_blit_image(chain, image, target);
            if (result != VK_SUCCESS) {
               wsi_metal_release_drawable(drawable);
               return result;
            }
         }
         image->drawable = drawable;
         if (!wsi_chain->wsi->sw) {
            chain->base.wsi->metal.bind_drawable_to_vkimage(image->base.blit.image,
                                                            image->drawable);
            /* Since present images will only be backed by MTLTextures after acquisition,
             * we need to re-record the command buffer so it uses the new drawable. */
            VkResult result = wsi_cmd_blit_image_to_image(wsi_chain, &wsi_chain->image_info, &image->base);
            if (result != VK_SUCCESS) {
               wsi_metal_release_drawable(image->drawable);
               image->drawable = NULL;
               return result;
            }
         }
         chain->last_shown_ns = now;
         return VK_SUCCESS;
      }

      /* Check for timeout. */
      if (deadline != UINT64_MAX && os_time_get_nano() >= deadline)
         return info->timeout ? VK_TIMEOUT : VK_NOT_READY;
   }
}

static VkResult
wsi_metal_swapchain_release_images(struct wsi_swapchain *wsi_chain,
                                   uint32_t count, const uint32_t *indices)
{
   const struct wsi_device *wsi = wsi_chain->wsi;
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;
   const uint32_t queue_count = chain->base.blit.queue != NULL ? 1 :
                                wsi->queue_family_count;

   for (uint32_t idx = 0; idx < count; idx++) {
      struct wsi_metal_image *image = &chain->images[indices[idx]];

      if (!wsi->sw) {
         /* Free the command buffers recording the drawable present, in case
          * they retain any references */
         for (uint32_t queue_idx = 0; queue_idx < queue_count; queue_idx++) {
            wsi->FreeCommandBuffers(
               chain->base.device, chain->base.cmd_pools[queue_idx], 1u,
               &image->base.blit.cmd_buffers[queue_idx]);
            image->base.blit.cmd_buffers[queue_idx] = NULL;
         }
      }

      if (image->drawable) {
         wsi_metal_release_drawable(image->drawable);
         image->drawable = NULL;
      }
      image->hidden = false;
   }

   return VK_SUCCESS;
}

static void
wsi_metal_swapchain_set_present_mode(struct wsi_swapchain *wsi_chain,
                                     VkPresentModeKHR mode)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   const bool immediate_mode = mode == VK_PRESENT_MODE_IMMEDIATE_KHR;
   wsi_metal_layer_set_immediate(chain->surface->pLayer, immediate_mode);
}

static uint64_t
wsi_metal_poll_refresh_duration(struct wsi_swapchain *wsi_chain, uint64_t *interval)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   *interval = 0; /* CoreVideo nominal duration does not assert fixed-rate pacing. */
   struct wsi_metal_present_info *info = chain->present_info;
   mtx_lock(&info->mutex);
   uint64_t duration = wsi_metal_layer_refresh_duration(chain->surface->pLayer,
                                                       &info->timing[0].display_link);
   mtx_unlock(&info->mutex);
   return duration;
}

static void
wsi_metal_set_timing_request(struct wsi_swapchain *wsi_chain,
                            const struct wsi_image_timing_request *request)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   chain->present_info->timing[0].request = *request;
   if (request->feedback) {
      uint64_t interval;
      uint64_t duration = wsi_metal_poll_refresh_duration(wsi_chain, &interval);
      if (duration)
         wsi_swapchain_present_timing_update_refresh_rate(wsi_chain, duration, interval, 0);
   }
}

static void
wsi_metal_present_complete(void *present_info_ptr, uint64_t present_id,
                           uint64_t timing_serial, uint32_t image_index, uint64_t actual_time)
{
   struct wsi_metal_present_info *present_info = present_info_ptr;

   mtx_lock(&present_info->mutex);
   struct wsi_metal_swapchain *chain = present_info->chain;
   if (chain && timing_serial) {
      if (actual_time) {
         wsi_swapchain_present_timing_notify_completion(&chain->base, timing_serial,
                                                        actual_time, &chain->images[image_index].base);
      } else {
         /* Only displayed images have past presentation timings. Remove skipped
          * drawables so they cannot block delivery of later real feedback. */
         mtx_lock(&chain->base.present_timing.lock);
         for (size_t i = 0; i < chain->base.present_timing.timings_count; i++) {
            if (chain->base.present_timing.timings[i].serial != timing_serial)
               continue;
            memmove(&chain->base.present_timing.timings[i],
                    &chain->base.present_timing.timings[i + 1],
                    (--chain->base.present_timing.timings_count - i) *
                       sizeof(chain->base.present_timing.timings[0]));
            break;
         }
         mtx_unlock(&chain->base.present_timing.lock);
      }
   }
   if (present_id > present_info->present_id) {
      present_info->present_id = present_id;
      u_cnd_monotonic_broadcast(&present_info->present_id_cond);
   }
   mtx_unlock(&present_info->mutex);

   wsi_metal_release_present_info(present_info);
}

static void
wsi_metal_notify_presented(struct wsi_metal_swapchain *chain, uint32_t image_index,
                           uint64_t present_id, uint64_t timing_serial)
{
   const struct wsi_metal_image *image = &chain->images[image_index];

   if (image->hidden) /* Like a drawable that the display skipped. */
      wsi_metal_present_complete(chain->present_info, present_id, timing_serial, image_index, 0);
   else
      wsi_metal_layer_add_presented_handler(image->drawable, wsi_metal_present_complete,
                                            chain->present_info, present_id, timing_serial,
                                            image_index);
}

static ALWAYS_INLINE VkResult
wsi_metal_present(struct wsi_swapchain *wsi_chain, uint32_t image_index,
                  uint64_t target_time, bool timed)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;

   assert(image_index < chain->base.image_count);

   struct wsi_metal_image *image = &chain->images[image_index];

   if (image->hidden) {
      image->hidden = false;
   } else if (wsi_chain->wsi->sw) {
      wsi_metal_layer_blit_and_present(chain->blit_context,
         &image->drawable,
         image->base.cpu_map,
         chain->extent.width, chain->extent.height,
         image->base.row_pitches[0], target_time);
   } else {
      /* Blit is already recorded, just present now */
      if (timed)
         wsi_metal_layer_present_at_time(&image->drawable, target_time,
                                         wsi_chain->wsi->metal.present_drawable);
      else
         wsi_metal_layer_present(&image->drawable,
                                 wsi_chain->wsi->metal.present_drawable);
   }

   if (chain->scaling)
      return VK_SUCCESS;

   uint32_t width = 0u, height = 0u;
   wsi_metal_layer_size(chain->surface->pLayer, &width, &height);
   bool is_optimal = width == chain->extent.width && height == chain->extent.height;
   return is_optimal ? VK_SUCCESS : VK_SUBOPTIMAL_KHR;
}

static VkResult
wsi_metal_swapchain_queue_present(struct wsi_swapchain *wsi_chain,
                                  uint32_t image_index, uint64_t present_id,
                                  const VkPresentRegionKHR *damage)
{
   return wsi_metal_present(wsi_chain, image_index, 0, false);
}

static VkResult
wsi_metal_swapchain_queue_present_with_wait(struct wsi_swapchain *wsi_chain,
                                           uint32_t image_index, uint64_t present_id,
                                           const VkPresentRegionKHR *damage)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   if (present_id) {
      wsi_metal_retain_present_info(chain->present_info);
      wsi_metal_notify_presented(chain, image_index, present_id, 0);
   }
   return wsi_metal_present(wsi_chain, image_index, 0, false);
}

static VkResult
wsi_metal_swapchain_queue_present_with_feedback(struct wsi_swapchain *wsi_chain,
                                                uint32_t image_index,
                                                uint64_t present_id,
                                                const VkPresentRegionKHR *damage)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   struct wsi_metal_present_info *info = chain->present_info;
   const struct wsi_image_timing_request *request = &info->timing[0].request;
   uint64_t timing_serial = request->feedback ? request->serial : 0;
   uint64_t wait_id = wsi_chain->present_wait_enabled ? present_id : 0;
   if (wait_id || timing_serial) {
      wsi_metal_retain_present_info(info);
      wsi_metal_notify_presented(chain, image_index, wait_id, timing_serial);
   }
   return wsi_metal_present(wsi_chain, image_index, request->time, true);
}

static VkResult
wsi_metal_swapchain_wait_for_present(struct wsi_swapchain *wsi_chain,
                                     uint64_t waitValue,
                                     uint64_t timeout)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   struct wsi_metal_present_info *present_info = chain->present_info;

   struct timespec abs_timespec;
   uint64_t abs_timeout = 0;

   if (timeout != 0)
      abs_timeout = os_time_get_absolute_timeout(timeout);

   /* Need to observe that the swapchain semaphore has been unsignalled,
    * as this is guaranteed when a present is complete. */
   VkResult result = wsi_swapchain_wait_for_present_semaphore(
      &chain->base, waitValue, timeout);
   if (result != VK_SUCCESS)
      return result;

   timespec_from_nsec(&abs_timespec, abs_timeout);

   mtx_lock(&present_info->mutex);
   while (present_info->present_id < waitValue) {
      int ret = u_cnd_monotonic_timedwait(&present_info->present_id_cond,
                                          &present_info->mutex,
                                          &abs_timespec);
      if (ret == thrd_timedout) {
         result = VK_TIMEOUT;
         break;
      }
      if (ret != thrd_success) {
         result = VK_ERROR_DEVICE_LOST;
         break;
      }
   }

   mtx_unlock(&present_info->mutex);
   return result;
}

static void
wsi_metal_swapchain_set_hdr_metadata(struct wsi_swapchain *wsi_chain,
                                     const VkHdrMetadataEXT* pMetadata)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;
   wsi_metal_layer_set_hdr_metadata(chain->surface->pLayer, pMetadata);
}

static void
wsi_metal_destroy_image(const struct wsi_metal_swapchain *metal_chain,
                        struct wsi_metal_image *metal_image)
{
   const struct wsi_swapchain *chain = &metal_chain->base;
   const struct wsi_device *wsi = chain->wsi;
   struct wsi_image *image = &metal_image->base;

   /* Software backends can just call common and return */
   if (wsi->sw) {
      wsi_destroy_image(chain, image);
      return;
   }

   if (image->blit.cmd_buffers) {
      int queue_count =
         chain->blit.queue != NULL ? 1 : wsi->queue_family_count;

      for (uint32_t i = 0; i < queue_count; i++) {
         if (!chain->cmd_pools[i])
            continue;
         wsi->FreeCommandBuffers(chain->device, chain->cmd_pools[i],
                                 1, &image->blit.cmd_buffers[i]);
      }
      vk_free(&chain->alloc, image->blit.cmd_buffers);
      image->blit.cmd_buffers = NULL;
   }

   wsi_destroy_image(chain, image);
}

static VkResult
wsi_metal_create_image(const struct wsi_metal_swapchain *metal_chain,
                       const struct wsi_image_info *info,
                       struct wsi_metal_image *metal_image)
{
   const struct wsi_swapchain *chain = &metal_chain->base;
   const struct wsi_device *wsi = chain->wsi;
   struct wsi_image *image = &metal_image->base;

   VkResult result = wsi_create_image(chain, info, image);

   /* Software backends can just call common and return */
   if (wsi->sw || result != VK_SUCCESS)
      return result;

   result = wsi_metal_resize_blit_image((struct wsi_metal_swapchain *)metal_chain,
                                       metal_image, metal_chain->extent);
   if (result != VK_SUCCESS)
      wsi_metal_destroy_image(metal_chain, metal_image);

   return result;
}

static VkResult
wsi_metal_swapchain_destroy(struct wsi_swapchain *wsi_chain,
                               const VkAllocationCallbacks *pAllocator)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;

   /* Exclude callbacks before destroying images, timing history or locks. */
   if (chain->present_info) {
      mtx_lock(&chain->present_info->mutex);
      chain->present_info->chain = NULL;
      mtx_unlock(&chain->present_info->mutex);
   }

   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      struct wsi_metal_image *image = &chain->images[i];
      if (image->drawable) {
         wsi_metal_release_drawable(image->drawable);
         image->drawable = NULL;
      }

      if (image != VK_NULL_HANDLE)
         wsi_metal_destroy_image(chain, image);
   }

   if (chain->base.wsi->sw)
      wsi_destroy_metal_layer_blit_context(chain->blit_context);

   wsi_metal_release_present_info(chain->present_info);

   if (chain->base.blit.queue && chain->base.wsi->metal.get_mtl4_command_queue) {
      void *mtl4_queue = chain->base.wsi->metal.get_mtl4_command_queue(
         vk_queue_to_handle(chain->base.blit.queue));
      if (mtl4_queue)
         wsi_metal_layer_remove_queue_resident(chain->surface->pLayer, mtl4_queue);
   }

   wsi_swapchain_finish(&chain->base);

   vk_free(pAllocator, chain);

   return VK_SUCCESS;
}

static VkResult
wsi_metal_surface_create_swapchain(VkIcdSurfaceBase *icd_surface,
                                      VkDevice device,
                                      struct wsi_device *wsi_device,
                                      const VkSwapchainCreateInfoKHR* pCreateInfo,
                                      const VkAllocationCallbacks* pAllocator,
                                      struct wsi_swapchain **swapchain_out)
{
   VK_FROM_HANDLE(vk_device, vk_device, device);
   VkIcdSurfaceMetal *metal_surface = (VkIcdSurfaceMetal *)icd_surface;
   assert(metal_surface->pLayer);

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);

   const int num_images = pCreateInfo->minImageCount;
   const bool opaque_composition =
      pCreateInfo->compositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
   const bool immediate_mode =
      pCreateInfo->presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR;

   /* Non-software implementations need to work around a Metal bug
    * when presenting through Metal4. This is accomplished through
    * setting the layer's opaque value to false. And since we will
    * be blitting to the drawable, which means rendering, we can
    * set the framebuffer only usage.
    */
   const bool layer_opaque = opaque_composition && wsi_device->sw;
   const bool framebuffer_only = !wsi_device->sw;

   const VkSwapchainPresentScalingCreateInfoKHR *scaling =
      vk_find_struct_const(pCreateInfo->pNext, SWAPCHAIN_PRESENT_SCALING_CREATE_INFO_KHR);
   const VkPresentScalingFlagsKHR behavior = !wsi_device->sw && scaling ? scaling->scalingBehavior : 0;
   VkExtent2D target = pCreateInfo->imageExtent;
   if (behavior) {
      wsi_metal_layer_size(metal_surface->pLayer, &target.width, &target.height);
      target.width = MAX2(target.width, 1);
      target.height = MAX2(target.height, 1);
   }
   VkResult result = wsi_metal_layer_configure(metal_surface->pLayer,
      target.width, target.height,
      num_images, pCreateInfo->imageFormat, pCreateInfo->imageColorSpace,
      layer_opaque, immediate_mode, framebuffer_only);
   if (result != VK_SUCCESS)
      return result;
   /* The layer stays non-opaque for the workaround above, but every image is
    * blitted with alpha 1 when the swapchain composes opaquely.
    */
   wsi_metal_layer_set_opaque_composition(metal_surface->pLayer,
                                          opaque_composition);

   struct wsi_metal_swapchain *chain;
   size_t size = sizeof(*chain) + num_images * sizeof(chain->images[0]);
   chain = vk_zalloc(pAllocator, size, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (chain == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   /* Software drivers cannot render to an MTLTexture as of now. Rendering to
    * MTLTexture could be supported, but outside of the scope of adding a
    * Metal backend that uses MTLTexture as render target. The software path
    * will render to a CPU texture, and blit it to the presentation MTLTexture
    * at the last moment. */
   const bool is_sw_driver = wsi_device->sw;
   struct wsi_cpu_image_params cpu_params = {
      .base.image_type = WSI_IMAGE_TYPE_CPU,
   };
   struct wsi_base_image_params metal_params = {
      .image_type = WSI_IMAGE_TYPE_METAL,
   };
   struct wsi_base_image_params *params = is_sw_driver ? &cpu_params.base : &metal_params;

   result = wsi_swapchain_init(wsi_device, &chain->base, device,
                               pCreateInfo, params, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_chain_alloc;

   chain->base.destroy = wsi_metal_swapchain_destroy;
   chain->base.get_wsi_image = wsi_metal_swapchain_get_wsi_image;
   chain->base.acquire_next_image = wsi_metal_swapchain_acquire_next_image;
   chain->base.release_images = wsi_metal_swapchain_release_images;
   chain->base.set_present_mode = wsi_metal_swapchain_set_present_mode;
   chain->base.queue_present = wsi_metal_swapchain_queue_present;
   chain->base.wait_for_present = wsi_metal_swapchain_wait_for_present;
   chain->base.wait_for_present2 = wsi_metal_swapchain_wait_for_present;
   chain->base.set_hdr_metadata = wsi_metal_swapchain_set_hdr_metadata;
   chain->base.present_mode = wsi_swapchain_get_present_mode(wsi_device, pCreateInfo);
   chain->base.image_count = num_images;
   chain->extent = pCreateInfo->imageExtent;
   chain->scaling = behavior;
   chain->gravity_x = scaling ? scaling->presentGravityX : 0;
   chain->gravity_y = scaling ? scaling->presentGravityY : 0;
   chain->vk_format = pCreateInfo->imageFormat;
   chain->surface = metal_surface;
   chain->current_image_index = 0;
   chain->opaque_composition = opaque_composition;

   const bool timing_enabled = vk_device->enabled_extensions.GOOGLE_display_timing ||
      (pCreateInfo->flags & VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT);
   if (chain->base.present_wait_enabled || timing_enabled) {
      chain->present_info = wsi_metal_create_present_info(chain->base.present_wait_enabled,
                                                         timing_enabled);
      if (chain->present_info == NULL) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail_present_info;
      }
      chain->present_info->chain = chain;
      chain->base.queue_present = timing_enabled ?
         wsi_metal_swapchain_queue_present_with_feedback :
         wsi_metal_swapchain_queue_present_with_wait;
   }

   if (timing_enabled) {
      chain->base.set_timing_request = wsi_metal_set_timing_request;
      chain->base.poll_early_refresh = wsi_metal_poll_refresh_duration;
   }
   /* CAMetalDrawable times use the Mach host clock in seconds, expressed here
    * as nanoseconds. No scheduled callback time is used as presentation time. */
   chain->base.present_timing.time_domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR;

   if (chain->base.blit.queue && wsi_device->metal.get_mtl4_command_queue) {
      void *mtl4_queue = wsi_device->metal.get_mtl4_command_queue(
         vk_queue_to_handle(chain->base.blit.queue));
      if (mtl4_queue)
         wsi_metal_layer_make_queue_resident(metal_surface->pLayer, mtl4_queue);
   }

   uint32_t created_image_count = 0;
   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      result = wsi_metal_create_image(chain, &chain->base.image_info,
                                      &chain->images[i]);
      if (result != VK_SUCCESS)
         goto fail_init_images;

      chain->images[i].drawable = NULL;
      created_image_count++;
   }

   if (is_sw_driver)
      chain->blit_context = wsi_create_metal_layer_blit_context();

   *swapchain_out = &chain->base;

   return VK_SUCCESS;

fail_init_images:
   for (uint32_t i = 0; i < created_image_count; i++)
      wsi_metal_destroy_image(chain, &chain->images[i]);

   wsi_metal_release_present_info(chain->present_info);

fail_present_info:
   wsi_swapchain_finish(&chain->base);

fail_chain_alloc:
   vk_free(pAllocator, chain);

   return result;
}

VkResult
wsi_metal_init_wsi(struct wsi_device *wsi_device,
                    const VkAllocationCallbacks *alloc,
                    VkPhysicalDevice physical_device)
{
   struct wsi_metal *wsi;
   VkResult result;

   wsi = vk_alloc(alloc, sizeof(*wsi), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!wsi) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   wsi->physical_device = physical_device;
   wsi->alloc = alloc;
   wsi->wsi = wsi_device;

   wsi->base.get_support = wsi_metal_surface_get_support;
   wsi->base.get_capabilities2 = wsi_metal_surface_get_capabilities2;
   wsi->base.get_formats = wsi_metal_surface_get_formats;
   wsi->base.get_formats2 = wsi_metal_surface_get_formats2;
   wsi->base.get_present_modes = wsi_metal_surface_get_present_modes;
   wsi->base.get_present_rectangles = wsi_metal_surface_get_present_rectangles;
   wsi->base.create_swapchain = wsi_metal_surface_create_swapchain;

   wsi_device->wsi[VK_ICD_WSI_PLATFORM_METAL] = &wsi->base;

   return VK_SUCCESS;

fail:
   wsi_device->wsi[VK_ICD_WSI_PLATFORM_METAL] = NULL;

   return result;
}

void
wsi_metal_finish_wsi(struct wsi_device *wsi_device,
                    const VkAllocationCallbacks *alloc)
{
   struct wsi_metal *wsi =
      (struct wsi_metal *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_METAL];
   if (!wsi)
      return;

   vk_free(alloc, wsi);
}

VKAPI_ATTR VkResult VKAPI_CALL
wsi_CreateMetalSurfaceEXT(
   VkInstance _instance,
   const VkMetalSurfaceCreateInfoEXT* pCreateInfo,
   const VkAllocationCallbacks* pAllocator,
   VkSurfaceKHR* pSurface)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   VkIcdSurfaceMetal *surface;

   surface = vk_alloc2(&instance->alloc, pAllocator, sizeof *surface, 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (surface == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   surface->base.platform = VK_ICD_WSI_PLATFORM_METAL;
   surface->pLayer = pCreateInfo->pLayer;
   assert(surface->pLayer);

   *pSurface = VkIcdSurfaceBase_to_handle(&surface->base);
   return VK_SUCCESS;
}

static VkResult
wsi_metal_create_mem(const struct wsi_swapchain *chain,
                     const struct wsi_image_info *info,
                     struct wsi_image *image)
{
   assert(chain->blit.type == WSI_SWAPCHAIN_IMAGE_BLIT);

   const struct wsi_device *wsi = chain->wsi;

   VkMemoryRequirements requirements;
   wsi->GetImageMemoryRequirements(chain->device, image->image, &requirements);

   struct wsi_memory_allocate_info memory_wsi_info = {
      .sType = VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA,
      .pNext = NULL,
      .implicit_sync = false,
   };
   VkMemoryDedicatedAllocateInfo image_mem_dedicated_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .pNext = &memory_wsi_info,
      .image = image->image,
      .buffer = VK_NULL_HANDLE,
   };
   VkMemoryAllocateInfo image_mem_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &image_mem_dedicated_info,
      .allocationSize = requirements.size,
      .memoryTypeIndex = wsi_select_device_memory_type(wsi, requirements.memoryTypeBits),
   };

   return wsi->AllocateMemory(chain->device, &image_mem_info,
                              &chain->alloc, &image->memory);
}

static VkResult
wsi_metal_allocate_command_buffer(const struct wsi_swapchain *chain,
                                  const struct wsi_image_info *info,
                                  struct wsi_image *image)
{
   const struct wsi_device *wsi = chain->wsi;
   /* One reusable recording per image and queue, protected by the image fence. */
   int cmd_buffer_count =
      chain->blit.queue != NULL ? 1 : wsi->queue_family_count;
   image->blit.cmd_buffers =
      vk_zalloc(&chain->alloc,
                sizeof(VkCommandBuffer) * cmd_buffer_count, 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   return image->blit.cmd_buffers ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}

/* Common utilities required by wsi_common.c */
VkResult
wsi_metal_configure_image(const struct wsi_swapchain *chain,
                          const VkSwapchainCreateInfoKHR *pCreateInfo,
                          const struct wsi_metal_image_params *params,
                          struct wsi_image_info *info)
{
   VkResult result =
      wsi_configure_image(chain, pCreateInfo, 0, info);
   if (result != VK_SUCCESS)
      return result;

   if (chain->blit.type != WSI_SWAPCHAIN_NO_BLIT) {
      info->create.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      info->usage2.usage |= VK_IMAGE_USAGE_2_TRANSFER_SRC_BIT_KHR;
      info->wsi.blit_src = true;
      info->finish_create = wsi_metal_allocate_command_buffer;
      info->select_image_memory_type = wsi_select_device_memory_type;
      info->create_mem = wsi_metal_create_mem;
   }

   return VK_SUCCESS;
}
