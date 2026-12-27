/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "mtl_texture.h"

/* TODO_LUNARG Remove */
#include "kk_image_layout.h"

/* TODO_LUNARG Remove */
#include "vulkan/vulkan.h"

#include <Metal/MTLTexture.h>

void
mtl_texture_get_info(mtl_texture *texture, struct mtl_texture_info *info)
{
   @autoreleasepool {
      id<MTLTexture> tex = (id<MTLTexture>)texture;
      id<MTLTexture> base = tex;
      while (base.parentTexture)
         base = base.parentTexture;
      *info = (struct mtl_texture_info) {
         .format = (uint32_t)tex.pixelFormat,
         .usage = (uint32_t)tex.usage,
         .storage_mode = (uint32_t)tex.storageMode,
         .samples = (uint32_t)tex.sampleCount,
         .base_texture = (const void *)base,
      };
   }
}

uint64_t
mtl_texture_get_gpu_resource_id(mtl_texture *texture)
{
   @autoreleasepool {
      id<MTLTexture> tex = (id<MTLTexture>)texture;
      return (uint64_t)[tex gpuResourceID]._impl;
   }
}

uint32_t
mtl_texture_first_mipmap_in_tail(mtl_texture *texture)
{
   @autoreleasepool {
      id<MTLTexture> tex = (id<MTLTexture>)texture;
      return [tex firstMipmapInTail];
   }
}

/* TODO_KOSMICKRISP This should be part of the mapping */
static uint32_t
mtl_texture_view_type(uint32_t type, uint8_t sample_count)
{
   switch (type) {
   case VK_IMAGE_VIEW_TYPE_1D:
      return MTLTextureType1D;
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      return MTLTextureType1DArray;
   case VK_IMAGE_VIEW_TYPE_2D:
      return sample_count > 1u ? MTLTextureType2DMultisample : MTLTextureType2D;;
   case VK_IMAGE_VIEW_TYPE_CUBE:
      return MTLTextureTypeCube;
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return MTLTextureTypeCubeArray;
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      return sample_count > 1u ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray;
   case VK_IMAGE_VIEW_TYPE_3D:
      return MTLTextureType3D;
   default:
      assert(false && "Unsupported VkViewType");
      return MTLTextureType1D;
   }
}

static MTLTextureSwizzle
mtl_texture_swizzle(enum pipe_swizzle swizzle)
{
   const MTLTextureSwizzle map[] =
      {
         [PIPE_SWIZZLE_X] = MTLTextureSwizzleRed,
         [PIPE_SWIZZLE_Y] = MTLTextureSwizzleGreen,
         [PIPE_SWIZZLE_Z] = MTLTextureSwizzleBlue,
         [PIPE_SWIZZLE_W] = MTLTextureSwizzleAlpha,
         [PIPE_SWIZZLE_0] = MTLTextureSwizzleZero,
         [PIPE_SWIZZLE_1] = MTLTextureSwizzleOne,
      };

   return map[swizzle];
}

bool
mtl_texture_view_min_lod_supported(void)
{
#if defined(MAC_OS_VERSION_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= MAC_OS_VERSION_27_0
   if (@available(macOS 27, *)) return true;
#endif
   return false;
}

static mtl_texture *
mtl_texture_view(mtl_texture *texture, const struct kk_view_layout *layout, bool swizzle)
{
   @autoreleasepool {
      id<MTLTexture> tex = (id<MTLTexture>)texture;
      MTLTextureType type = tex.textureType == MTLTextureTypeTextureBuffer ?
         MTLTextureTypeTextureBuffer : mtl_texture_view_type(layout->view_type, layout->sample_count_sa);
      MTLTextureSwizzleChannels channels = MTLTextureSwizzleChannelsMake(
         mtl_texture_swizzle(layout->swizzle.red), mtl_texture_swizzle(layout->swizzle.green),
         mtl_texture_swizzle(layout->swizzle.blue), mtl_texture_swizzle(layout->swizzle.alpha));
#if defined(MAC_OS_VERSION_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= MAC_OS_VERSION_27_0
      if (layout->min_lod_clamp > 0) {
         if (@available(macOS 27, *)) {
            MTLTextureViewDescriptor *desc = [[MTLTextureViewDescriptor new] autorelease];
            desc.pixelFormat = layout->format.mtl;
            desc.textureType = type;
            desc.levelRange = NSMakeRange(layout->base_level, layout->num_levels);
            desc.sliceRange = NSMakeRange(layout->base_array_layer, layout->array_len);
            desc.minLOD = layout->min_lod_clamp;
            if (swizzle) desc.swizzle = channels;
            return [tex newTextureViewWithDescriptor:desc];
         }
      }
#endif
      NSRange levels = NSMakeRange(layout->base_level, layout->num_levels);
      NSRange slices = NSMakeRange(layout->base_array_layer, layout->array_len);
      if (swizzle)
         return [tex newTextureViewWithPixelFormat:layout->format.mtl textureType:type
            levels:levels slices:slices swizzle:channels];
      return [tex newTextureViewWithPixelFormat:layout->format.mtl textureType:type levels:levels slices:slices];
   }
}

mtl_texture *
mtl_new_copy_view(mtl_texture *texture, uint32_t format, bool srgb_pair)
{
   @autoreleasepool {
      id<MTLTexture> tex = (id<MTLTexture>)texture;
      if (tex.buffer || tex.framebufferOnly ||
          (!srgb_pair && !(tex.usage & MTLTextureUsagePixelFormatView)))
         return NULL;
      return [tex newTextureViewWithPixelFormat:(MTLPixelFormat)format];
   }
}

mtl_texture *
mtl_new_texture_view_with(mtl_texture *texture, const struct kk_view_layout *layout)
{
   return mtl_texture_view(texture, layout, true);
}

mtl_texture *
mtl_new_texture_view_with_no_swizzle(mtl_texture *texture, const struct kk_view_layout *layout)
{
   return mtl_texture_view(texture, layout, false);
}

void
mtl_texture_get_bytes(mtl_texture *texture, void *host_ptr,
                      struct mtl_texture_memory_copy *data)
{
   @autoreleasepool {
      id<MTLTexture> tex = (id<MTLTexture>)texture;
      MTLRegion region = MTLRegionMake3D(data->image_origin.x, data->image_origin.y, data->image_origin.z,
                                         data->image_size.x, data->image_size.y, data->image_size.z);
      return [tex getBytes:host_ptr
               bytesPerRow:data->buffer_stride_B
             bytesPerImage:data->buffer_2d_image_size_B
                fromRegion:region
               mipmapLevel:data->image_level
                     slice:data->image_slice];
   }
}

void
mtl_texture_replace_region(mtl_texture *texture, const void *host_ptr,
                           struct mtl_texture_memory_copy *data)
{
   @autoreleasepool {
      id<MTLTexture> tex = (id<MTLTexture>)texture;
      MTLRegion region = MTLRegionMake3D(data->image_origin.x, data->image_origin.y, data->image_origin.z,
                                         data->image_size.x, data->image_size.y, data->image_size.z);
      return [tex replaceRegion:region
                    mipmapLevel:data->image_level
                          slice:data->image_slice
                      withBytes:host_ptr
                    bytesPerRow:data->buffer_stride_B
                  bytesPerImage:data->buffer_2d_image_size_B];
   }
}
