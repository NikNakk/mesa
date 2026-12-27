/* SPDX-License-Identifier: MIT */
/* vkCmdCopyImage between different formats of one size (UNORM and sRGB, RGBA
 * and BGRA) moves raw bits. Metal copies textures of one format only, and the
 * portable way around that is a round trip through a buffer as large as the
 * image. MESA_KK_EXPERIMENTAL=copy_views copies through a view that gives one
 * image the format of the other. */

#ifndef KK_COPY_VIEWS_H
#define KK_COPY_VIEWS_H

#include "kk_debug.h"

/* All colour formats of 32, 64 and 128 bits can view each other in Metal. */
static bool
kk_copy_formats_share_bits(enum pipe_format a, enum pipe_format b)
{
   const enum pipe_format formats[] = {a, b};
   for (unsigned i = 0; i < 2; i++) {
      if (util_format_is_compressed(formats[i]) ||
          util_format_is_depth_or_stencil(formats[i]) ||
          util_format_is_subsampled_422(formats[i]))
         return false;
   }
   const unsigned size = util_format_get_blocksize(a);
   return size == util_format_get_blocksize(b) &&
          (size == 4 || size == 8 || size == 16);
}

/* A view of the plane in another format, owned by the image. NULL if the
 * texture does not allow it or already owns a view in a third format. */
static mtl_texture *
kk_copy_view(struct kk_image_plane *plane, const struct kk_image_plane *other)
{
   const uint32_t format = other->layout.format.mtl;
   mtl_texture *view = p_atomic_read(&plane->copy_view);
   if (!view) {
      const bool srgb_pair = util_format_linear(plane->layout.format.pipe) ==
                             util_format_linear(other->layout.format.pipe);
      view = mtl_new_copy_view(plane->mtl_handle, format, srgb_pair);
      if (!view)
         return NULL;
      mtl_texture *first = p_atomic_cmpxchg(&plane->copy_view, NULL, view);
      if (first) {
         mtl_release(view);
         view = first;
      }
   }
   struct mtl_texture_info info;
   mtl_texture_get_info(view, &info);
   return info.format == format ? view : NULL;
}

/* Finds textures of one format that make this region a direct copy. */
static bool
kk_copy_through_view(struct kk_image *src, struct kk_image_plane *src_plane,
                     struct kk_image *dst, struct kk_image_plane *dst_plane,
                     const VkImageCopy2 *region, mtl_texture **src_texture,
                     mtl_texture **dst_texture)
{
   if (!KK_EXPERIMENTAL(COPY_VIEWS) ||
       region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       src_plane->layout.sample_count_sa != 1 ||
       dst_plane->layout.sample_count_sa != 1 ||
       src_plane->layout.linear || dst_plane->layout.linear ||
       !src_plane->mtl_handle || !dst_plane->mtl_handle ||
       !kk_copy_formats_share_bits(src_plane->layout.format.pipe,
                                   dst_plane->layout.format.pipe))
      return false;

   mtl_texture *view = kk_copy_view(src_plane, dst_plane);
   if (view) {
      *src_texture = view;
      return true;
   }
   view = kk_copy_view(dst_plane, src_plane);
   if (view)
      *dst_texture = view;
   return view != NULL;
}

#endif
