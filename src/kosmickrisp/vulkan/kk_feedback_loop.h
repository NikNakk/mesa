/*
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_FEEDBACK_LOOP_H
#define KK_FEEDBACK_LOOP_H 1

#include "kk_debug.h"
#include "kk_image.h"
#include "kk_image_view.h"

struct kk_cmd_buffer;

/* Copies of attachments that a draw may read, see kk_feedback_loop.c. */
struct kk_loop_rendering {
   VkRenderingInfo info;
   VkRenderingAttachmentInfo colors[KK_MAX_RTS];
   VkRenderingAttachmentInfo depth, stencil;
};

static inline bool
kk_is_loop_layout(VkImageLayout layout)
{
   return layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
}

bool kk_loop_image_supported(const struct vk_image *image);
VkImageView kk_loop_view_slow(VkImageView view);
const VkRenderingInfo *kk_loop_rendering_slow(const VkRenderingInfo *info,
                                              struct kk_loop_rendering *loop);
void kk_loop_transition(struct kk_cmd_buffer *cmd,
                        const VkImageMemoryBarrier2 *barrier);
void kk_loop_image_finish(struct kk_device *dev, struct kk_image *image);

/* The view that an access in this layout goes through. */
static inline VkImageView
kk_loop_view(VkImageView view, VkImageLayout layout)
{
   if (likely(!kk_is_loop_layout(layout)) || !KK_EXPERIMENTAL(COMPRESS_TARGETS))
      return view;
   return kk_loop_view_slow(view);
}

static inline const VkRenderingInfo *
kk_loop_rendering(const VkRenderingInfo *info, struct kk_loop_rendering *loop)
{
   if (!KK_EXPERIMENTAL(COMPRESS_TARGETS))
      return info;
   return kk_loop_rendering_slow(info, loop);
}

#endif /* KK_FEEDBACK_LOOP_H */
