/*
 * SPDX-License-Identifier: MIT
 */

/* merge_passes: run consecutive render passes in one Metal render encoder.
 *
 * Direct3D 9 and 11 applications change render targets in small steps: they
 * drop the colour target for a few draws, toggle sRGB writes, or resolve in a
 * pass of its own. DXVK turns every step into vkCmdEndRendering and
 * vkCmdBeginRendering with LOAD and STORE, so a tile based GPU writes a whole
 * (multisampled) eye image to memory and reads it back between draws that
 * could have shared their tiles.
 *
 * Commands are recorded before they are encoded, so the passes of a command
 * buffer are known when the first one starts. The planner looks for chains of
 * passes that draw to the same images with nothing but state changes and
 * barriers between them. The first pass of a chain starts an encoder with the
 * attachments of the whole chain, later passes continue in it, and the last
 * one ends it with the store and resolve operations of the whole chain.
 *
 * Why the barriers between two passes of a chain need no split:
 *  - Metal orders attachment accesses of one encoder in draw order.
 *  - Passes whose shaders write memory never take part, so all the draws of a
 *    chain write is its attachments.
 *  - Earlier encoders are waited for where the chain starts, and later ones
 *    wait for all of the chain. Both cover more than the application asked for.
 *  - A pass that draws continues only when every image of the chain is still
 *    attached to it for writing, so it cannot sample one instead.
 *  - A pass brings a new image to the chain, to draw or resolve to, only when
 *    no earlier draw of the chain could have sampled its old contents.
 *
 * Implicit foveation (KK_IMPLICIT_FDM) gives an encoder one rate map, which the
 * first pass of a chain chooses with all of the chain's images attached. A pass
 * that loads an image draws with the map that the image was drawn with, so the
 * passes would have used one map on their own too, if each shares an image with
 * the ones before it. Without that they stay apart: two images may have been
 * drawn with different maps. So do images that can be foveated and others.
 */

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_fdm.h"
#include "kk_feedback_loop.h"
#include "kk_image_view.h"
#include "kk_physical_device.h"
#include "kk_shader.h"

#include "vk_cmd_queue.h"
#include "vk_common_entrypoints.h"
#include "vk_format.h"
#include "vk_pipeline.h"

#include "util/format/u_format.h"
#include "util/u_dynarray.h"

struct kk_merge_attachment {
   VkImageView view;     /* What the encoder attaches */
   VkAttachmentLoadOp load;
   VkAttachmentStoreOp store;
   VkImageLayout layout;
   VkClearValue clear;
   VkResolveModeFlagBits resolve_mode;
   VkImageView resolve_view;
   VkImageLayout resolve_layout;
   bool used;            /* Loaded, cleared or written by some pass */
};

struct kk_merge_chain {
   struct kk_merge_attachment color[KK_MAX_RTS], depth, stencil;
   uint32_t color_count;
   bool draws, reads_images;
   bool foveated;                /* Its passes may get a rate map */
   uint8_t color_written;        /* Outputs of any of its pipelines */
   struct kk_barrier_scope barrier;
   VkRenderingInfo info;
   VkRenderingAttachmentInfo color_info[KK_MAX_RTS], depth_info, stencil_info;
};

struct kk_merge_pass {
   const VkRenderingInfo *info;
   const struct vk_cmd_queue_entry *begin;
   struct kk_merge_chain *chain; /* NULL when it stands alone */
   uint32_t draws;
   uint8_t color_written;        /* Outputs of any of its pipelines */
   bool reads_images, foveated, eligible, resumes, holds;
   bool tessellates;
};

/* Pipelines bound while planning. Nothing is compiled here. */
struct kk_merge_pipeline {
   uint8_t colors;
   bool known, writes_memory, reads_images, tessellates;
};

static struct kk_merge_pipeline
kk_merge_inspect_pipeline(VkPipeline handle)
{
   struct kk_merge_pipeline result = {0};
   VK_FROM_HANDLE(vk_pipeline, pipeline, handle);
   result.tessellates =
      pipeline && (pipeline->stages & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT);
   if (!pipeline || pipeline->bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS ||
       pipeline->stages & ~(VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT))
      return result;
   const struct vk_shader *vk_vs = vk_pipeline_get_shader(pipeline, MESA_SHADER_VERTEX);
   const struct vk_shader *vk_fs = vk_pipeline_get_shader(pipeline, MESA_SHADER_FRAGMENT);
   if (!vk_vs)
      return result;
   const struct kk_shader *vs = container_of(vk_vs, struct kk_shader, vk);
   const struct kk_shader *fs = vk_fs ? container_of(vk_fs, struct kk_shader, vk) : NULL;
   if (vs->info.interlock_envelope || vs->info.depth_bounds_emulation ||
       vs->info.has_geometry || vs->interlock || vs->interlock_pipeline)
      return result;
   result.known = true;
   result.writes_memory = vs->info.writes_memory || (fs && fs->info.writes_memory);
   result.reads_images = vs->info.reads_images || (fs && fs->info.reads_images);
   for (uint32_t i = 0; i < MAX_DRAW_BUFFERS; i++)
      if (vs->info.vs.rt_formats[i] != MTL_PIXEL_FORMAT_INVALID)
         result.colors |= BITFIELD_BIT(i);
   return result;
}

/* Accesses that the scopes of kk_barrier.h cover in a render encoder. */
static bool
kk_merge_access(VkAccessFlags2 access)
{
   const VkAccessFlags2 writes =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 reads =
      VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |
      VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_HOST_READ_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
   return !(access & ~(writes | reads));
}

/* The passes of a chain write nothing but attachments, so whatever else the
 * source scope names finished in an earlier encoder. */
static bool
kk_merge_barrier(const VkDependencyInfo *dep, struct kk_barrier_scope *scope)
{
   if (dep->pNext)
      return false;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->pNext || !kk_merge_access(b->srcAccessMask) ||
          !kk_merge_access(b->dstAccessMask))
         return false;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->pNext || b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          !kk_merge_access(b->srcAccessMask) ||
          !kk_merge_access(b->dstAccessMask))
         return false;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      if (b->pNext || b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
          kk_is_loop_layout(b->oldLayout) != kk_is_loop_layout(b->newLayout) ||
          !kk_merge_access(b->srcAccessMask) ||
          !kk_merge_access(b->dstAccessMask))
         return false;
   }
   kk_barrier_scope_add_dependency(scope, dep);
   return true;
}

static bool
kk_merge_layout(VkImageLayout layout, VkImageAspectFlagBits aspect)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
      return true;
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   default:
      return false;
   }
}

/* The driver marks the images that it may foveate as subsampled. */
static bool
kk_merge_subsampled(const struct vk_image *image)
{
   return (image->create_flags & VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT) &&
          !container_of(image, const struct kk_image, vk)->implicit_candidate;
}

static bool
kk_merge_attachment_plain(const VkRenderingAttachmentInfo *att,
                          const VkRenderingInfo *info, uint32_t *samples,
                          VkExtent2D *extent, VkImageAspectFlagBits aspect)
{
   if (!att || att->imageView == VK_NULL_HANDLE)
      return true;
   VK_FROM_HANDLE(kk_image_view, view, att->imageView);
   const struct vk_image *image = view->vk.image;
   if (att->pNext || view->plane_count != 1 || view->layered_bc ||
       att->resolveMode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT ||
       !kk_merge_layout(att->imageLayout, aspect) ||
       (image->samples > 1 && (image->usage & VK_IMAGE_USAGE_STORAGE_BIT)) ||
       kk_merge_subsampled(image) ||
       info->renderArea.offset.x || info->renderArea.offset.y ||
       info->renderArea.extent.width != view->vk.extent.width ||
       info->renderArea.extent.height != view->vk.extent.height)
      return false;
   if (*samples && *samples != image->samples)
      return false;
   *samples = image->samples;
   *extent = (VkExtent2D){view->vk.extent.width, view->vk.extent.height};
   return true;
}

/* A pass that covers whole, ordinary attachments. */
static bool
kk_merge_pass_plain(const VkRenderingInfo *info)
{
   if (info->pNext || info->flags & ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT ||
       info->colorAttachmentCount > KK_MAX_RTS)
      return false;
   uint32_t samples = 0;
   VkExtent2D extent = {0};
   for (uint32_t i = 0; i < info->colorAttachmentCount; i++)
      if (!kk_merge_attachment_plain(&info->pColorAttachments[i], info, &samples,
                                     &extent, VK_IMAGE_ASPECT_COLOR_BIT))
         return false;
   return kk_merge_attachment_plain(info->pDepthAttachment, info, &samples,
                                    &extent, VK_IMAGE_ASPECT_DEPTH_BIT) &&
          kk_merge_attachment_plain(info->pStencilAttachment, info, &samples,
                                    &extent, VK_IMAGE_ASPECT_STENCIL_BIT) &&
          samples;
}

/* Whether the attachments of a pass may be foveated. False when they disagree. */
static bool
kk_merge_pass_foveation(const VkRenderingInfo *info, bool *foveated)
{
   uint32_t yes = 0, no = 0;
   for (uint32_t i = 0; i < info->colorAttachmentCount + 2; i++) {
      const VkRenderingAttachmentInfo *att =
         i < info->colorAttachmentCount ? &info->pColorAttachments[i] :
         i == info->colorAttachmentCount ? info->pDepthAttachment : info->pStencilAttachment;
      if (!att || !att->imageView)
         continue;
      if (kk_implicit_fdm_possible(kk_image_view_from_handle(att->imageView)->vk.image))
         yes++;
      else
         no++;
   }
   *foveated = yes != 0;
   return !yes || !no;
}

static uint32_t
kk_merge_samples(const struct kk_merge_chain *chain)
{
   for (uint32_t i = 0; i < chain->color_count; i++)
      if (chain->color[i].view)
         return kk_image_view_from_handle(chain->color[i].view)->vk.image->samples;
   const VkImageView view = chain->depth.view ? chain->depth.view : chain->stencil.view;
   return kk_image_view_from_handle(view)->vk.image->samples;
}

static bool
kk_merge_idle(const VkRenderingAttachmentInfo *att)
{
   return att->loadOp == VK_ATTACHMENT_LOAD_OP_NONE &&
          att->storeOp == VK_ATTACHMENT_STORE_OP_NONE &&
          att->resolveMode == VK_RESOLVE_MODE_NONE;
}

/* The same texels. sRGB conversion belongs to the pipeline: the tile holds
 * the encoded bytes whichever view the encoder attaches. */
static bool
kk_merge_same_view(VkImageView a, VkImageView b)
{
   if (a == b)
      return true;
   if (!a || !b)
      return false;
   const struct vk_image_view *x = &kk_image_view_from_handle(a)->vk;
   const struct vk_image_view *y = &kk_image_view_from_handle(b)->vk;
   return x->image == y->image && x->base_mip_level == y->base_mip_level &&
          x->base_array_layer == y->base_array_layer &&
          x->layer_count == y->layer_count && x->view_type == y->view_type &&
          x->aspects == y->aspects &&
          util_format_linear(vk_format_to_pipe_format(x->format)) ==
             util_format_linear(vk_format_to_pipe_format(y->format));
}

/* Can the pass use this attachment slot of the chain? Tests only. */
static bool
kk_merge_attachment_fits(const struct kk_merge_chain *chain,
                         const struct kk_merge_attachment *have,
                         const VkRenderingAttachmentInfo *att, bool draws)
{
   const VkImageView view = att ? att->imageView : VK_NULL_HANDLE;
   if (!view)
      return !have->view || !draws;
   const bool resolves = att->resolveMode != VK_RESOLVE_MODE_NONE && att->resolveImageView;
   if ((!have->view || resolves) && chain->reads_images)
      return false;
   if (!have->view)
      return true;
   /* The chain resolved it already: the resolve is the last use. */
   if (have->resolve_mode != VK_RESOLVE_MODE_NONE)
      return false;
   /* The encoder attaches the view that resolves. A clear colour only means
    * the same through a view of the same format. */
   if (resolves && have->used && have->load == VK_ATTACHMENT_LOAD_OP_CLEAR &&
       kk_image_view_from_handle(have->view)->vk.format !=
          kk_image_view_from_handle(view)->vk.format)
      return false;
   return kk_merge_same_view(have->view, view) &&
          !(have->used && att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
}

static void
kk_merge_attachment_add(struct kk_merge_attachment *have,
                        const VkRenderingAttachmentInfo *att)
{
   if (!att || !att->imageView)
      return;
   const bool idle = kk_merge_idle(att);
   if (!have->view || (!have->used && !idle)) {
      const bool first = !have->view;
      have->view = att->imageView;
      have->layout = att->imageLayout;
      have->load = att->loadOp;
      have->clear = att->clearValue;
      if (first)
         have->store = VK_ATTACHMENT_STORE_OP_NONE;
      /* Undefined contents that the pass goes on to write. */
      if (!idle && have->load == VK_ATTACHMENT_LOAD_OP_NONE)
         have->load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   }
   have->used |= !idle;
   if (att->storeOp != VK_ATTACHMENT_STORE_OP_NONE)
      have->store = att->storeOp;
   if (att->resolveMode != VK_RESOLVE_MODE_NONE && att->resolveImageView) {
      /* Averaging depends on the view, so the encoder attaches this one. */
      have->view = att->imageView;
      have->resolve_mode = att->resolveMode;
      have->resolve_view = att->resolveImageView;
      have->resolve_layout = att->resolveImageLayout;
   }
}

/* Whether the pass attaches an image of the chain. Tests slots that fit. */
static bool
kk_merge_shares_image(const struct kk_merge_chain *chain, const VkRenderingInfo *info)
{
   for (uint32_t i = 0; i < info->colorAttachmentCount; i++)
      if (chain->color[i].view && info->pColorAttachments[i].imageView)
         return true;
   return (chain->depth.view && info->pDepthAttachment && info->pDepthAttachment->imageView) ||
          (chain->stencil.view && info->pStencilAttachment && info->pStencilAttachment->imageView);
}

static bool
kk_merge_fits(const struct kk_merge_chain *chain, const struct kk_merge_pass *pass)
{
   const VkRenderingInfo *info = pass->info, *head = &chain->info;
   if (memcmp(&head->renderArea, &info->renderArea, sizeof(head->renderArea)) ||
       head->layerCount != info->layerCount || head->viewMask != info->viewMask ||
       chain->foveated != pass->foveated)
      return false;

   uint32_t samples = 0;
   for (uint32_t i = 0; i < info->colorAttachmentCount; i++)
      if (info->pColorAttachments[i].imageView)
         samples = kk_image_view_from_handle(info->pColorAttachments[i].imageView)
                      ->vk.image->samples;
   if (info->pDepthAttachment && info->pDepthAttachment->imageView)
      samples = kk_image_view_from_handle(info->pDepthAttachment->imageView)
                   ->vk.image->samples;
   else if (info->pStencilAttachment && info->pStencilAttachment->imageView)
      samples = kk_image_view_from_handle(info->pStencilAttachment->imageView)
                   ->vk.image->samples;
   if (samples != kk_merge_samples(chain))
      return false;

   /* An image that was resolved takes no more draws. */
   for (uint32_t i = 0; i < KK_MAX_RTS; i++)
      if (pass->draws && chain->color[i].resolve_mode != VK_RESOLVE_MODE_NONE)
         return false;

   for (uint32_t i = 0; i < KK_MAX_RTS; i++) {
      const VkRenderingAttachmentInfo *att =
         i < info->colorAttachmentCount ? &info->pColorAttachments[i] : NULL;
      const bool attached = att && att->imageView;
      if (!kk_merge_attachment_fits(chain, &chain->color[i], att, pass->draws))
         return false;
      /* Outputs without an attachment write nothing. Keep it so. */
      if (((pass->color_written & BITFIELD_BIT(i)) && !attached && chain->color[i].view) ||
          ((chain->color_written & BITFIELD_BIT(i)) && attached && !chain->color[i].view))
         return false;
   }

   /* Depth and stencil tests follow the attachments of the encoder, so the
    * passes that draw need the same ones. */
   const VkImageView depth =
      info->pDepthAttachment ? info->pDepthAttachment->imageView : VK_NULL_HANDLE;
   const VkImageView stencil =
      info->pStencilAttachment ? info->pStencilAttachment->imageView : VK_NULL_HANDLE;
   if (chain->draws && ((depth && !chain->depth.view) || (stencil && !chain->stencil.view)))
      return false;
   return kk_merge_attachment_fits(chain, &chain->depth, info->pDepthAttachment, pass->draws) &&
          kk_merge_attachment_fits(chain, &chain->stencil, info->pStencilAttachment, pass->draws) &&
          (!pass->foveated || kk_merge_shares_image(chain, info));
}

static void
kk_merge_add(struct kk_merge_chain *chain, const struct kk_merge_pass *pass)
{
   const VkRenderingInfo *info = pass->info;
   chain->draws |= pass->draws != 0;
   chain->reads_images |= pass->reads_images;
   chain->color_written |= pass->color_written;
   for (uint32_t i = 0; i < info->colorAttachmentCount; i++)
      kk_merge_attachment_add(&chain->color[i], &info->pColorAttachments[i]);
   chain->color_count = MAX2(chain->color_count, info->colorAttachmentCount);
   kk_merge_attachment_add(&chain->depth, info->pDepthAttachment);
   kk_merge_attachment_add(&chain->stencil, info->pStencilAttachment);
}

static VkRenderingAttachmentInfo
kk_merge_attachment_info(const struct kk_merge_attachment *att)
{
   return (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = att->view,
      .imageLayout = att->layout,
      .resolveMode = att->resolve_mode,
      .resolveImageView = att->resolve_view,
      .resolveImageLayout = att->resolve_layout,
      .loadOp = att->view ? att->load : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = att->view ? att->store : VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .clearValue = att->clear,
   };
}

static void
kk_merge_finish_chain(struct kk_merge_chain *chain)
{
   for (uint32_t i = 0; i < chain->color_count; i++)
      chain->color_info[i] = kk_merge_attachment_info(&chain->color[i]);
   chain->depth_info = kk_merge_attachment_info(&chain->depth);
   chain->stencil_info = kk_merge_attachment_info(&chain->stencil);
   chain->info.colorAttachmentCount = chain->color_count;
   chain->info.pColorAttachments = chain->color_info;
   chain->info.pDepthAttachment = chain->depth.view ? &chain->depth_info : NULL;
   chain->info.pStencilAttachment = chain->stencil.view ? &chain->stencil_info : NULL;
}

/* What the planner tracks while it reads commands. */
struct kk_merge_scan {
   struct kk_merge_pass pass;
   struct kk_merge_pipeline pipeline;
   VkPipeline bound;
};

static void
kk_merge_scan_pipeline(struct kk_merge_scan *scan, const struct vk_cmd_queue_entry *e)
{
   if (e->u.bind_pipeline.pipeline_bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS ||
       e->u.bind_pipeline.pipeline == scan->bound)
      return;
   scan->bound = e->u.bind_pipeline.pipeline;
   scan->pipeline = kk_merge_inspect_pipeline(scan->bound);
}

/* A command inside a render pass. */
static void
kk_merge_scan_inside(struct kk_merge_scan *scan, const struct vk_cmd_queue_entry *e)
{
   struct kk_merge_pass *pass = &scan->pass;
   switch (e->type) {
   case VK_CMD_BIND_PIPELINE:
      kk_merge_scan_pipeline(scan, e);
      break;
   case VK_CMD_DRAW:
   case VK_CMD_DRAW_INDEXED:
   case VK_CMD_DRAW_MULTI_EXT:
   case VK_CMD_DRAW_MULTI_INDEXED_EXT:
   case VK_CMD_DRAW_INDIRECT:
   case VK_CMD_DRAW_INDEXED_INDIRECT:
   case VK_CMD_DRAW_INDIRECT_COUNT:
   case VK_CMD_DRAW_INDEXED_INDIRECT_COUNT:
      pass->draws++;
      pass->tessellates |= scan->pipeline.tessellates;
      pass->eligible &= scan->pipeline.known && !scan->pipeline.writes_memory;
      pass->reads_images |= scan->pipeline.reads_images;
      pass->color_written |= scan->pipeline.colors;
      break;
   case VK_CMD_CLEAR_ATTACHMENTS:
      pass->draws++;
      break;
   case VK_CMD_BEGIN_QUERY:
   case VK_CMD_END_QUERY:
   case VK_CMD_BEGIN_QUERY_INDEXED_EXT:
   case VK_CMD_END_QUERY_INDEXED_EXT:
      break;
   case VK_CMD_EXECUTE_COMMANDS:
      for (uint32_t i = 0; i < e->u.execute_commands.command_buffer_count; i++) {
         VK_FROM_HANDLE(vk_command_buffer, secondary,
                        e->u.execute_commands.command_buffers[i]);
         scan->bound = VK_NULL_HANDLE;
         scan->pipeline = (struct kk_merge_pipeline){0};
         list_for_each_entry(struct vk_cmd_queue_entry, inner,
                             &secondary->cmd_queue.cmds, cmd_link)
            kk_merge_scan_inside(scan, inner);
      }
      scan->bound = VK_NULL_HANDLE;
      scan->pipeline = (struct kk_merge_pipeline){0};
      break;
   case VK_CMD_SET_RENDERING_ATTACHMENT_LOCATIONS:
   case VK_CMD_SET_RENDERING_INPUT_ATTACHMENT_INDICES:
   case VK_CMD_BIND_SHADERS_EXT:
      pass->eligible = false;
      break;
   default:
      pass->eligible &= kk_cmd_only_sets_state(e->type);
      break;
   }
}

void
kk_pass_merge_finish(struct kk_cmd_buffer *cmd)
{
   struct kk_pass_merge *merge = &cmd->merge;
   util_dynarray_foreach(&merge->chains, struct kk_merge_chain *, chain)
      free(*chain);
   util_dynarray_fini(&merge->chains);
   util_dynarray_fini(&merge->passes);
   util_dynarray_fini(&merge->subpasses);
   *merge = (struct kk_pass_merge){0};
}

/* Adds a finished pass to the open chain or starts a chain with it. */
static bool
kk_merge_place(struct kk_cmd_buffer *cmd, struct kk_merge_pass *pass,
               bool open, const struct kk_barrier_scope *gap)
{
   struct kk_pass_merge *merge = &cmd->merge;
   const char *why = "yes";
   if (!pass->eligible) {
      why = "pass";
   } else if (!open) {
      why = "gap";
   } else {
      struct kk_merge_pass *last =
         util_dynarray_top_ptr(&merge->passes, struct kk_merge_pass);
      struct kk_merge_chain *chain = last->chain;
      if (kk_merge_fits(chain, pass)) {
         last->holds = true;
         pass->resumes = true;
         pass->chain = chain;
         chain->barrier.src |= gap->src;
         chain->barrier.dst |= gap->dst;
         chain->barrier.visibility = MAX2(chain->barrier.visibility, gap->visibility);
         kk_merge_add(chain, pass);
      } else {
         why = "attachments";
      }
   }
   KK_PASS_TRACE(cmd, "MERGE %s draws%u reads%d fov%d outputs%x %ux%u", why, pass->draws,
                 pass->reads_images, pass->foveated, pass->color_written,
                 pass->info->renderArea.extent.width, pass->info->renderArea.extent.height);

   if (pass->eligible && !pass->resumes) {
      struct kk_merge_chain *chain = calloc(1, sizeof(*chain));
      if (!chain)
         return false;
      chain->info = *pass->info;
      chain->foveated = pass->foveated;
      kk_merge_add(chain, pass);
      util_dynarray_append(&merge->chains, chain);
      pass->chain = chain;
   }
   util_dynarray_append(&merge->passes, *pass);
   return true;
}

static bool
kk_begins_subpass(enum vk_cmd_type type)
{
   return type == VK_CMD_BEGIN_RENDER_PASS || type == VK_CMD_BEGIN_RENDER_PASS2 ||
          type == VK_CMD_NEXT_SUBPASS || type == VK_CMD_NEXT_SUBPASS2;
}

static bool
kk_ends_render_pass(enum vk_cmd_type type)
{
   return type == VK_CMD_END_RENDER_PASS || type == VK_CMD_END_RENDER_PASS2;
}

/* The runtime begins rendering for the subpass right after this. */
static void
kk_pass_merge_subpass(struct kk_cmd_buffer *cmd)
{
   struct kk_pass_merge *merge = &cmd->merge;
   cmd->tess_ahead.subpass =
      merge->planned &&
      merge->next_subpass < util_dynarray_num_elements(&merge->subpasses, bool) &&
      *util_dynarray_element(&merge->subpasses, bool, merge->next_subpass++);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginRenderPass2(VkCommandBuffer commandBuffer,
                       const VkRenderPassBeginInfo *pRenderPassBegin,
                       const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   kk_pass_merge_subpass(cmd);
   vk_common_CmdBeginRenderPass2(commandBuffer, pRenderPassBegin, pSubpassBeginInfo);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdNextSubpass2(VkCommandBuffer commandBuffer,
                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   kk_pass_merge_subpass(cmd);
   vk_common_CmdNextSubpass2(commandBuffer, pSubpassBeginInfo, pSubpassEndInfo);
}

void
kk_pass_merge_plan(struct kk_cmd_buffer *cmd, const struct vk_cmd_queue *queue)
{
   const bool merges = KK_EXPERIMENTAL(MERGE_PASSES);
   if (!merges && !KK_EXPERIMENTAL(HOIST_UNROLL) && !KK_EXPERIMENTAL(HOIST_TESS))
      return;
   struct kk_pass_merge *merge = &cmd->merge;
   kk_pass_merge_finish(cmd);
   merge->queue = queue;

   struct kk_merge_scan scan = {0};
   struct kk_barrier_scope gap = {0};
   bool inside = false;
   bool open = false; /* The last pass has a chain and nothing closed it */
   bool subpass = false; /* Inside a render pass object */

   list_for_each_entry(struct vk_cmd_queue_entry, e, &queue->cmds, cmd_link) {
      if (KK_EXPERIMENTAL(HOIST_TESS) &&
          (kk_begins_subpass(e->type) || (subpass && kk_ends_render_pass(e->type)))) {
         if (subpass)
            util_dynarray_append(&merge->subpasses, scan.pass.tessellates);
         subpass = kk_begins_subpass(e->type);
         open = false;
         scan.pass = (struct kk_merge_pass){0};
         if (!subpass) {
            scan.bound = VK_NULL_HANDLE;
            scan.pipeline = (struct kk_merge_pipeline){0};
         }
      } else if (subpass) {
         kk_merge_scan_inside(&scan, e);
      } else if (e->type == VK_CMD_BEGIN_RENDERING) {
         scan.pass = (struct kk_merge_pass){
            .info = e->u.begin_rendering.rendering_info,
            .begin = e,
         };
         scan.pass.eligible = merges && kk_merge_pass_plain(scan.pass.info) &&
                              kk_merge_pass_foveation(scan.pass.info, &scan.pass.foveated);
         inside = true;
      } else if (inside && (e->type == VK_CMD_END_RENDERING ||
                            e->type == VK_CMD_END_RENDERING2_KHR)) {
         inside = false;
         if (!kk_merge_place(cmd, &scan.pass, open, &gap)) {
            kk_pass_merge_finish(cmd);
            return;
         }
         open = scan.pass.eligible;
         gap = (struct kk_barrier_scope){0};
      } else if (inside) {
         kk_merge_scan_inside(&scan, e);
      } else if (e->type == VK_CMD_BIND_PIPELINE) {
         kk_merge_scan_pipeline(&scan, e);
      } else if (open && e->type == VK_CMD_PIPELINE_BARRIER2) {
         open = kk_merge_barrier(e->u.pipeline_barrier2.dependency_info, &gap);
      } else if (!kk_cmd_only_sets_state(e->type)) {
         open = false;
         /* Secondary command buffers and shader objects replace pipelines. */
         scan.bound = VK_NULL_HANDLE;
         scan.pipeline = (struct kk_merge_pipeline){0};
      }
   }

   util_dynarray_foreach(&merge->chains, struct kk_merge_chain *, chain)
      kk_merge_finish_chain(*chain);
   merge->planned = true;
}

static struct kk_merge_pass *
kk_merge_find(struct kk_cmd_buffer *cmd, const VkRenderingInfo *info)
{
   struct kk_pass_merge *merge = &cmd->merge;
   const uint32_t count = util_dynarray_num_elements(&merge->passes, struct kk_merge_pass);
   for (uint32_t i = merge->next; i < count; i++) {
      struct kk_merge_pass *pass =
         util_dynarray_element(&merge->passes, struct kk_merge_pass, i);
      if (pass->info == info) {
         merge->next = i + 1;
         return pass;
      }
   }
   return NULL;
}

/* The formats that the pipelines of this pass were made for. */
static void
kk_merge_select_formats(struct kk_cmd_buffer *cmd, const VkRenderingInfo *info)
{
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      const VkImageView view = i < info->colorAttachmentCount
                                  ? info->pColorAttachments[i].imageView : VK_NULL_HANDLE;
      render->color_att[i].pass_format =
         view ? kk_image_view_from_handle(view)->vk.format : VK_FORMAT_UNDEFINED;
   }
}

enum kk_merge_begin
kk_pass_merge_begin(struct kk_cmd_buffer *cmd, const VkRenderingInfo *info,
                    const VkRenderingInfo **replacement)
{
   struct kk_pass_merge *merge = &cmd->merge;
   struct kk_merge_pass *pass = kk_merge_find(cmd, info);
   merge->current = NULL;
   cmd->tess_ahead.wanted =
      KK_EXPERIMENTAL(HOIST_TESS) &&
      (cmd->vk.render_pass ? cmd->tess_ahead.subpass : pass && pass->tessellates);
   if (KK_EXPERIMENTAL(HOIST_UNROLL) && !(pass && pass->resumes)) {
      cmd->unrolled_ahead.size = 0;
      if (pass) {
         const struct kk_merge_pass *last = pass;
         while (last->holds)
            last++;
         kk_unroll_ahead(cmd, merge->queue, pass->begin, last - pass + 1);
      }
   }
   if (!pass || !pass->chain || (!pass->resumes && !pass->holds))
      return KK_MERGE_BEGIN_ALONE;

   merge->current = pass;
   if (!pass->resumes) {
      const struct kk_barrier_scope *barrier = &pass->chain->barrier;
      cs_end(cmd);
      cmd->pending_barrier.src |= barrier->src;
      cmd->pending_barrier.dst |= barrier->dst;
      cmd->pending_barrier.visibility =
         MAX2(cmd->pending_barrier.visibility, barrier->visibility);
      *replacement = &pass->chain->info;
      return KK_MERGE_BEGIN_CHAIN;
   }

   assert(merge->held);
   merge->held = false;
   kk_fdm_skip_rendering(cmd);
   kk_init_rendering_locations(cmd, &pass->chain->info);
   const bool uses_heap = cmd->uses_heap;
   kk_cmd_buffer_dirty_all_gfx(cmd);
   cmd->uses_heap = uses_heap;
   kk_merge_select_formats(cmd, info);
   return KK_MERGE_BEGIN_CONTINUED;
}

void
kk_pass_merge_begun(struct kk_cmd_buffer *cmd, const VkRenderingInfo *info)
{
   kk_merge_select_formats(cmd, info);
}

bool
kk_pass_merge_hold(struct kk_cmd_buffer *cmd)
{
   struct kk_merge_pass *pass = cmd->merge.current;
   if (!pass || !pass->holds)
      return false;
   cmd->merge.held = true;
   return true;
}

/* Later encoders wait for the whole chain wherever its barriers stood. */
void
kk_pass_merge_ended(struct kk_cmd_buffer *cmd)
{
   struct kk_merge_pass *pass = cmd->merge.current;
   cmd->merge.current = NULL;
   if (!pass)
      return;
   const struct kk_barrier_scope *barrier = &pass->chain->barrier;
   cmd->pending_barrier.src |= barrier->src;
   cmd->pending_barrier.dst |= barrier->dst;
   cmd->pending_barrier.visibility =
      MAX2(cmd->pending_barrier.visibility, barrier->visibility);
}
