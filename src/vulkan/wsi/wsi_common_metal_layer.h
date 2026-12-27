/*
 * Copyright 2024 Autodesk, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef WSI_COMMON_METAL_LAYER_H
#define WSI_COMMON_METAL_LAYER_H

#include <vulkan/vulkan_core.h>
#include <vulkan/vulkan_metal.h>

#include <stdint.h>
#include <stdbool.h>

typedef void CAMetalDrawable;

void
wsi_metal_layer_size(const CAMetalLayer *metal_layer,
   uint32_t *width, uint32_t *height);

void
wsi_metal_layer_set_drawable_size(const CAMetalLayer *metal_layer,
                                 uint32_t width, uint32_t height);

void
wsi_metal_layer_set_immediate(const CAMetalLayer *metal_layer,
                              bool enable_immediate);

VkResult
wsi_metal_layer_configure(const CAMetalLayer *metal_layer,
   uint32_t width, uint32_t height, uint32_t image_count,
   VkFormat format, VkColorSpaceKHR color_space,
   bool enable_opaque, bool enable_immediate, bool framebuffer_only);

/* Whether every image presented to the layer is opaque. The layer's own opaque
 * property can stay false while the swapchain composes opaquely (the Metal 4
 * presentation workaround blits each image with alpha 1), so the composition is
 * also published as the layer's "MesaWSIOpaqueComposition" value for code in
 * the same process that processes its drawables.
 */
void
wsi_metal_layer_set_opaque_composition(const CAMetalLayer *metal_layer,
                                       bool opaque_composition);

void
wsi_metal_layer_set_hdr_metadata(const CAMetalLayer *metal_layer,
                                 const VkHdrMetadataEXT *metadata);

CAMetalDrawable *
wsi_metal_layer_acquire_drawable(const CAMetalLayer *metal_layer);

void
wsi_metal_release_drawable(CAMetalDrawable *drawable_ptr);

uint64_t
wsi_metal_layer_refresh_duration(const CAMetalLayer *metal_layer, void **display_link);

void
wsi_metal_layer_release_display_link(void *display_link);

void
wsi_metal_layer_add_presented_handler(CAMetalDrawable *drawable_ptr,
                                      void (*presented_handler)(void *, uint64_t, uint64_t, uint32_t, uint64_t),
                                      void *present_info_ptr, uint64_t present_id,
                                      uint64_t timing_serial, uint32_t image_index);

struct wsi_metal_layer_blit_context;

struct wsi_metal_layer_blit_context *
wsi_create_metal_layer_blit_context();

void
wsi_destroy_metal_layer_blit_context(struct wsi_metal_layer_blit_context *context);

void
wsi_metal_layer_blit_and_present(struct wsi_metal_layer_blit_context *context,
   CAMetalDrawable **drawable_ptr, void *buffer,
   uint32_t width, uint32_t height, uint32_t row_pitch, uint64_t target_time);
void
wsi_metal_layer_present(CAMetalDrawable **drawable_ptr,
                        void (*present)(void *drawable, double host_time_s));

void
wsi_metal_layer_present_at_time(CAMetalDrawable **drawable_ptr, uint64_t target_time,
                                void (*present)(void *drawable, double host_time_s));

void
wsi_metal_layer_make_queue_resident(const CAMetalLayer *metal_layer,
   void *mtl4_command_queue);

void
wsi_metal_layer_remove_queue_resident(const CAMetalLayer *metal_layer,
   void *mtl4_command_queue);

#endif // WSI_COMMON_METAL_LAYER_H
