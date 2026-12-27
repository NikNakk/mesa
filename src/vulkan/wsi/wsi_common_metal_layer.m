/*
 * Copyright 2024 Autodesk, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include "wsi_common_metal_layer.h"

#include "vk_format.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_debug.h"

#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/CABase.h>
#import <Metal/Metal.h>
#import <AppKit/AppKit.h>
#import <CoreVideo/CoreVideo.h>
#include <math.h>
#include <time.h>

DEBUG_GET_ONCE_BOOL_OPTION(wsi_metal_present_trace, "MESA_VK_WSI_METAL_PRESENT_TRACE", false)

/* Vulkan's display timing clock is CLOCK_MONOTONIC on Linux, which stops
 * while the system is suspended. macOS's CLOCK_MONOTONIC keeps running
 * through sleep; its CLOCK_UPTIME_RAW (mach_absolute_time, Core Animation's
 * host time) is the clock that matches. MoltenVK and Monado use it too. Times
 * therefore pass through unchanged. Translating them to macOS CLOCK_MONOTONIC
 * shifted every target and feedback time by the machine's total sleep, so
 * Monado's display-timing pacer saw each frame thousands of seconds late. */
static inline uint64_t
wsi_metal_host_to_monotonic_ns(uint64_t host_ns)
{
   return host_ns;
}

static inline uint64_t
wsi_metal_monotonic_to_host_ns(uint64_t monotonic_ns)
{
   return monotonic_ns;
}

void
wsi_metal_layer_size(const CAMetalLayer *metal_layer,
   uint32_t *width, uint32_t *height)
{
   @autoreleasepool {
      /* The reason why "drawableSize" is not being used here because it will
       * only return non-zero values if there has actually been any kind of
       * drawable allocated (acquired). Without this we also run into crashes
       * in KosmicKrisp. Initializing the CAMetalLayer with a NSView with
       * a frame does not create the drawable. Due to this, we fail/crash
       * tests in the following Vulkan CTS test family:
       * dEQP-VK.wsi.metal.surface.*
       *
       * There are 2 possible ways to fix this:
       * 1. The one implemented.
       * 2. Return the special value allowed by the spec to state that we will
       *    actually give it a value once the swapchain is created
       *    https://docs.vulkan.org/refpages/latest/refpages/source/VkSurfaceCapabilitiesKHR.html
       */
      CGSize size = metal_layer.bounds.size;
      CGFloat scaleFactor = metal_layer.contentsScale;
      size.width *= scaleFactor;
      size.height *= scaleFactor;

      if (width)
         *width = size.width;
      if (height)
         *height = size.height;
   }
}

static VkResult
get_mtl_pixel_format(VkFormat format, MTLPixelFormat *metal_format)
{
   switch (format) {
      case VK_FORMAT_B8G8R8A8_SRGB:
         *metal_format = MTLPixelFormatBGRA8Unorm_sRGB;
         break;
      case VK_FORMAT_B8G8R8A8_UNORM:
         *metal_format = MTLPixelFormatBGRA8Unorm;
         break;
      case VK_FORMAT_R16G16B16A16_SFLOAT:
         *metal_format = MTLPixelFormatRGBA16Float;
         break;
      case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
         *metal_format = MTLPixelFormatRGB10A2Unorm;
         break;
      case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
         *metal_format = MTLPixelFormatBGR10A2Unorm;
         break;
      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   return VK_SUCCESS;
}

static VkResult
get_color_space_info(VkColorSpaceKHR color_space, CGColorSpaceRef *cg_color_space,
                     bool *wants_edr)
{
   CFStringRef color_space_name;
   switch (color_space) {
      case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR:
         color_space_name = kCGColorSpaceSRGB;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceDisplayP3;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
         color_space_name = kCGColorSpaceExtendedLinearSRGB;
         *wants_edr = true;
         break;
      case VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT:
         color_space_name = kCGColorSpaceLinearDisplayP3;
         *wants_edr = true;
         break;
      case VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceDCIP3;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_BT709_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceITUR_709;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_BT2020_LINEAR_EXT:
         color_space_name = kCGColorSpaceLinearITUR_2020;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_HDR10_ST2084_EXT:
         color_space_name = kCGColorSpaceITUR_2100_PQ;
         *wants_edr = true;
         break;
      case VK_COLOR_SPACE_HDR10_HLG_EXT:
         color_space_name = kCGColorSpaceITUR_2100_HLG;
         *wants_edr = true;
         break;
      case VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceAdobeRGB1998;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_PASS_THROUGH_EXT:
         color_space_name = nil;
         *wants_edr = false;
         break;
      case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT:
         color_space_name = kCGColorSpaceExtendedSRGB;
         *wants_edr = true;
         break;
      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   if (color_space_name) {
      *cg_color_space = CGColorSpaceCreateWithName(color_space_name);
   } else {
      *cg_color_space = nil;
   }

   return VK_SUCCESS;
}

void
wsi_metal_layer_set_drawable_size(const CAMetalLayer *metal_layer,
                                 uint32_t width, uint32_t height)
{
   CGSize size = CGSizeMake(width, height);
   if (!CGSizeEqualToSize(metal_layer.drawableSize, size))
      metal_layer.drawableSize = size;
}

void
wsi_metal_layer_set_immediate(const CAMetalLayer *metal_layer,
                              bool enable_immediate)
{
   metal_layer.displaySyncEnabled = !enable_immediate;
}

VkResult
wsi_metal_layer_configure(const CAMetalLayer *metal_layer,
   uint32_t width, uint32_t height, uint32_t image_count,
   VkFormat format, VkColorSpaceKHR color_space,
   bool enable_opaque, bool enable_immediate, bool framebuffer_only)
{
   @autoreleasepool {
      MTLPixelFormat metal_format;
      VkResult result = get_mtl_pixel_format(format, &metal_format);
      if (result != VK_SUCCESS)
         return result;

      CGColorSpaceRef cg_color_space;
      bool wants_edr;
      result = get_color_space_info(color_space, &cg_color_space, &wants_edr);
      if (result != VK_SUCCESS)
         return result;

      if (metal_layer.device == nil)
         metal_layer.device = metal_layer.preferredDevice;

      /* So acquire timeout works */
      metal_layer.allowsNextDrawableTimeout = YES;
      metal_layer.framebufferOnly = framebuffer_only;

      metal_layer.maximumDrawableCount = image_count;
      metal_layer.drawableSize = (CGSize){.width = width, .height = height};
      metal_layer.opaque = enable_opaque;
      metal_layer.displaySyncEnabled = !enable_immediate;
      metal_layer.pixelFormat = metal_format;

      /* PQ and HLG encode high dynamic range in their transfer function, so
       * their 10-bit unorm images need extended dynamic range as much as float
       * images do; without it the compositor shows them clipped to SDR. HLG is
       * scene-referred and takes the system's HLG tone mapping. PQ keeps the
       * metadata vkSetHdrMetadataEXT gives it. */
      bool previous_hlg = false;
      CGColorSpaceRef previous_color_space = metal_layer.colorspace;
      if (previous_color_space) {
         CFStringRef previous_name = CGColorSpaceGetName(previous_color_space);
         previous_hlg = previous_name &&
            CFEqual(previous_name, kCGColorSpaceITUR_2100_HLG);
      }
      const bool encoded_hdr = color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT ||
                               color_space == VK_COLOR_SPACE_HDR10_HLG_EXT;

      metal_layer.colorspace = cg_color_space;
      metal_layer.wantsExtendedDynamicRangeContent =
         wants_edr && (encoded_hdr || vk_format_is_float(format));
      if (color_space == VK_COLOR_SPACE_HDR10_HLG_EXT)
         metal_layer.EDRMetadata = [CAEDRMetadata HLGMetadata];
      else if (previous_hlg)
         metal_layer.EDRMetadata = nil;
      /* Needs release: https://github.com/KhronosGroup/MoltenVK/issues/940 */
      CGColorSpaceRelease(cg_color_space);
   }

   return VK_SUCCESS;
}

void
wsi_metal_layer_set_opaque_composition(const CAMetalLayer *metal_layer,
                                       bool opaque_composition)
{
   @autoreleasepool {
      [(CAMetalLayer *)metal_layer setValue:opaque_composition ? @YES : nil
                                     forKey:@"MesaWSIOpaqueComposition"];
   }
}

/* Note: HDR data is in big endian */
struct cie1931xy {
   uint16_t x;
   uint16_t y;
} __attribute__((packed));
static_assert(sizeof(struct cie1931xy) == 4, "cie1931xy must be 4 bytes");

struct mastering_display_color_volume {
   struct cie1931xy display_primaries[3];
   struct cie1931xy white_point;
   uint32_t max_display_mastering_luminance;
   uint32_t min_display_mastering_luminance;
} __attribute__((packed));
static_assert(sizeof(struct mastering_display_color_volume) == 24,
              "mastering_display_color_volume must be 24 bytes");

struct content_light_level_info {
   uint16_t max_content_light_level;
   uint16_t max_pic_average_light_level;
} __attribute__((packed));
static_assert(sizeof(struct content_light_level_info) == 4,
              "content_light_level_info must be 4 bytes");

static inline uint16_t
chromaticity_to_cie1931(float value)
{
   /* 1 unit = 0.00002 */
   return __builtin_bswap16((uint16_t)(value * 50000.0f));
}

static inline struct cie1931xy
vk_xy_color_ext_to_cie1931xy(VkXYColorEXT xy)
{
   return (struct cie1931xy){
      .x = chromaticity_to_cie1931(xy.x),
      .y = chromaticity_to_cie1931(xy.y),
   };
}

static inline uint32_t
nits_to_mastering_luminance(float nits)
{
   /* 1 unit = 0.0001 nits */
   return __builtin_bswap32((uint32_t)(nits * 10000.0f));
}

static inline uint16_t
nits_to_light_level(float nits)
{
   return __builtin_bswap16((uint16_t)nits);
}

void
wsi_metal_layer_set_hdr_metadata(const CAMetalLayer *metal_layer,
                                 const VkHdrMetadataEXT *metadata)
{
   /* Convert to HDR10 metadata. Apple does not provide structures for this,
    * so we roll our own based on the spec. */
   struct mastering_display_color_volume color_volume = {
       .display_primaries[0] = vk_xy_color_ext_to_cie1931xy(metadata->displayPrimaryGreen),
       .display_primaries[1] = vk_xy_color_ext_to_cie1931xy(metadata->displayPrimaryBlue),
       .display_primaries[2] = vk_xy_color_ext_to_cie1931xy(metadata->displayPrimaryRed),
       .white_point = vk_xy_color_ext_to_cie1931xy(metadata->whitePoint),
       .max_display_mastering_luminance = nits_to_mastering_luminance(metadata->maxLuminance),
       .min_display_mastering_luminance = nits_to_mastering_luminance(metadata->minLuminance),
   };
   struct content_light_level_info light_level = {
       .max_content_light_level = nits_to_light_level(metadata->maxContentLightLevel),
       .max_pic_average_light_level = nits_to_light_level(metadata->maxFrameAverageLightLevel),
   };

   @autoreleasepool {
      NSData* display_info = [NSData dataWithBytesNoCopy:&color_volume
                                                  length:sizeof(color_volume)
                                            freeWhenDone:false];
      NSData* content_info = [NSData dataWithBytesNoCopy:&light_level
                                                  length:sizeof(light_level)
                                            freeWhenDone:false];
      CAEDRMetadata* edr_metadata = [CAEDRMetadata HDR10MetadataWithDisplayInfo:display_info
                                                                    contentInfo:content_info
                                                             opticalOutputScale:1];
      metal_layer.EDRMetadata = edr_metadata;
   }
}

CAMetalDrawable *
wsi_metal_layer_acquire_drawable(const CAMetalLayer *metal_layer)
{
   @autoreleasepool {
      id<CAMetalDrawable> drawable = [metal_layer nextDrawable];
      return (CAMetalDrawable *)[drawable retain];
   }
}

void
wsi_metal_release_drawable(CAMetalDrawable *drawable_ptr)
{
   [(id<CAMetalDrawable>)drawable_ptr release];
}

/* An unattached layer has no known display. Do not invent a refresh rate. */
uint64_t
wsi_metal_layer_refresh_duration(const CAMetalLayer *metal_layer, void **display_link)
{
   @autoreleasepool {
      NSScreen *screen = nil;
      for (CALayer *layer = (CALayer *)metal_layer; layer; layer = layer.superlayer) {
         id delegate = layer.delegate;
         if ([delegate respondsToSelector:@selector(window)]) {
            screen = ((NSView *)delegate).window.screen;
            if (screen)
               break;
         }
      }
      CGDirectDisplayID display =
         screen ? [screen.deviceDescription[@"NSScreenNumber"] unsignedIntValue]
                : CGMainDisplayID();
      if (!display)
         return 0;
      CVDisplayLinkRef link = *display_link;
      if (link && CVDisplayLinkGetCurrentCGDisplay(link) != display) {
         CVDisplayLinkRelease(link);
         link = NULL;
         *display_link = NULL;
      }
      if (!link) {
         if (CVDisplayLinkCreateWithCGDisplay(display, &link) == kCVReturnSuccess)
            *display_link = link;
      }
      uint64_t duration = 0;
      if (link) {
         CVTime period = CVDisplayLinkGetNominalOutputVideoRefreshPeriod(link);
         if (!(period.flags & kCVTimeIsIndefinite) && period.timeValue > 0 && period.timeScale > 0)
            duration = (uint64_t)(((__uint128_t)period.timeValue * 1000000000ull) / period.timeScale);
      }
      if (!duration) {
         CGDisplayModeRef mode = CGDisplayCopyDisplayMode(display);
         double hz = mode ? CGDisplayModeGetRefreshRate(mode) : 0;
         if (mode)
            CGDisplayModeRelease(mode);
         if (isfinite(hz) && hz > 0)
            duration = (uint64_t)(1000000000.0 / hz);
      }
      return duration;
   }
}

void
wsi_metal_layer_release_display_link(void *display_link)
{
   if (display_link)
      CVDisplayLinkRelease(display_link);
}

void
wsi_metal_layer_add_presented_handler(CAMetalDrawable *drawable_ptr,
                                      void (*presented_handler)(void *, uint64_t, uint64_t, uint32_t, uint64_t),
                                      void *present_info_ptr, uint64_t present_id,
                                      uint64_t timing_serial, uint32_t image_index)
{
   @autoreleasepool {
      id<CAMetalDrawable> drawable = (id<CAMetalDrawable>)drawable_ptr;
      [drawable addPresentedHandler: ^(id<MTLDrawable> mtlDrwbl) {
         /* A callback may also describe a skipped drawable, whose time is zero. */
         uint64_t host_ns = (timing_serial && mtlDrwbl.presentedTime > 0.0)
            ? (uint64_t)(mtlDrwbl.presentedTime * 1e9) : 0;
         uint64_t actual_time = host_ns ? wsi_metal_host_to_monotonic_ns(host_ns) : 0;
         presented_handler(present_info_ptr, present_id, timing_serial, image_index, actual_time);
      }];
   }
}

struct wsi_metal_layer_blit_context {
   id<MTLDevice> device;
   id<MTLCommandQueue> commandQueue;
};

struct wsi_metal_layer_blit_context *
wsi_create_metal_layer_blit_context()
{
   @autoreleasepool {
      struct wsi_metal_layer_blit_context *context = malloc(sizeof(struct wsi_metal_layer_blit_context));
      memset((void*)context, 0, sizeof(*context));

      context->device = MTLCreateSystemDefaultDevice();
      context->commandQueue = [context->device newCommandQueue];

      return context;
   }
}

void
wsi_destroy_metal_layer_blit_context(struct wsi_metal_layer_blit_context *context)
{
   [context->commandQueue release];
   [context->device release];
   context->device = nil;
   context->commandQueue = nil;
   free(context);
}

void
wsi_metal_layer_blit_and_present(struct wsi_metal_layer_blit_context *context,
   CAMetalDrawable **drawable_ptr, void *buffer,
   uint32_t width, uint32_t height, uint32_t row_pitch, uint64_t target_time)
{
   @autoreleasepool {
      id<CAMetalDrawable> drawable = [(id<CAMetalDrawable>)*drawable_ptr autorelease];

      id<MTLCommandBuffer> commandBuffer = [context->commandQueue commandBuffer];
      id<MTLBlitCommandEncoder> commandEncoder = [commandBuffer blitCommandEncoder];

      NSUInteger image_size = height * row_pitch;
      id<MTLBuffer> image_buffer = [[context->device newBufferWithBytesNoCopy:buffer
         length:image_size
         options:MTLResourceStorageModeShared
         deallocator:nil] autorelease];

      [commandEncoder copyFromBuffer:image_buffer
         sourceOffset:0
         sourceBytesPerRow:row_pitch
         sourceBytesPerImage:image_size
         sourceSize:MTLSizeMake(width, height, 1)
         toTexture:drawable.texture
         destinationSlice:0
         destinationLevel:0
         destinationOrigin:MTLOriginMake(0, 0, 0)];
      [commandEncoder endEncoding];
      if (target_time)
         [commandBuffer presentDrawable:drawable atTime:(double)wsi_metal_monotonic_to_host_ns(target_time) * 1e-9];
      else
         [commandBuffer presentDrawable:drawable];
      [commandBuffer commit];

      *drawable_ptr = nil;
   }
}

static ALWAYS_INLINE void
wsi_metal_layer_present_common(CAMetalDrawable **drawable_ptr,
                               uint64_t target_time, bool timed,
                               void (*present)(void *drawable, double host_time_s))
{
   @autoreleasepool {
      id<CAMetalDrawable> drawable = [(id<CAMetalDrawable>)*drawable_ptr autorelease];
      if (debug_get_option_wsi_metal_present_trace()) {
         CFTimeInterval requested = CACurrentMediaTime();
         [drawable addPresentedHandler: ^(id<MTLDrawable> presented) {
            mesa_logi("wsi-metal-present: drawable=%lu requested_s=%.9f presented_s=%.9f",
                      (unsigned long)presented.drawableID, requested,
                      presented.presentedTime);
         }];
      }
      double host_time_s = timed && target_time ?
         (double)wsi_metal_monotonic_to_host_ns(target_time) * 1e-9 : 0.0;
      if (present)
         present(drawable, host_time_s);
      else if (host_time_s > 0.0)
         [drawable presentAtTime:host_time_s];
      else
         [drawable present];

      *drawable_ptr = nil;
   }
}

void
wsi_metal_layer_present(CAMetalDrawable **drawable_ptr,
                        void (*present)(void *drawable, double host_time_s))
{
   wsi_metal_layer_present_common(drawable_ptr, 0, false, present);
}

void
wsi_metal_layer_present_at_time(CAMetalDrawable **drawable_ptr, uint64_t target_time,
                                void (*present)(void *drawable, double host_time_s))
{
   wsi_metal_layer_present_common(drawable_ptr, target_time, true, present);
}

void
wsi_metal_layer_make_queue_resident(const CAMetalLayer *metal_layer,
   void *mtl4_command_queue)
{
/* Metal4 was introduced in macOS26 */
#if defined(MAC_OS_VERSION_26_0) && __MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_VERSION_26_0
   @autoreleasepool {
      id<MTL4CommandQueue> queue = (id<MTL4CommandQueue>)mtl4_command_queue;
      [queue addResidencySet:metal_layer.residencySet];
      [metal_layer.residencySet requestResidency];
   }
#endif
}

void
wsi_metal_layer_remove_queue_resident(const CAMetalLayer *metal_layer,
   void *mtl4_command_queue)
{
/* Metal4 was introduced in macOS26 */
#if defined(MAC_OS_VERSION_26_0) && __MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_VERSION_26_0
   @autoreleasepool {
      id<MTL4CommandQueue> queue = (id<MTL4CommandQueue>)mtl4_command_queue;
      [queue removeResidencySet:metal_layer.residencySet];
   }
#endif
}
