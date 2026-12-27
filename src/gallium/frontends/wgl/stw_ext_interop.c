/*
* Copyright © Microsoft Corporation
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice (including the next
* paragraph) shall be included in all copies or substantial portions of the
* Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
* IN THE SOFTWARE.
*/

#include "state_tracker/st_interop.h"
#include "stw_ext_interop.h"

#include "stw_context.h"
#include "stw_device.h"

int
wglMesaGLInteropQueryDeviceInfo(HDC dpy, HGLRC context,
                                struct mesa_glinterop_device_info *out)
{
   struct stw_context *ctx = stw_lookup_context(stw_dhglrc(context));
   if (!ctx)
      return MESA_GLINTEROP_INVALID_CONTEXT;

   return stw_interop_query_device_info(ctx, out);
}

int
stw_interop_query_device_info(struct stw_context *ctx,
                              struct mesa_glinterop_device_info *out)
{
   return st_interop_query_device_info(ctx->st, out);
}

int
wglMesaGLInteropExportObject(HDC dpy, HGLRC context,
                             struct mesa_glinterop_export_in *in,
                             struct mesa_glinterop_export_out *out)
{
   struct stw_context *ctx = stw_lookup_context(stw_dhglrc(context));
   if (!ctx)
      return MESA_GLINTEROP_INVALID_CONTEXT;

   return stw_interop_export_object(ctx, in, out);
}

int
stw_interop_export_object(struct stw_context *ctx,
                          struct mesa_glinterop_export_in *in,
                          struct mesa_glinterop_export_out *out)
{
   return st_interop_export_object(ctx->st, in, out);
}

int
wglMesaGLInteropFlushObjects(HDC dpy, HGLRC context,
                             unsigned count, struct mesa_glinterop_export_in *resources,
                             struct mesa_glinterop_flush_out *out)
{
   struct stw_context *ctx = stw_lookup_context(stw_dhglrc(context));
   if (!ctx)
      return MESA_GLINTEROP_INVALID_CONTEXT;

   return stw_interop_flush_objects(ctx, count, resources, out);
}

int
stw_interop_flush_objects(struct stw_context *ctx,
                          unsigned count, struct mesa_glinterop_export_in *objects,
                          struct mesa_glinterop_flush_out *out)
{
   return st_interop_flush_objects(ctx->st, count, objects, out);
}


static uint32_t
dxgi_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM: return 28;      /* DXGI_FORMAT_R8G8B8A8_UNORM */
   case PIPE_FORMAT_R8G8B8A8_SRGB: return 29;       /* DXGI_FORMAT_R8G8B8A8_UNORM_SRGB */
   case PIPE_FORMAT_B8G8R8A8_UNORM: return 87;      /* DXGI_FORMAT_B8G8R8A8_UNORM */
   case PIPE_FORMAT_B8G8R8A8_SRGB: return 91;       /* DXGI_FORMAT_B8G8R8A8_UNORM_SRGB */
   case PIPE_FORMAT_R10G10B10A2_UNORM: return 24;   /* DXGI_FORMAT_R10G10B10A2_UNORM */
   case PIPE_FORMAT_R16G16B16A16_FLOAT: return 10;  /* DXGI_FORMAT_R16G16B16A16_FLOAT */
   default: return 0;
   }
}

int
wglExportMetalTextureMWXR(unsigned texture, struct wgl_metal_texture_mwxr *out)
{
   struct stw_context *ctx = stw_current_context();
   struct st_interop_metal_texture metal;

   if (!ctx || !out ||
       st_interop_export_metal_texture(ctx->st, texture, &metal) != MESA_GLINTEROP_SUCCESS)
      return FALSE;

   out->mtl_texture = metal.mtl_texture;
   out->dxgi_format = dxgi_format(metal.format);
   out->width = metal.width;
   out->height = metal.height;
   out->levels = metal.levels;
   out->samples = metal.samples;
   return TRUE;
}

int
wglSyncMetalCopyMWXR(struct wgl_metal_sync_mwxr *sync)
{
   struct stw_context *ctx = stw_current_context();
   uint64_t rendered;

   if (!ctx || !sync)
      return FALSE;
   if (!ctx->metal_sync)
      ctx->metal_sync = CALLOC_STRUCT(st_interop_metal_sync);
   if (!ctx->metal_sync ||
       st_interop_sync_metal_copy(ctx->st, ctx->metal_sync, sync->event,
                                  &rendered) != MESA_GLINTEROP_SUCCESS)
      return FALSE;

   sync->event = ctx->metal_sync->event;
   sync->rendered = rendered;
   sync->copied = rendered ? rendered + 1 : 0;
   return TRUE;
}
