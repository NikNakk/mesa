// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
static long long clock_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
int main() {
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    assert(device);
    auto queue = [device newCommandQueue];
    unsigned w = 2 * atoi(getenv("VR_WIDTH")), h = atoi(getenv("VR_HEIGHT"));
    auto desc = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                     width:w
                                    height:h
                                 mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                 MTLTextureUsageRenderTarget;
    desc.storageMode = MTLStorageModePrivate;
    auto src = [device newTextureWithDescriptor:desc];
    auto dst = [device newTextureWithDescriptor:desc];
    auto cb = [queue commandBuffer];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = src;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(.25, .5, .75, 1);
    [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    NSError *error = nil;
    auto library = [device newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
kernel void linear(texture2d<float> src [[texture(0)]],texture2d<float,access::write> dst [[texture(1)]],uint2 p [[thread_position_in_grid]]) {
 uint2 size(dst.get_width(),dst.get_height());
 if(any(p>=size))return;
 constexpr sampler s(filter::linear,address::clamp_to_edge);
 dst.write(src.sample(s,(float2(p)+.75)/float2(size),level(0)),p);
})" options:nil error:&error];
    if (!library) {
      NSLog(@"%@", error);
      return 1;
    }
    auto pipeline = [device
        newComputePipelineStateWithFunction:[library
                                                newFunctionWithName:@"linear"]
                                      error:&error];
    assert(pipeline);
    for (int work = 0; work <= 1; ++work)
      for (int batch = 1; batch <= 8; batch *= 8)
        for (int i = -60; i < 30; i++)
          @autoreleasepool {
            id<MTLCommandBuffer> items[8];
            long long start = clock_ns(), record = 0, submit = 0;
            for (int j = 0; j < batch; j++) {
              auto t = clock_ns();
              items[j] = [queue commandBuffer];
              if (work) {
                auto e = [items[j] computeCommandEncoder];
                [e setComputePipelineState:pipeline];
                [e setTexture:src atIndex:0];
                [e setTexture:dst atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1)
                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
              }
              auto r = clock_ns();
              [items[j] commit];
              record += r - t;
              submit += clock_ns() - r;
            }
            auto queued = clock_ns();
            [items[batch - 1] waitUntilCompleted];
            auto end = clock_ns();
            for (int j = 0; j < batch; j++)
              assert(items[j].status == MTLCommandBufferStatusCompleted);
            if (i >= 0) {
              printf("VR,%s_x%d,%lld,%lld,%lld,%lld\n",
                     work ? "linear" : "empty", batch, record / batch,
                     submit / batch, (end - queued) / batch,
                     (end - start) / batch);
              if (work)
                printf("VR,native_gpu_span_x%d,0,0,0,%lld\n", batch,
                       (long long)((items[batch - 1].GPUEndTime -
                                    items[0].GPUStartTime) *
                                   1e9 / batch));
            }
          }
  }
}
