#include "mtl_gpu_timing.h"
/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "mtl_command_queue.h"

#include <Metal/MTLDevice.h>
#include <Metal/MTLCommandQueue.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include "util/u_debug.h"
#include "util/log.h"

/* MTL4CommitOptions */
mtl_commit_options *
mtl_new_commit_options(void)
{
   @autoreleasepool {
      return [MTL4CommitOptions new];
   }
}

void
mtl_commit_options_add_feedback_handler(mtl_commit_options *options,
                                        mtl_feedback_handler_callback callback,
                                        void *data)
{
   @autoreleasepool {
      MTL4CommitOptions* opt = (MTL4CommitOptions *)options;
      NSArray *encoder_samples = __atomic_load_n(&mtl_gpu_timing_enabled, __ATOMIC_ACQUIRE)
         ? mtl_gpu_timing_feedback_prepare(options) : nil;
      [opt addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
         @autoreleasepool {
            if (encoder_samples) mtl_gpu_timing_resolve(encoder_samples, feedback.error == nil);
            NSError *error = feedback.error;
            struct mtl_feedback_data feedback_data = (struct mtl_feedback_data){
               .user_data = data,
               .error_message =
                  error ? error.localizedDescription.UTF8String : NULL,
               .gpu_start = feedback.GPUStartTime,
               .gpu_end = feedback.GPUEndTime,
               .error = error
                           ? (enum mtl_command_queue_error)error.code
                           : MTL_COMMAND_QUEUE_ERROR_NONE,
            };
            callback(&feedback_data);
         }
      }];
      [encoder_samples release];
   }
}

void
mtl_commit_options_add_tracked_feedback_handler(
   mtl_commit_options *options, mtl_feedback_handler_callback callback,
   void *data, mtl_gpu_range_callback gpu_callback, void *gpu_data,
   uint64_t frame, uint32_t command_buffers, mtl_command_buffer **buffers)
{
   @autoreleasepool {
      MTL4CommitOptions *opt = (MTL4CommitOptions *)options;
      NSArray *encoder_samples = __atomic_load_n(&mtl_gpu_timing_enabled, __ATOMIC_ACQUIRE)
         ? mtl_gpu_timing_snapshot(buffers, command_buffers) : nil;
      [opt addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
         @autoreleasepool {
            /* These are the whole Metal commit range, not independent
             * timestamps for each buffer. Capture before the owner callback
             * can publish completion and allow device tracking teardown. */
            if (encoder_samples) mtl_gpu_timing_resolve(encoder_samples, feedback.error == nil);
            gpu_callback(gpu_data, frame, feedback.GPUStartTime,
                         feedback.GPUEndTime, command_buffers);
            NSError *error = feedback.error;
            struct mtl_feedback_data feedback_data = (struct mtl_feedback_data){
               .user_data = data,
               .error_message =
                  error ? error.localizedDescription.UTF8String : NULL,
               .gpu_start = feedback.GPUStartTime,
               .gpu_end = feedback.GPUEndTime,
               .error = error
                           ? (enum mtl_command_queue_error)error.code
                           : MTL_COMMAND_QUEUE_ERROR_NONE,
            };
            callback(&feedback_data);
         }
      }];
      [encoder_samples release];
   }
}

/* MTL4CommandQueue */
mtl_command_queue *
mtl_new_command_queue(mtl_device *device)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      id<MTL4CommandQueue> queue = [dev newMTL4CommandQueue];
      long priority = debug_get_num_option("KK_GPU_QUEUE_PRIORITY", -1);
      if (priority >= 0 && priority <= 2) {
         SEL set_fg = sel_registerName("setGPUPriority:");
         SEL set_bg = sel_registerName("setBackgroundGPUPriority:");
         SEL get_fg = sel_registerName("getGPUPriority");
         SEL get_bg = sel_registerName("getBackgroundGPUPriority");
         if ([queue respondsToSelector:set_fg] &&
             [queue respondsToSelector:set_bg] &&
             [queue respondsToSelector:get_fg] &&
             [queue respondsToSelector:get_bg]) {
            ((void (*)(id, SEL, long))objc_msgSend)(queue, set_fg, priority);
            ((void (*)(id, SEL, long))objc_msgSend)(queue, set_bg, priority);
            mesa_logi("kk: GPU queue priority requested=%ld foreground=%ld "
                      "background=%ld", priority,
                      ((long (*)(id, SEL))objc_msgSend)(queue, get_fg),
                      ((long (*)(id, SEL))objc_msgSend)(queue, get_bg));
         } else {
            mesa_logw("kk: GPU queue priority selectors unavailable");
         }
      } else if (priority != -1) {
         mesa_logw("kk: invalid KK_GPU_QUEUE_PRIORITY=%ld; expected -1..2",
                   priority);
      }
      return queue;
   }
}

void
mtl_command_queue_add_residency_set(mtl_command_queue *cmd_queue,
                                    mtl_residency_set *set)
{
   @autoreleasepool {
      id<MTL4CommandQueue> queue = (id<MTL4CommandQueue>)cmd_queue;
      id<MTLResidencySet> s = (id<MTLResidencySet>)set;
      return [queue addResidencySet:s];
   }
}

void
mtl_command_queue_remove_residency_set(mtl_command_queue *cmd_queue,
                                       mtl_residency_set *set)
{
   @autoreleasepool {
      id<MTL4CommandQueue> queue = (id<MTL4CommandQueue>)cmd_queue;
      id<MTLResidencySet> s = (id<MTLResidencySet>)set;
      return [queue removeResidencySet:s];
   }
}

void
mtl_signal_event(mtl_command_queue *queue, mtl_event *event, uint64_t value)
{
   @autoreleasepool {
      id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)queue;
      id<MTLEvent> e = (id<MTLEvent>)event;
      [q signalEvent:e value:value];
   }
}

void
mtl_wait_for_event(mtl_command_queue *queue, mtl_event *event, uint64_t value)
{
   @autoreleasepool {
      id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)queue;
      id<MTLEvent> e = (id<MTLEvent>)event;
      [q waitForEvent:e value:value];
   }
}

void
mtl_command_queue_commit(mtl_command_queue *queue,
                         mtl_command_buffer **command_buffers, uint32_t count,
                         mtl_commit_options *options)
{
   @autoreleasepool {
      id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)queue;
      id<MTL4CommandBuffer> *cmds = (id<MTL4CommandBuffer> *)command_buffers;
      MTL4CommitOptions *opt = (MTL4CommitOptions *)options;
      if (__atomic_load_n(&mtl_gpu_timing_enabled, __ATOMIC_ACQUIRE))
         mtl_gpu_timing_feedback_capture(options, command_buffers, count);
      [q commit:cmds count:count options:opt];
   }
}

void
mtl_command_queue_wait_for_drawable(mtl_command_queue *queue, void *drawable)
{
   @autoreleasepool {
      id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)queue;
      id<MTLDrawable> d = (id<MTLDrawable>)drawable;
      [q waitForDrawable:d];
   }
}

/* A drawable must not be presented before its queue has signalled it: a wait
 * for it that comes later never returns. The submit and the present request can
 * arrive in either order, because a submit whose waits are not submitted yet is
 * left to the queue's submit thread. The drawable remembers the first of the
 * two (NSNull: signalled, NSNumber: present at this time) and the second one
 * presents. Returns the other side's mark once both have arrived. */
static id
mtl_drawable_meet(id<MTLDrawable> drawable, id mark)
{
   static const char key;
   @synchronized (drawable) {
      id other = [[objc_getAssociatedObject(drawable, &key) retain] autorelease];
      if (other && (other == [NSNull null]) == (mark == [NSNull null]))
         return nil;
      objc_setAssociatedObject(drawable, &key, other ? nil : mark,
                               OBJC_ASSOCIATION_RETAIN);
      return other;
   }
}

static void
mtl_drawable_present_at(id<MTLDrawable> drawable, double host_time_s)
{
   if (host_time_s > 0.0)
      [drawable presentAtTime:host_time_s];
   else
      [drawable present];
}

void
mtl_command_queue_signal_drawable(mtl_command_queue *queue, void *drawable)
{
   @autoreleasepool {
      id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)queue;
      id<MTLDrawable> d = (id<MTLDrawable>)drawable;
      [q signalDrawable:d];
      NSNumber *requested = mtl_drawable_meet(d, [NSNull null]);
      if (requested)
         mtl_drawable_present_at(d, requested.doubleValue);
   }
}

void
mtl_drawable_present(void *drawable, double host_time_s)
{
   @autoreleasepool {
      id<MTLDrawable> d = (id<MTLDrawable>)drawable;
      if (mtl_drawable_meet(d, @(host_time_s)))
         mtl_drawable_present_at(d, host_time_s);
   }
}
