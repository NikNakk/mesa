/* SPDX-License-Identifier: MIT */
#ifndef KK_SAMPLER_EMULATION_H
#define KK_SAMPLER_EMULATION_H
#include "kk_device.h"
#include "kosmickrisp/libkk/kk_argument_table.h"
#include "util/u_atomic.h"

/* Domain bits, not a boolean: generic samplers must not enable cube work. */
static inline uint32_t
kk_sampler_emulation_active(const struct kk_device *dev)
{
   return p_atomic_read(&dev->sampler_emulation);
}

/* Domains are only ever added during the device's lifetime. */
static inline void
kk_sampler_enable_emulation(struct kk_device *dev, uint32_t domains)
{
   unsigned previous = p_atomic_read(&dev->sampler_emulation);
   while ((previous & domains) != domains) {
      unsigned observed = p_atomic_cmpxchg(&dev->sampler_emulation,
                                           previous, previous | domains);
      if (observed == previous) break;
      previous = observed;
   }
}
#endif
