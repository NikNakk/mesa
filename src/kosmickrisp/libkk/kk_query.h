/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright © 2024 Alyssa Rosenzweig
 * Copyright © 2024 Valve Corporation
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_QUERY_H
#define KK_QUERY_H

#include "compiler/libcl/libcl.h"

struct libkk_imm_write {
   DEVICE(uint32_t) address;
   uint32_t value;
};

#define LIBKK_QUERY_UNAVAILABLE (uint64_t)((int64_t)-1)

/* Occlusion remap entries at or above LIBKK_OQ_LOCAL name the query's own
 * report in its pool instead of a slot of the device visibility buffer.
 * Visibility slots stay below KK_MAX_OCCLUSION_QUERIES (32768). LOCAL is a
 * query that has not begun yet. LOCAL_VISIBLE is a query that found the
 * visibility buffer full and reports itself visible. */
#define LIBKK_OQ_LOCAL_VISIBLE 0xfffeu
#define LIBKK_OQ_LOCAL         0xffffu

#endif /* KK_QUERY_H */
