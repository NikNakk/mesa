/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */
#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_descriptor_set.h"
#include "kk_descriptor_set_layout.h"
#include "kk_fdm.h"
#include "kk_image.h"
#include "kk_sampler.h"
#include "kk_shader.h"
#include "kosmickrisp-rt-cps.h"
#include "kk_sparse.h"
#include "kk_format.h"

#include "kosmickrisp/compiler/nir_to_msl.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"
#include "vk_pipeline.h"

#include "vulkan/vulkan_core.h"

struct lower_descriptors_ctx {
   const struct kk_descriptor_set_layout *set_layouts[KK_MAX_SETS];

   bool raw_texel;
   bool standard_3d, standard_2d;
   bool image_array_alias;
   bool array_storage_alias;
   bool sparse_image_query;
   bool writable_msaa;
   bool robust_msaa_defaults;
   bool clamp_desc_array_bounds;
   nir_address_format ubo_addr_format;
   nir_address_format ssbo_addr_format;
};

static const struct kk_descriptor_set_binding_layout *
get_binding_layout(uint32_t set, uint32_t binding,
                   const struct lower_descriptors_ctx *ctx)
{
   assert(set < KK_MAX_SETS);
   assert(ctx->set_layouts[set] != NULL);

   const struct kk_descriptor_set_layout *set_layout = ctx->set_layouts[set];

   assert(binding < set_layout->binding_count);
   return &set_layout->binding[binding];
}

static nir_def *
load_speculatable(nir_builder *b, unsigned num_components, unsigned bit_size,
                  nir_def *addr, unsigned align)
{
   return nir_build_load_global_constant(b, num_components, bit_size, addr,
                                         .align_mul = align,
                                         .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_root(nir_builder *b, unsigned num_components, unsigned bit_size,
          nir_def *offset, unsigned align)
{
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = KK_ARGUMENT_ROOT);

   /* We've bound the address of the root descriptor, index in. */
   nir_def *addr = nir_iadd(b, root, nir_u2u64(b, offset));

   return load_speculatable(b, num_components, bit_size, addr, align);
}

static nir_def *
load_per_draw(nir_builder *b, unsigned num_components, unsigned bit_size,
              nir_def *offset, unsigned align)
{
   nir_def *per_draw = nir_load_per_draw_ptr_kk(b, 1, 64);

   /* We've bound the address of the per-draw data, index in. */
   nir_def *addr = nir_iadd(b, per_draw, nir_u2u64(b, offset));

   return load_speculatable(b, num_components, bit_size, addr, align);
}

/* helper macro for computing root descriptor byte offsets */
#define kk_root_descriptor_offset(member)                                      \
   offsetof(struct kk_root_descriptor_table, member)

/* helper macro for computing per-draw data byte offsets */
#define kk_per_draw_offset(member) offsetof(struct kk_per_draw_data, member)

static nir_def *
load_descriptor_set_addr(nir_builder *b, uint32_t set,
                         UNUSED const struct lower_descriptors_ctx *ctx)
{
   uint32_t set_addr_offset =
      kk_root_descriptor_offset(sets) + set * sizeof(uint64_t);

   return load_root(b, 1, 64, nir_imm_int(b, set_addr_offset), 8);
}

static nir_def *
load_dynamic_buffer_start(nir_builder *b, uint32_t set,
                          const struct lower_descriptors_ctx *ctx)
{
   int dynamic_buffer_start_imm = 0;
   for (uint32_t s = 0; s < set; s++) {
      if (ctx->set_layouts[s] == NULL) {
         dynamic_buffer_start_imm = -1;
         break;
      }

      dynamic_buffer_start_imm +=
         ctx->set_layouts[s]->vk.dynamic_descriptor_count;
   }

   if (dynamic_buffer_start_imm >= 0) {
      return nir_imm_int(b, dynamic_buffer_start_imm);
   } else {
      uint32_t root_offset =
         kk_root_descriptor_offset(set_dynamic_buffer_start) + set;

      return nir_u2u32(b, load_root(b, 1, 8, nir_imm_int(b, root_offset), 1));
   }
}

static nir_def *
load_descriptor(nir_builder *b, unsigned num_components, unsigned bit_size,
                uint32_t set, uint32_t binding, nir_def *index,
                unsigned offset_B, const struct lower_descriptors_ctx *ctx)
{
   const struct kk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index =
         nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));

   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      /* Get the index in the root descriptor table dynamic_buffers array. */
      nir_def *dynamic_buffer_start = load_dynamic_buffer_start(b, set, ctx);

      index = nir_iadd(b, index,
                       nir_iadd_imm(b, dynamic_buffer_start,
                                    binding_layout->dynamic_buffer_index));

      nir_def *table = load_root(b, 1, 64,
         nir_imm_int(b, kk_root_descriptor_offset(dynamic_buffers)), 8);
      nir_def *addr = nir_iadd(b, table, nir_u2u64(b,
         nir_imul_imm(b, index, sizeof(struct kk_buffer_address))));
      nir_def *desc = load_speculatable(b, offset_B ? num_components : 3, bit_size,
         nir_iadd_imm(b, addr, offset_B), offset_B ? 4 : 16);
      if (offset_B) return desc;
      assert(num_components == 4 && bit_size == 32);

      /* The residency word is not part of the bounded address. Keep its
       * byte offset zero without fetching the unused fourth descriptor word. */
      return nir_pad_vector_imm_int(b, desc, 0, 4);
   }

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
      nir_def *base_addr = nir_iadd_imm(
         b, load_descriptor_set_addr(b, set, ctx), binding_layout->offset);

      assert(binding_layout->stride == 1);
      const uint32_t binding_size = binding_layout->array_size;

      /* Convert it to nir_address_format_64bit_bounded_global */
      assert(num_components == 4 && bit_size == 32);
      return nir_vec4(b, nir_unpack_64_2x32_split_x(b, base_addr),
                      nir_unpack_64_2x32_split_y(b, base_addr),
                      nir_imm_int(b, binding_size), nir_imm_int(b, 0));
   }

   default: {
      assert(binding_layout->stride > 0);
      nir_def *desc_ubo_offset =
         nir_iadd_imm(b, nir_imul_imm(b, index, binding_layout->stride),
                      binding_layout->offset + offset_B);

      unsigned desc_align_mul = (1 << (ffs(binding_layout->stride) - 1));
      desc_align_mul = MIN2(desc_align_mul, 16);
      unsigned desc_align_offset = binding_layout->offset + offset_B;
      desc_align_offset %= desc_align_mul;

      const bool buffer_address = offset_B == 0 &&
         (binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_def *set_addr = load_descriptor_set_addr(b, set, ctx);
      nir_def *desc = nir_load_global_constant_offset(
         b, buffer_address ? 3 : num_components, bit_size, set_addr, desc_ubo_offset,
         .align_mul = desc_align_mul, .align_offset = desc_align_offset,
         .access = ACCESS_CAN_SPECULATE);

      if (buffer_address) {
         assert(num_components == 4 && bit_size == 32);
         desc = nir_pad_vector_imm_int(b, desc, 0, 4);
      }
      return desc;
   }
   }
}

static bool
is_idx_intrin(nir_intrinsic_instr *intrin)
{
   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      intrin = nir_src_as_intrinsic(intrin->src[0]);
      if (intrin == NULL)
         return false;
   }

   return intrin->intrinsic == nir_intrinsic_vulkan_resource_index;
}

static nir_def *
load_descriptor_for_idx_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                               const struct lower_descriptors_ctx *ctx)
{
   nir_def *index = nir_imm_int(b, 0);

   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      index = nir_iadd(b, index, intrin->src[1].ssa);
      intrin = nir_src_as_intrinsic(intrin->src[0]);
   }

   assert(intrin->intrinsic == nir_intrinsic_vulkan_resource_index);
   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   index = nir_iadd(b, index, intrin->src[0].ssa);

   if (nir_intrinsic_desc_type(intrin) == nir_descriptor_type_acceleration_structure)
      return load_descriptor(b, 1, 64, set, binding, index, 0, ctx);
   return load_descriptor(b, 4, 32, set, binding, index, 0, ctx);
}

static bool
try_lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                                 const struct lower_descriptors_ctx *ctx)
{
   ASSERTED const nir_descriptor_type desc_type =
      nir_intrinsic_desc_type(intrin);
   b->cursor = nir_before_instr(&intrin->instr);

   nir_intrinsic_instr *idx_intrin = nir_src_as_intrinsic(intrin->src[0]);
   if (idx_intrin == NULL || !is_idx_intrin(idx_intrin)) {
      assert(desc_type == nir_descriptor_type_storage_buffer);
      return false;
   }

   nir_def *desc = load_descriptor_for_idx_intrin(b, idx_intrin, ctx);

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
_lower_sysval_to_root_table(nir_builder *b, nir_intrinsic_instr *intrin,
                            uint32_t root_table_offset)
{
   b->cursor = nir_instr_remove(&intrin->instr);
   assert((root_table_offset & 3) == 0 && "aligned");

   nir_def *val = load_root(b, intrin->def.num_components, intrin->def.bit_size,
                            nir_imm_int(b, root_table_offset), 4);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_root_table(b, intrin, member)                          \
   _lower_sysval_to_root_table(b, intrin, kk_root_descriptor_offset(member))

static bool
_lower_sysval_to_per_draw(nir_builder *b, nir_intrinsic_instr *intrin,
                          uint32_t per_draw_offset)
{
   b->cursor = nir_instr_remove(&intrin->instr);
   assert((per_draw_offset & 3) == 0 && "aligned");

   nir_def *val =
      load_per_draw(b, intrin->def.num_components, intrin->def.bit_size,
                    nir_imm_int(b, per_draw_offset), 4);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_per_draw(b, intrin, member)                            \
   _lower_sysval_to_per_draw(b, intrin, kk_per_draw_offset(member))

static bool
lower_load_push_constant(nir_builder *b, nir_intrinsic_instr *load,
                         const struct lower_descriptors_ctx *ctx)
{
   const uint32_t push_region_offset = kk_root_descriptor_offset(push);
   const uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   nir_def *offset =
      nir_iadd_imm(b, load->src[0].ssa, push_region_offset + base);

   nir_def *val = load_root(b, load->def.num_components, load->def.bit_size,
                            offset, load->def.bit_size / 8);

   nir_def_rewrite_uses(&load->def, val);

   return true;
}

static void
get_resource_deref_binding(nir_builder *b, nir_deref_instr *deref,
                           uint32_t *set, uint32_t *binding, nir_def **index)
{
   if (deref->deref_type == nir_deref_type_array) {
      *index = deref->arr.index.ssa;
      deref = nir_deref_instr_parent(deref);
   } else {
      *index = nir_imm_int(b, 0);
   }

   assert(deref->deref_type == nir_deref_type_var);
   nir_variable *var = deref->var;

   *set = var->data.descriptor_set;
   *binding = var->data.binding;
}

static nir_def *
load_resource_addr(nir_builder *b, unsigned num_components, unsigned bit_size,
                   nir_deref_instr *deref, unsigned offset_B,
                   const struct lower_descriptors_ctx *ctx)
{
   if (deref->deref_type == nir_deref_type_cast)
      return nir_iadd_imm(b, deref->parent.ssa, offset_B);
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);

   const struct kk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index =
         nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));

   assert(binding_layout->stride > 0);
   nir_def *desc_ubo_offset =
      nir_iadd_imm(b, nir_imul_imm(b, index, binding_layout->stride),
                   binding_layout->offset + offset_B);

   return nir_iadd(b, load_descriptor_set_addr(b, set, ctx),
                   nir_u2u64(b, desc_ubo_offset));
}

static nir_def *
load_resource_deref_desc(nir_builder *b, unsigned num_components,
                         unsigned bit_size, nir_deref_instr *deref,
                         unsigned offset_B,
                         const struct lower_descriptors_ctx *ctx)
{
   if (deref->deref_type == nir_deref_type_cast)
      return nir_load_global_constant(b, num_components, bit_size,
         nir_iadd_imm(b, deref->parent.ssa, offset_B),
         .align_mul = MIN2(bit_size / 8, 4));
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   return load_descriptor(b, num_components, bit_size, set, binding, index,
                          offset_B, ctx);
}

/* Preserve logical view bounds before adding the Metal-alignment prefix.
 * Negative and overflowing coordinates must not access that prefix. */
static nir_def *
kk_texel_buffer_coord(nir_builder *b, nir_def *coord, nir_def *metadata,
                      bool may_be_rgb32)
{
   nir_def *word = nir_channel(b, metadata, 0);
   nir_def *offset = may_be_rgb32 ? nir_iand_imm(b, word, ~KK_TEXEL_BUFFER_RGB32) : word;
   nir_def *stride = may_be_rgb32 ?
      nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, word, KK_TEXEL_BUFFER_RGB32), 0),
                 nir_imm_int(b, 3), nir_imm_int(b, 1)) : nir_imm_int(b, 1);
   nir_def *count = nir_channel(b, metadata, 1);
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *in_bounds = nir_ult(b, x, count);
   nir_def *shifted = nir_bcsel(b, in_bounds, nir_iadd(b, nir_imul(b, x, stride), offset),
                               nir_imm_int(b, -1));
   return coord->num_components == 1 ? shifted
                                    : nir_vector_insert_imm(b, coord, shifted, 0);
}


#include "kk_raw_texel_nir.h"

/* Native R64 records already carry a BDA. Share raw byte access, including
 * sparse residency and bounds, without treating that address as a texture ID. */
static bool
kk_lower_buffer64(nir_builder *b, nir_intrinsic_instr *intr,
                   nir_deref_instr *deref, const struct lower_descriptors_ctx *ctx)
{
   if (nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_BUF)
      return false;
   struct kk_raw_texel_access op = {0};
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load: op.operation = KK_RAW_TEXEL_READ; break;
   case nir_intrinsic_image_deref_store: op.operation = KK_RAW_TEXEL_WRITE; break;
   case nir_intrinsic_image_deref_atomic: op.operation = KK_RAW_TEXEL_ATOMIC; break;
   case nir_intrinsic_image_deref_atomic_swap: op.operation = KK_RAW_TEXEL_SWAP; break;
   default: return false;
   }
   const bool store = op.operation == KK_RAW_TEXEL_WRITE;
   op.bits = store ? intr->src[3].ssa->bit_size : intr->def.bit_size;
   if (op.bits != 64)
      return false;
   op.base = load_resource_deref_desc(b, 1, 64, deref, 0, ctx);
   op.coord = nir_channel(b, intr->src[1].ssa, 0);
   op.tail = load_resource_deref_desc(b, 4, 32, deref,
      sizeof(struct kk_storage_image_descriptor), ctx);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   op.access = nir_intrinsic_access(intr) | (var ? var->data.access : 0);
   op.type = store ? nir_intrinsic_src_type(intr) :
      nir_intrinsic_has_atomic_op(intr)
         ? nir_atomic_op_type(nir_intrinsic_atomic_op(intr)) | 64
         : nir_intrinsic_dest_type(intr);
   op.components = store ? 0 : intr->def.num_components;
   op.sparse_result = intr->intrinsic == nir_intrinsic_image_deref_sparse_load;
   if (store || op.operation == KK_RAW_TEXEL_ATOMIC || op.operation == KK_RAW_TEXEL_SWAP)
      op.data = intr->src[3].ssa;
   if (op.operation == KK_RAW_TEXEL_SWAP)
      op.compare = intr->src[4].ssa;
   if (nir_intrinsic_has_atomic_op(intr))
      op.atomic_op = nir_intrinsic_atomic_op(intr);
   nir_def *count = load_resource_deref_desc(b, 1, 32, deref,
      offsetof(struct kk_storage_image_descriptor, texel_count), ctx);
   const enum pipe_format format = nir_alu_type_get_base_type(op.type) == nir_type_int
      ? PIPE_FORMAT_R64_SINT : PIPE_FORMAT_R64_UINT;
   nir_def *value = kk_raw_access(b, nir_imm_int(b, 0), count, format, &op);
   if (store)
      nir_instr_remove(&intr->instr);
   else
      nir_def_replace(&intr->def, value);
   return true;
}

#include "kk_maintenance11.h"
#include "kk_maintenance11_multiplane.h"

#include "kk-writable-msaa-nir.h"

#include "kk_standard_sparse_3d_nir.h"
#include "kk_standard_sparse_2d_nir.h"

static nir_def *
kk_load_rate_u32(nir_builder *b, nir_def *addr, unsigned offset,
                 unsigned components)
{
   return nir_build_load_global_constant(b, components, 32,
                                         nir_iadd_imm(b, addr, offset),
                                         .align_mul = 4);
}

/* Implicit foveation (KK_IMPLICIT_STORAGE): integer coordinates of storage loads, stores
 * and atomics on a foveated image go through its rate map, screen to physical, as
 * sampled fetches do. Several screen texels may then store to one physical texel. */
static void
kk_lower_storage_coord(nir_builder *b, nir_intrinsic_instr *intr, nir_deref_instr *deref,
                       const struct lower_descriptors_ctx *ctx)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      break;
   default:
      return;
   }
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (dim != GLSL_SAMPLER_DIM_2D && dim != GLSL_SAMPLER_DIM_MS)
      return;
   nir_def *coord = intr->src[1].ssa;
   if (coord->num_components < 2 || coord->bit_size != 32)
      return;

   nir_def *addr = load_resource_deref_desc(
      b, 1, 64, deref, offsetof(struct kk_storage_image_descriptor, rate_params), ctx);
   nir_push_if(b, nir_ine_imm(b, addr, 0));
   nir_def *valid =
      kk_load_rate_u32(b, addr, offsetof(struct kk_rate_params_header, valid), 1);
   nir_push_if(b, nir_ine_imm(b, valid, 0));

   nir_def *layer = load_resource_deref_desc(
      b, 1, 32, deref, offsetof(struct kk_storage_image_descriptor, rate_base_layer), ctx);
   if (nir_intrinsic_image_array(intr))
      layer = nir_iadd(b, layer, nir_channel(b, coord, 2));
   nir_def *layers =
      kk_load_rate_u32(b, addr, offsetof(struct kk_rate_params_header, layers), 1);
   layer = nir_umin(b, layer, nir_iadd_imm(b, layers, -1));
   nir_def *phys_addr = nir_iadd(
      b, nir_iadd_imm(b, addr, offsetof(struct kk_rate_params_header, physical)),
      nir_u2u64(b, nir_imul_imm(b, layer, 8)));
   nir_def *phys_size = nir_u2f32(
      b, nir_build_load_global_constant(b, 2, 32, phys_addr, .align_mul = 4));

   nir_def *xy = nir_fadd_imm(b, nir_i2f32(b, nir_channels(b, coord, 0x3)), 0.5f);
   nir_def *ph = nir_rate_map_screen_to_physical_kk(
      b, nir_iadd_imm(b, addr, KK_RATE_PARAMS_HEADER_B), xy, layer);
   ph = nir_fmax(b, ph, nir_imm_float(b, 0.5f));
   ph = nir_fmin(b, ph, nir_fadd_imm(b, phys_size, -0.5f));
   nir_def *uv = nir_f2i32(b, nir_ffloor(b, ph));

   nir_def *comps[4];
   for (unsigned i = 0; i < coord->num_components; i++)
      comps[i] = i < 2 ? nir_channel(b, uv, i) : nir_channel(b, coord, i);
   nir_def *mapped = nir_vec(b, comps, coord->num_components);
   nir_pop_if(b, NULL);
   nir_def *inner = nir_if_phi(b, mapped, coord);
   nir_pop_if(b, NULL);
   nir_def *result = nir_if_phi(b, inner, coord);
   nir_src_rewrite(&intr->src[1], result);
}

static bool
lower_image_intrin(nir_builder *b, nir_intrinsic_instr *intr,
                   const struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (kk_implicit_fdm_enabled() && kk_implicit_storage_enabled())
      kk_lower_storage_coord(b, intr, deref, ctx);
   if (kk_lower_buffer64(b, intr, deref, ctx)) return true;

   bool may_be_rgb32 = false;
   if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF) {
      const enum pipe_format format = nir_intrinsic_format(intr);
      may_be_rgb32 = format == PIPE_FORMAT_NONE || kk_format_is_rgb32(format);
      if (intr->intrinsic == nir_intrinsic_image_deref_size) {
         nir_def *count = load_resource_deref_desc(b, 1, 32, deref,
            offsetof(struct kk_storage_image_descriptor, texel_count), ctx);
         nir_def_replace(&intr->def, count);
         return true;
      }
      nir_def *metadata = load_resource_deref_desc(
         b, 2, 32, deref,
         offsetof(struct kk_storage_image_descriptor, texel_offset), ctx);
      if (intr->intrinsic == nir_intrinsic_image_deref_load ||
          intr->intrinsic == nir_intrinsic_image_deref_sparse_load ||
          intr->intrinsic == nir_intrinsic_image_deref_store ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic_swap)
      {
         nir_def *coord = kk_texel_buffer_coord(b, intr->src[1].ssa, metadata, may_be_rgb32);
         nir_src_rewrite(&intr->src[1], coord);
         if (intr->intrinsic == nir_intrinsic_image_deref_sparse_load) {
            nir_def *residency = load_resource_deref_desc(b, 4, 32, deref,
               sizeof(struct kk_storage_image_descriptor), ctx);
            nir_src_rewrite(&intr->src[2], nir_b2i32(b, kk_nir_sparse_buffer_resident(b, residency, coord)));
         }
      }
   }

   /* Reads and queries use the texture descriptor; writes and atomics PBE. */
   unsigned offs =
      offsetof(struct kk_storage_image_descriptor, image_gpu_resource_id);

   nir_def *resource_addr = load_resource_addr(b, 1, 64, deref, offs, ctx);
   nir_def *descriptor_address = resource_addr;

   bool sparse_array_dimension = nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_1D ||
                                 nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D;
   nir_def *sparse_descriptor = NULL;
   const bool array_alias = kk_alias_storage_array_possible(intr, ctx);
   if (sparse_array_dimension && (ctx->sparse_image_query || array_alias)) {
      sparse_descriptor = load_resource_deref_desc(b, 2, 64, deref,
         offsetof(struct kk_storage_image_descriptor, image_gpu_resource_id), ctx);
      if (ctx->sparse_image_query) {
         resource_addr = kk_nir_storage_sparse_handle_address(b, descriptor_address,
            sparse_descriptor, nir_intrinsic_image_array(intr));
      } else {
         /* No sparse image can exist on this device. Only the inline native
          * array alias may change the ordinary primary-slot address. */
         resource_addr = nir_bcsel(b,
            nir_ine_imm(b, nir_channel(b, sparse_descriptor, 1), 0),
            nir_iadd_imm(b, descriptor_address,
               offsetof(struct kk_storage_image_descriptor, image_array_gpu_resource_id)),
            descriptor_address);
      }
   }
   if (ctx->sparse_image_query &&
       intr->intrinsic == nir_intrinsic_image_deref_sparse_load &&
       nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_BUF &&
       nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_MS) {
      nir_def *query = load_resource_deref_desc(b, 1, 64, deref,
         offsetof(struct kk_storage_image_descriptor, texel_offset), ctx);
      query = sparse_array_dimension ?
         kk_nir_storage_sparse_descriptor_query(b, sparse_descriptor) :
         kk_nir_storage_sparse_query_decode(b, query);
      nir_def *lod = intr->src[3].ssa;
      resource_addr = kk_nir_sparse_view_address(b, resource_addr, query, &lod, true,
         sparse_array_dimension && nir_intrinsic_image_array(intr));
      nir_src_rewrite(&intr->src[3], lod);
   }

   if (ctx->writable_msaa && kk_lower_msaa_storage(b, intr, ctx))
      return true;

   nir_alu_type type;
   if (nir_intrinsic_has_atomic_op(intr)) {
      type = nir_atomic_op_type(nir_intrinsic_atomic_op(intr));
      type |= intr->src[3].ssa->bit_size;
   } else if (nir_intrinsic_has_dest_type(intr)) {
      type = nir_intrinsic_dest_type(intr);
   } else if (nir_intrinsic_has_src_type(intr)) {
      type = nir_intrinsic_src_type(intr);
   } else {
      type = nir_type_uint32;
   }

   nir_variable *var = nir_deref_instr_get_variable(deref);
   enum gl_access_qualifier access = var ? var->data.access : nir_intrinsic_access(intr);
   nir_def *handle = nir_load_texture_handle_kk(
      b, 1, 64, resource_addr, .dest_type = type,
      .image_dim = nir_intrinsic_image_dim(intr),
      .image_array = nir_intrinsic_image_array(intr),
      .access = nir_intrinsic_access(intr) | access,
      .flags = nir_alu_type_get_type_size(type) == 64 ? MSL_ACCESS_READ_WRITE :
               msl_convert_access_flag(access));

   if (!var) nir_src_rewrite(&intr->src[0], nir_imm_int(b, 0));
   if (intr->intrinsic == nir_intrinsic_image_deref_levels) {
      intr->intrinsic = nir_intrinsic_bindless_image_levels;
      nir_src_rewrite(&intr->src[0], handle);
   } else {
      nir_rewrite_image_intrinsic(intr, handle, nir_image_intrinsic_type_bindless);
   if (kk_alias_lower_array_atomic(b, intr, deref, ctx, sparse_descriptor,
                                  descriptor_address, resource_addr, type,
                                  nir_intrinsic_access(intr) | access,
                                  msl_convert_access_flag(access)))
      return true;
   }

   if (kk_standard_3d_lower_image(b, intr, deref, type, resource_addr, ctx)) return true;
   if (kk_standard_2d_lower_image(b, intr, deref, type, resource_addr, ctx)) return true;

   if (may_be_rgb32 && nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF &&
       ((intr->intrinsic == nir_intrinsic_bindless_image_load &&
         (nir_def_components_read(&intr->def) & ~1u)) ||
        intr->intrinsic == nir_intrinsic_bindless_image_store)) {
      nir_def *metadata = load_resource_deref_desc(
         b, 2, 32, deref,
         offsetof(struct kk_storage_image_descriptor, texel_offset), ctx);
      nir_def *rgb32 = nir_ine_imm(b, nir_iand_imm(b, nir_channel(b, metadata, 0),
                                                 KK_TEXEL_BUFFER_RGB32), 0);
      nir_def *coord = intr->src[1].ssa;
      nir_def *base = nir_channel(b, coord, 0);
      nir_def *valid = nir_ine_imm(b, base, -1);
      if (intr->intrinsic == nir_intrinsic_bindless_image_load) {
         b->cursor = nir_after_instr(&intr->instr);
         nir_intrinsic_instr *first = nir_instr_as_intrinsic(
            nir_instr_clone(b->shader, &intr->instr));
         nir_builder_instr_insert(b, &first->instr);
         nir_push_if(b, rgb32);
         nir_def *rgb[4] = {nir_channel(b, &first->def, 0)};
         unsigned components = nir_def_components_read(&intr->def);
         for (unsigned c = 1; c < 3; ++c) {
            if (!(components & BITFIELD_BIT(c))) {
               rgb[c] = nir_undef(b, 1, intr->def.bit_size);
               continue;
            }
            nir_def *at = nir_vector_insert_imm(b, coord,
               nir_bcsel(b, valid, nir_iadd_imm(b, base, c), base), 0);
            nir_intrinsic_instr *component = nir_instr_as_intrinsic(
               nir_instr_clone(b->shader, &intr->instr));
            nir_builder_instr_insert(b, &component->instr);
            nir_src_rewrite(&component->src[1], at);
            rgb[c] = nir_channel(b, &component->def, 0);
         }
         nir_def *one = nir_alu_type_get_base_type(type) == nir_type_float ?
            nir_imm_floatN_t(b, 1, intr->def.bit_size) :
            nir_imm_intN_t(b, 1, intr->def.bit_size);
         rgb[3] = nir_bcsel(b, valid, one, nir_imm_intN_t(b, 0, intr->def.bit_size));
         nir_def *assembled = nir_vec(b, rgb, intr->def.num_components);
         nir_pop_if(b, NULL);
         nir_def *result = nir_if_phi(b, assembled, &first->def);
         nir_def_replace(&intr->def, result);
      } else {
         nir_def *value = intr->src[3].ssa;
         nir_push_if(b, rgb32);
         for (unsigned c = 0; c < 3; ++c) {
            nir_def *at = nir_vector_insert_imm(b, coord,
               nir_bcsel(b, valid, nir_iadd_imm(b, base, c), base), 0);
            nir_def *scalar = nir_replicate(b, nir_channel(b, value, c),
                                            value->num_components);
            nir_intrinsic_instr *component = nir_instr_as_intrinsic(
               nir_instr_clone(b->shader, &intr->instr));
            nir_builder_instr_insert(b, &component->instr);
            nir_src_rewrite(&component->src[1], at);
            nir_src_rewrite(&component->src[3], scalar);
         }
         nir_push_else(b, NULL);
         nir_builder_instr_insert(b, nir_instr_clone(b->shader, &intr->instr));
         nir_pop_if(b, NULL);
         nir_instr_remove(&intr->instr);
      }
   }


   return true;
}

static bool
try_lower_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                 const struct lower_descriptors_ctx *ctx)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_vulkan_descriptor:
      return try_lower_load_vulkan_descriptor(b, intrin, ctx);

   case nir_intrinsic_load_workgroup_size:
      UNREACHABLE("Should have been lowered by nir_lower_cs_intrinsics()");

   case nir_intrinsic_load_view_index:
      /* Active multiview was lowered before descriptor lowering, including
       * the Poly and task/mesh replay paths. No-view shaders need no extra
       * traversal, uniform or dependence on early system-value metadata. */
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def_replace(&intrin->def, nir_imm_int(b, 0));
      return true;

   case nir_intrinsic_load_cmat_map_kk: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
      nir_def_rewrite_uses(&intrin->def, nir_iadd_imm(b, root,
         kk_root_descriptor_offset(cs.matrix_coordinates)));
      nir_instr_remove(&intrin->instr);
      return true;
   }

   case nir_intrinsic_load_base_workgroup_id:
      return lower_sysval_to_root_table(b, intrin, cs.base_group);

   case nir_intrinsic_load_blend_const_color_rgba:
      return lower_sysval_to_root_table(b, intrin, draw.blend_constant);

   case nir_intrinsic_load_clip_z_coeff:
      return lower_sysval_to_root_table(b, intrin, draw.clip_z_coeff);

   case nir_intrinsic_load_is_depth_clamp_emulated_kk: {
      unsigned offset = kk_root_descriptor_offset(draw.emulate_depth_clamp);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 8, nir_imm_int(b, offset), 1);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 1));
      return true;
   }

   case nir_intrinsic_load_is_viewport_z_transform_emulated_kk: {
      unsigned offset = kk_root_descriptor_offset(draw.emulate_viewport_z);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 8, nir_imm_int(b, offset), 1);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 1));
      return true;
   }

   case nir_intrinsic_load_viewport_z_range_kk: {
      unsigned offset = kk_root_descriptor_offset(draw.viewport_z_range);
      assert((offset & 3) == 0 && "aligned");
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *vp_offset =
         nir_imul_imm(b, intrin->src[0].ssa, sizeof(float) * 2u);
      nir_def *root_offset = nir_iadd_imm(b, vp_offset, offset);
      nir_def *val = load_root(b, 2, 32, root_offset, 4);
      nir_def_rewrite_uses(&intrin->def, val);
      return true;
   }

   case nir_intrinsic_load_push_constant:
      return lower_load_push_constant(b, intrin, ctx);

   case nir_intrinsic_load_draw_id:
      return lower_sysval_to_per_draw(b, intrin, draw_id);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_store_block_agx:
   case nir_intrinsic_image_deref_levels:
      return lower_image_intrin(b, intrin, ctx);

   default:
      return false;
   }
}

#include "../compiler/kk-sampler-params-nir.h"
#include "kk_sampler_minmax.h"
#include "kk_sparse_sample_nir.h"
#include "kk_standard_sparse_3d_sample.h"
#include "kk_non_seamless_cube.h"
#include "kk-sampler-helpers-nir.h"

static bool
kk_sampler_deref_is_subsampled(nir_builder *b, nir_deref_instr *deref,
                               const struct lower_descriptors_ctx *ctx)
{
   if (kk_implicit_fdm_enabled() && !debug_get_bool_option("KK_IMPLICIT_NO_SAMPLE", false))
      return true;
   if (deref->deref_type == nir_deref_type_cast)
      return false;
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   const struct kk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);
   return binding_layout->immutable_samplers != NULL &&
          binding_layout->immutable_samplers[0] != NULL &&
          (binding_layout->immutable_samplers[0]->vk.flags &
           VK_SAMPLER_CREATE_SUBSAMPLED_BIT_EXT);
}

static void
kk_lower_subsampled_coord(nir_builder *b, nir_tex_instr *tex,
                          nir_deref_instr *texture, uint64_t plane_offset_B,
                          const struct lower_descriptors_ctx *ctx)
{
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0)
      return;
   nir_def *coord = tex->src[ci].src.ssa;
   if (coord->num_components < 2 || coord->bit_size != 32)
      return;
   const bool fetch = tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms;

   nir_def *addr = load_resource_deref_desc(
      b, 1, 64, texture,
      plane_offset_B + offsetof(struct kk_sampled_image_descriptor, rate_params),
      ctx);

   nir_push_if(b, nir_ine_imm(b, addr, 0));
   nir_def *valid =
      kk_load_rate_u32(b, addr, offsetof(struct kk_rate_params_header, valid), 1);
   nir_push_if(b, nir_ine_imm(b, valid, 0));

   nir_def *screen = nir_u2f32(
      b, load_resource_deref_desc(
            b, 2, 32, texture,
            plane_offset_B +
               offsetof(struct kk_sampled_image_descriptor, rate_image_size),
            ctx));
   nir_def *layer = load_resource_deref_desc(
      b, 1, 32, texture,
      plane_offset_B +
         offsetof(struct kk_sampled_image_descriptor, rate_base_layer),
      ctx);
   if (tex->is_array) {
      nir_def *l = nir_channel(b, coord, coord->num_components - 1);
      if (!fetch)
         l = nir_f2u32(b, nir_fround_even(b, l));
      layer = nir_iadd(b, layer, l);
   }
   nir_def *layers =
      kk_load_rate_u32(b, addr, offsetof(struct kk_rate_params_header, layers), 1);
   layer = nir_umin(b, layer, nir_iadd_imm(b, layers, -1));
   nir_def *phys_addr = nir_iadd(
      b, nir_iadd_imm(b, addr, offsetof(struct kk_rate_params_header, physical)),
      nir_u2u64(b, nir_imul_imm(b, layer, 8)));
   nir_def *phys_size = nir_u2f32(
      b, nir_build_load_global_constant(b, 2, 32, phys_addr, .align_mul = 4));

   nir_def *xy = fetch ? nir_fadd_imm(b, nir_i2f32(b, nir_channels(b, coord, 0x3)), 0.5f)
                       : nir_fmul(b, nir_channels(b, coord, 0x3), screen);
   nir_def *ph = nir_rate_map_screen_to_physical_kk(
      b, nir_iadd_imm(b, addr, KK_RATE_PARAMS_HEADER_B), xy, layer);
   ph = nir_fmax(b, ph, nir_imm_float(b, 0.5f));
   ph = nir_fmin(b, ph, nir_fadd_imm(b, phys_size, -0.5f));
   nir_def *uv = fetch ? nir_f2i32(b, nir_ffloor(b, ph)) : nir_fdiv(b, ph, screen);

   nir_def *comps[4];
   for (unsigned i = 0; i < coord->num_components; i++)
      comps[i] = i < 2 ? nir_channel(b, uv, i) : nir_channel(b, coord, i);
   nir_def *mapped = nir_vec(b, comps, coord->num_components);
   nir_pop_if(b, NULL);
   nir_def *inner = nir_if_phi(b, mapped, coord);
   nir_pop_if(b, NULL);
   nir_def *result = nir_if_phi(b, inner, coord);

   nir_src_rewrite(&tex->src[ci].src, result);
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex,
          const struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&tex->instr);

   /* Old lod-bias queries use the same complete-metadata decoder too. */
   if (tex->op == nir_texop_lod_bias && !(tex->backend_flags & KK_SAMPLE_METADATA))
      tex->backend_flags |= KK_SAMPLE_METADATA | KK_SAMPLE_LOWER_NATIVE_BIAS |
         (KK_SAMPLER_META_BIAS << KK_SAMPLE_METADATA_SHIFT);

   if (tex->op == nir_texop_lod && !(tex->backend_flags & KK_SAMPLE_HELPER)) {
      nir_def *minimum = kk_sampler_query_metadata(b, tex, KK_SAMPLER_META_MIN_LOD, false);
      nir_def *maximum = kk_sampler_query_metadata(b, tex, KK_SAMPLER_META_MAX_LOD, false);
      lower_tex(b, nir_instr_as_tex(nir_def_instr(minimum)), ctx);
      lower_tex(b, nir_instr_as_tex(nir_def_instr(maximum)), ctx);
      nir_tex_instr_add_src(tex, nir_tex_src_min_lod, minimum);
      nir_tex_instr_add_src(tex, nir_tex_src_max_lod_kk, maximum);
      if (b->shader->info.stage == MESA_SHADER_COMPUTE &&
          b->shader->info.derivative_group == DERIVATIVE_GROUP_LINEAR) {
         b->cursor = nir_before_instr(&tex->instr);
         nir_def *bias = kk_sampler_query_metadata(b, tex, KK_SAMPLER_META_QUERY_BIAS, false);
         nir_def *mode = kk_sampler_query_metadata(b, tex, KK_SAMPLER_META_MIPMAP, false);
         lower_tex(b, nir_instr_as_tex(nir_def_instr(bias)), ctx);
         lower_tex(b, nir_instr_as_tex(nir_def_instr(mode)), ctx);
         b->cursor = nir_before_instr(&tex->instr);
         nir_tex_instr_add_src(tex, nir_tex_src_backend1,
            nir_vec4(b, nir_u2u32(b, nir_f2f16(b, bias)), nir_f2u32(b, mode),
                     nir_imm_int(b, 0), nir_imm_int(b, 0)));
      }
      b->cursor = nir_before_instr(&tex->instr);
   }

   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   if (!texture) {
      assert(!sampler);
      return false;
   }

   nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;
   const nir_deref_instr *texture_deref =
      nir_src_as_deref(nir_src_for_ssa(texture));
   const bool cube_face = tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
      glsl_get_sampler_dim(glsl_without_array(texture_deref->type)) == GLSL_SAMPLER_DIM_CUBE;
   const uint64_t plane_offset_B =
      plane * sizeof(struct kk_sampled_image_descriptor);
   bool heap_image = nir_src_as_deref(nir_src_for_ssa(texture))->deref_type == nir_deref_type_cast;
   uint64_t image_plane_offset_B = heap_image ? 0 : plane_offset_B;
   uint64_t image_id_offset_B = heap_image && plane
      ? (plane == 1 ? offsetof(struct kk_sampled_image_descriptor, aux_resource_id)
                    : offsetof(struct kk_sampled_image_descriptor, aux_word))
      : plane_offset_B;

   kk_sample_descriptor(b, tex, sampler, plane_offset_B, ctx);
   if (tex->backend_flags & KK_SAMPLE_METADATA) return true;

   if (KK_EXPERIMENTAL(FDM_RATE) && sampler != NULL &&
       !tex->is_shadow &&
       (tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
        tex->op == nir_texop_txl || tex->op == nir_texop_txd ||
        tex->op == nir_texop_tg4) &&
       kk_sampler_deref_is_subsampled(
          b, nir_src_as_deref(nir_src_for_ssa(sampler)), ctx))
      kk_lower_subsampled_coord(b, tex,
                                nir_src_as_deref(nir_src_for_ssa(texture)),
                                image_plane_offset_B, ctx);
   else if (KK_EXPERIMENTAL(FDM_RATE) && !debug_get_bool_option("KK_IMPLICIT_NO_FETCH", false) &&
            (b->shader->info.internal ||
             !debug_get_bool_option("KK_IMPLICIT_NO_FETCH_APP", false)) &&
            (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
            (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
             tex->sampler_dim == GLSL_SAMPLER_DIM_MS)) {
      kk_lower_subsampled_coord(b, tex,
                                nir_src_as_deref(nir_src_for_ssa(texture)),
                                image_plane_offset_B, ctx);
   }

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      if (tex->op == nir_texop_txs) {
         nir_def *count = load_resource_deref_desc(b, 1, 32,
            nir_src_as_deref(nir_src_for_ssa(texture)),
            offsetof(struct kk_storage_image_descriptor, texel_count), ctx);
         nir_def_replace(&tex->def, count);
         return true;
      }
      nir_def *metadata = load_resource_deref_desc(
         b, 2, 32, nir_src_as_deref(nir_src_for_ssa(texture)),
         offsetof(struct kk_storage_image_descriptor, texel_offset), ctx);
      int coord_src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (coord_src >= 0) {
         nir_def *coord = kk_texel_buffer_coord(b, tex->src[coord_src].src.ssa, metadata, true);
         nir_src_rewrite(&tex->src[coord_src].src, coord);
         if (tex->is_sparse) {
            nir_def *residency = load_resource_deref_desc(b, 4, 32,
               nir_src_as_deref(nir_src_for_ssa(texture)),
               sizeof(struct kk_storage_image_descriptor), ctx);
            nir_tex_instr_add_src(tex, nir_tex_src_backend1,
               nir_b2i32(b, kk_nir_sparse_buffer_resident(b, residency, coord)));
         }
      }
   }

   /* LOD bias is passed in the descriptor set, rather than embedded into
    * the sampler descriptor. There's no spot in the hardware descriptor,
    * plus this saves on precious sampler heap spots.
    */


   if (tex->op == nir_texop_image_min_lod_agx) {
      assert(tex->dest_type == nir_type_float16 ||
             tex->dest_type == nir_type_uint16);

      unsigned offs =
         tex->dest_type == nir_type_float16
            ? offsetof(struct kk_sampled_image_descriptor, image_min_lod_fp16)
            : offsetof(struct kk_sampled_image_descriptor,
                       image_min_lod_uint16);

      nir_def *min = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
         image_plane_offset_B + offs, ctx);
      if (tex->dest_type == nir_type_uint16)
         min = nir_iand_imm(b, min, KK_IMAGE_LOD_VALUE_MASK);

      nir_def_replace(&tex->def, min);
      return true;
   }

   if (tex->op == nir_texop_has_custom_border_color_agx) {
      unsigned offs = offsetof(struct kk_sampled_image_descriptor,
                               clamp_0_sampler_index_or_negative);

      nir_def *res = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, nir_ige_imm(b, res, 0));
      return true;
   }

   if (tex->op == nir_texop_custom_border_color_agx) {
      unsigned offs = offsetof(struct kk_sampled_image_descriptor, border);

      nir_def *border = load_resource_deref_desc(
         b, 4, 32, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_alu_type T = nir_alu_type_get_base_type(tex->dest_type);
      border = nir_convert_to_bit_size(b, border, T, tex->def.bit_size);

      nir_def_replace(&tex->def, border);
      return true;
   }

   nir_def *standard_resource_address = NULL;
   {
      unsigned offs = (cube_face)
         ? offsetof(struct kk_sampled_image_descriptor, aux_resource_id)
         : offsetof(struct kk_sampled_image_descriptor, image_gpu_resource_id);

      nir_def *resource_addr = load_resource_addr(
         b, 1, 64, nir_src_as_deref(nir_src_for_ssa(texture)),
         image_id_offset_B + offs, ctx);
      resource_addr = kk_alias_sampled_address(b, tex,
         nir_src_as_deref(nir_src_for_ssa(texture)), resource_addr,
         image_plane_offset_B, offs, ctx);

      if (tex->is_sparse && tex->op == nir_texop_txf &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_MS) {
         nir_def *query = load_resource_deref_desc(b, 1, 64,
            nir_src_as_deref(nir_src_for_ssa(texture)),
            plane_offset_B + offsetof(struct kk_sampled_image_descriptor, aux_word), ctx);
         int lod_source = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         nir_def *lod = lod_source >= 0 ? tex->src[lod_source].src.ssa : nir_imm_int(b, 0);
         resource_addr = kk_nir_sparse_view_address(b, resource_addr, query, &lod, false,
            tex->is_array && (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
                              tex->sampler_dim == GLSL_SAMPLER_DIM_2D));
         if (lod_source >= 0) nir_src_rewrite(&tex->src[lod_source].src, lod);
         else nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
      }
      if (ctx->writable_msaa && kk_lower_msaa_fetch(b, tex, texture, ctx))
         return true;

      nir_def *handle = NULL;
      if (tex->is_shadow) {
         handle = nir_load_depth_texture_kk(b, 1, 64, resource_addr,
                                            .image_dim = tex->sampler_dim,
                                            .image_array = tex->is_array);
      } else {
         handle = nir_load_texture_handle_kk(
            b, 1, 64, resource_addr, .dest_type = tex->dest_type,
            .image_dim = tex->sampler_dim, .image_array = tex->is_array);
      }
      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
      standard_resource_address = resource_addr;
   }

   if (kk_standard_3d_lower_fetch(b, tex, texture, plane_offset_B, standard_resource_address, ctx)) return true;
   if (kk_standard_2d_lower_fetch(b, tex, texture, plane_offset_B, standard_resource_address, ctx)) return true;

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF && tex->op == nir_texop_txf &&
       (tex->is_sparse || (nir_def_components_read(&tex->def) & ~1u))) {
      nir_def *metadata = load_resource_deref_desc(
         b, 2, 32, nir_src_as_deref(nir_src_for_ssa(texture)),
         offsetof(struct kk_storage_image_descriptor, texel_offset), ctx);
      nir_def *rgb32 = nir_ine_imm(b, nir_iand_imm(b, nir_channel(b, metadata, 0),
                                                 KK_TEXEL_BUFFER_RGB32), 0);
      b->cursor = nir_after_instr(&tex->instr);
      /* Keep the original definition out of the fixup's uses: replacement
       * spans new control-flow blocks, not one instruction list. */
      nir_tex_instr *first = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      nir_builder_instr_insert(b, &first->instr);
      nir_def *base = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;
      nir_def *valid = nir_ine_imm(b, base, -1);
      nir_push_if(b, rgb32);
      nir_def *rgb[5] = {nir_channel(b, &first->def, 0)};
      if (tex->is_sparse) rgb[4] = nir_channel(b, &first->def, 4);
      unsigned components = nir_def_components_read(&tex->def);
      for (unsigned c = 1; c < 3; ++c) {
         if (!tex->is_sparse && !(components & BITFIELD_BIT(c))) {
            rgb[c] = nir_undef(b, 1, tex->def.bit_size);
            continue;
         }
         nir_tex_instr *component = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
         int coord_src = nir_tex_instr_src_index(component, nir_tex_src_coord);
         nir_def *component_coord = nir_bcsel(b, valid, nir_iadd_imm(b, base, c), base);
         nir_builder_instr_insert(b, &component->instr);
         nir_src_rewrite(&component->src[coord_src].src, component_coord);
         rgb[c] = nir_channel(b, &component->def, 0);
         if (tex->is_sparse) rgb[4] = nir_ior(b, rgb[4], nir_channel(b, &component->def, 4));
      }
      nir_def *one = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float
                       ? nir_imm_floatN_t(b, 1.0, tex->def.bit_size)
                       : nir_imm_intN_t(b, 1, tex->def.bit_size);
      rgb[3] = nir_bcsel(b, valid, one, nir_imm_intN_t(b, 0, tex->def.bit_size));
      nir_def *assembled = nir_vec(b, rgb, tex->def.num_components);
      nir_pop_if(b, NULL);
      nir_def *result = nir_if_phi(b, assembled, &first->def);
      nir_def_replace(&tex->def, result);
   }

   /* Queries and integer fetches may retain a sampler dereference from a
    * cloned sample, but do not consume a native sampler object. */
   if (sampler != NULL && nir_tex_instr_need_sampler(tex)) {
      unsigned offs =
         offsetof(struct kk_sampled_image_descriptor, sampler_index);

      bool clamp_to_0 = tex->backend_flags & KK_TEXTURE_FLAG_CLAMP_TO_0;
      if (clamp_to_0)
         offs = offsetof(struct kk_sampled_image_descriptor,
                         clamp_0_sampler_index_or_negative);

      nir_deref_instr *sampler_deref =
         nir_src_as_deref(nir_src_for_ssa(sampler));
      nir_def *index;
      if (sampler_deref->deref_type == nir_deref_type_cast) {
         offs = clamp_to_0 ? offsetof(struct kk_sampled_image_descriptor, aux_word)
                          : offsetof(struct kk_sampled_image_descriptor, aux_resource_id);
         index = load_resource_addr(b, 1, 64, sampler_deref,
                                    plane_offset_B + offs, ctx);
      } else {
         index = load_resource_deref_desc(b, 1, 16, sampler_deref,
                                          plane_offset_B + offs, ctx);
      }

      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle,
                            nir_load_sampler_handle_kk(b, index));
   }



   return true;
}

static bool
try_lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), ctx);
   case nir_instr_type_intrinsic:
      return try_lower_intrin(b, nir_instr_as_intrinsic(instr), ctx);
   default:
      return false;
   }
}

static bool
lower_ssbo_resource_index(nir_builder *b, nir_intrinsic_instr *intrin,
                          const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   nir_def *index = intrin->src[0].ssa;

   const struct kk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   nir_def *binding_addr;
   uint8_t binding_stride;
   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      nir_def *set_addr = load_descriptor_set_addr(b, set, ctx);
      binding_addr = nir_iadd_imm(b, set_addr, binding_layout->offset);
      binding_stride = binding_layout->stride;
      break;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      nir_def *root_desc_addr = load_root(b, 1, 64,
         nir_imm_int(b, kk_root_descriptor_offset(dynamic_buffers)), 8);

      nir_def *dynamic_buffer_start =
         nir_iadd_imm(b, load_dynamic_buffer_start(b, set, ctx),
                      binding_layout->dynamic_buffer_index);

      nir_def *dynamic_binding_offset =
         nir_imul_imm(b, dynamic_buffer_start, sizeof(struct kk_buffer_address));

      binding_addr =
         nir_iadd(b, root_desc_addr, nir_u2u64(b, dynamic_binding_offset));
      binding_stride = sizeof(struct kk_buffer_address);
      break;
   }

   default:
      UNREACHABLE("Not an SSBO descriptor");
   }

   /* Tuck the stride in the top 8 bits of the binding address */
   binding_addr = nir_ior_imm(b, binding_addr, (uint64_t)binding_stride << 56);

   const uint32_t binding_size = binding_layout->array_size * binding_stride;
   nir_def *offset_in_binding = nir_imul_imm(b, index, binding_stride);

   nir_def *addr = nir_vec4(b, nir_unpack_64_2x32_split_x(b, binding_addr),
                            nir_unpack_64_2x32_split_y(b, binding_addr),
                            nir_imm_int(b, binding_size), offset_in_binding);

   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_ssbo_resource_reindex(nir_builder *b, nir_intrinsic_instr *intrin,
                            const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;
   nir_def *index = intrin->src[1].ssa;

   nir_def *addr_high32 = nir_channel(b, addr, 1);
   nir_def *stride = nir_ushr_imm(b, addr_high32, 24);
   nir_def *offset = nir_imul(b, index, stride);

   addr = nir_build_addr_iadd(b, addr, ctx->ssbo_addr_format, nir_var_mem_ssbo,
                              offset);
   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_load_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                           const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;

   nir_def *desc;
   switch (ctx->ssbo_addr_format) {
   case nir_address_format_64bit_global_32bit_offset: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(b, 3, 32, base, offset,
                                             .align_mul = 16, .align_offset = 0,
                                             .access = ACCESS_CAN_SPECULATE);
      break;
   }

   case nir_address_format_64bit_bounded_global: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *size = nir_channel(b, addr, 2);
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_bounded(
         b, 3, 32, base, offset, size, .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE);
      break;
   }

   default:
      UNREACHABLE("Unknown address mode");
   }

   /* The stored fourth word is a residency index, never a byte offset. */
   desc = nir_pad_vector_imm_int(b, desc, 0, 4);
   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

#include "kk_sparse_buffer_nir.h"

/* Chosen once for participating layouts/Heap shaders. The ordinary visitor
 * and its native handlers perform no raw-mode checks or format dispatch. */
static bool
try_lower_raw_descriptors_instr(nir_builder *b, nir_instr *instr, void *data)
{
   const struct lower_descriptors_ctx *ctx = data;
   b->cursor = nir_before_instr(instr);
   if (instr->type == nir_instr_type_tex) {
      if (kk_lower_raw_tex(b, nir_instr_as_tex(instr), ctx))
         return true;
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_image_deref_load:
      case nir_intrinsic_image_deref_sparse_load:
      case nir_intrinsic_image_deref_store:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_deref_atomic_swap:
         if (kk_lower_raw_image(b, intr, ctx))
            return true;
         break;
      default: break;
      }
   }
   return try_lower_descriptors_instr(b, instr, data);
}

static bool
lower_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      return lower_ssbo_resource_index(b, intr, ctx);
   case nir_intrinsic_vulkan_resource_reindex:
      return lower_ssbo_resource_reindex(b, intr, ctx);
   case nir_intrinsic_load_vulkan_descriptor:
      return lower_load_ssbo_descriptor(b, intr, ctx);
   default:
      return false;
   }
}

static struct lower_descriptors_ctx
kk_descriptor_context(const struct vk_pipeline_robustness_state *rs,
                      uint32_t set_layout_count,
                      struct vk_descriptor_set_layout *const *set_layouts)
{
   struct lower_descriptors_ctx ctx = {
      .clamp_desc_array_bounds =
         rs->storage_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED ||
         rs->uniform_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED ||
         rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED,
      .robust_msaa_defaults = rs->images ==
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
      .ssbo_addr_format = kk_buffer_addr_format(rs->storage_buffers),
      .ubo_addr_format = kk_buffer_addr_format(rs->uniform_buffers),
   };

   assert(set_layout_count <= KK_MAX_SETS);
   for (uint32_t s = 0; s < set_layout_count; s++) {
      if (set_layouts[s] != NULL)
         ctx.set_layouts[s] = vk_to_kk_descriptor_set_layout(set_layouts[s]);
   }

   return ctx;
}

#include "kk_layered_bc_nir.h"

bool
kk_nir_prepare_layered_bc_cubes(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool descriptor_heap)
{
   if (!kk_layered_bc_descriptors_possible(nir, descriptor_heap, true))
      return false;
   struct lower_descriptors_ctx ctx = kk_descriptor_context(rs, set_layout_count, set_layouts);
   return nir_shader_tex_pass(nir, kk_layered_bc_cube, nir_metadata_none, &ctx);
}

bool
kk_nir_prepare_layered_bc(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool descriptor_heap)
{
   if (!kk_layered_bc_descriptors_possible(nir, descriptor_heap, false))
      return false;
   struct lower_descriptors_ctx ctx = kk_descriptor_context(rs, set_layout_count, set_layouts);
   return nir_shader_instructions_pass(nir, kk_layered_bc_instruction,
                                       nir_metadata_none, &ctx);
}

bool
kk_nir_lower_descriptors_for_binding_model(nir_shader *nir, kk_feature_key features,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool raw_texel)
{
   struct lower_descriptors_ctx ctx = kk_descriptor_context(rs, set_layout_count, set_layouts);
   ctx.raw_texel = raw_texel;
   ctx.standard_3d = features & BITFIELD_BIT(KK_FEAT_STANDARD_3D);
   ctx.standard_2d = features & BITFIELD_BIT(KK_FEAT_STANDARD_2D);
   ctx.image_array_alias = features & BITFIELD_BIT(KK_FEAT_IMAGE_ARRAY_ALIAS);
   ctx.sparse_image_query = features & BITFIELD_BIT(KK_FEAT_SPARSE_IMAGE_QUERY);
   ctx.array_storage_alias = ctx.image_array_alias ||
      (features & BITFIELD_BIT(KK_FEAT_LAYERED_BLOCK_VIEWS));
   ctx.writable_msaa = features & BITFIELD_BIT(KK_FEAT_WRITABLE_MSAA);

   /* First lower everything but complex SSBOs, then lower complex SSBOs.
    *
    * TODO: See if we can unify this, not sure if the fast path matters on
    * Apple. This is inherited from NVK.
    */
   bool pass_lower_descriptors = nir_shader_instructions_pass(
      nir, ctx.raw_texel ? try_lower_raw_descriptors_instr : try_lower_descriptors_instr,
      nir_metadata_none, &ctx);

   bool pass_lower_ssbo = nir_shader_intrinsics_pass(
      nir, lower_ssbo_descriptor, nir_metadata_control_flow, &ctx);

   return pass_lower_descriptors || pass_lower_ssbo;
}

bool
kk_nir_lower_descriptors(nir_shader *nir, kk_feature_key features,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts)
{
   return kk_nir_lower_descriptors_for_binding_model(nir, features, rs,
      set_layout_count, set_layouts, false);
}

#include "kk_descriptor_heap_nir.h"

struct lower_poly_state {
   bool is_compute;
   bool statistics;
};

static bool
lower_poly(struct nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const struct lower_poly_state *state = data;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_vs_outputs_poly:
      return lower_sysval_to_per_draw(b, intrin, vertex_outputs);
   case nir_intrinsic_load_vertex_param_buffer_poly:
      return lower_sysval_to_per_draw(b, intrin, vertex_params);
   case nir_intrinsic_ro_to_rw_poly:
      nir_def_replace(&intrin->def, intrin->src[0].ssa);
      return true;
   case nir_intrinsic_load_stat_query_address_poly: {
      b->cursor = nir_before_instr(&intrin->instr);
      if (!state->statistics) {
         nir_def_replace(&intrin->def, nir_imm_int64(b, 0));
         return true;
      }
      unsigned index = nir_intrinsic_base(intrin) - KK_GEOMETRY_STAT_FIRST;
      assert(index < KK_GEOMETRY_STAT_COUNT);
      unsigned offset = kk_per_draw_offset(geometry_statistics) +
                        index * sizeof(uint64_t);
      nir_def *zero = nir_imm_int64(b, 0);
      nir_push_if(b, nir_load_pipeline_statistics_enabled_kk(b));
      nir_def *address = load_per_draw(b, 1, 64, nir_imm_int(b, offset), 8);
      nir_pop_if(b, NULL);
      nir_def_replace(&intrin->def, nir_if_phi(b, address, zero));
      /* Other intrinsics in this mandatory pass keep their original CFG. */
      nir_progress(true, b->impl, nir_metadata_none);
      return true;
   }
   case nir_intrinsic_load_tess_param_buffer_poly:
      return lower_sysval_to_per_draw(b, intrin, tess_params);
   case nir_intrinsic_load_geometry_param_buffer_poly:
      return lower_sysval_to_per_draw(b, intrin, geometry_params);
   case nir_intrinsic_load_rasterization_stream:
      return lower_sysval_to_per_draw(b, intrin, rasterization_stream);
   case nir_intrinsic_load_provoking_last:
      return lower_sysval_to_per_draw(b, intrin, provoking_last);
   case nir_intrinsic_load_index_size_poly:
      return lower_sysval_to_per_draw(b, intrin, index_size);
   case nir_intrinsic_load_first_vertex:
      /* Lower only compute shaders */
      if (state->is_compute) {
         uint32_t root_table_offset = kk_per_draw_offset(base_vertex_addr);
         b->cursor = nir_instr_remove(&intrin->instr);
         assert((root_table_offset & 3) == 0 && "aligned");

         nir_def *addr = load_per_draw(b, intrin->def.num_components, 64u,
                                       nir_imm_int(b, root_table_offset), 4);

         nir_def *val = nir_load_global(b, 1u, intrin->def.bit_size, addr);

         nir_def_rewrite_uses(&intrin->def, val);
         return true;
      }
      return false;
   case nir_intrinsic_load_base_instance:
      /* Lower only compute shaders */
      if (state->is_compute) {
         uint32_t root_table_offset = kk_per_draw_offset(base_instance_addr);
         b->cursor = nir_instr_remove(&intrin->instr);
         assert((root_table_offset & 3) == 0 && "aligned");

         nir_def *addr = load_per_draw(b, intrin->def.num_components, 64u,
                                       nir_imm_int(b, root_table_offset), 4);

         nir_def *val = nir_load_global(b, 1u, intrin->def.bit_size, addr);

         nir_def_rewrite_uses(&intrin->def, val);
         return true;
      }
      return false;
   default:
      return false;
   }
}

bool
kk_nir_lower_poly(struct nir_shader *nir, bool statistics)
{
   struct lower_poly_state state = {
      .is_compute = nir->info.stage == MESA_SHADER_COMPUTE,
      .statistics = statistics,
   };
   return nir_shader_intrinsics_pass(nir, lower_poly, nir_metadata_control_flow,
                                     &state);
}

static bool
kk_barrier_is_device_global(mesa_scope scope, nir_variable_mode mode)
{
   if (scope != SCOPE_DEVICE && scope != SCOPE_QUEUE_FAMILY)
      return false;

   return mode & (nir_var_mem_global | nir_var_mem_ssbo);
}

/* Iterates over the shader to find memory barriers that target device or queue
 * families to add a "conditional" extra barrier with a load as conditional to
 * work around the issues in memory_model for M3+. The iteration is done in a
 * reverse order to iterate once since we break and insert new blocks. */
bool
kk_nir_add_device_barrier_workaround(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block_reverse_safe(block, impl) {
         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

            if (intrin->intrinsic != nir_intrinsic_barrier)
               continue;

            mesa_scope scope = nir_intrinsic_memory_scope(intrin);
            nir_variable_mode mode = nir_intrinsic_memory_modes(intrin);
            if (!kk_barrier_is_device_global(scope, mode))
               continue;

            b.cursor = nir_after_instr(instr);

            /* The inserted load before the new barrier must not be constant */
            nir_def *root = nir_load_buffer_ptr_kk(&b, 1, 64, .binding = KK_ARGUMENT_ROOT);
            nir_def *addr = nir_iadd_imm(
               &b, root, kk_root_descriptor_offset(device_barrier_zero));
            nir_def *zero =
               nir_build_load_global(&b, 1, 32, addr, .align_mul = 4);

            nir_push_if(&b, nir_ine_imm(&b, zero, 0));
            nir_barrier(&b, .execution_scope = SCOPE_NONE,
                        .memory_scope = scope, .memory_modes = mode,
                        .memory_semantics = NIR_MEMORY_ACQ_REL);
            nir_pop_if(&b, NULL);

            impl_progress = true;
         }
      }

      progress |= impl_progress;
      nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}
