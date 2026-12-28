/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "nir_to_msl.h"
#include "msl_private.h"
#include "nir.h"
#include "nir_builder.h"

static const char *
get_stage_string(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return "vertex";
   case MESA_SHADER_FRAGMENT:
      return "fragment";
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_TESS_CTRL:
      return "kernel";
   default:
      assert(0);
      return "";
   }
}

static const char *
get_entrypoint_name(nir_shader *shader)
{
   return nir_shader_get_entrypoint(shader)->function->name;
}

struct msl_parameter { const char *declaration, *argument, *semantic; };
static const struct msl_parameter sysval_table[SYSTEM_VALUE_MAX] = {
   [SYSTEM_VALUE_SUBGROUP_SIZE] = {"uint gl_SubGroupSize", "gl_SubGroupSize", "threads_per_simdgroup"},
   [SYSTEM_VALUE_SUBGROUP_INVOCATION] = {"uint gl_SubGroupInvocation", "gl_SubGroupInvocation", "thread_index_in_simdgroup"},
   [SYSTEM_VALUE_NUM_SUBGROUPS] = {"uint gl_NumSubGroups", "gl_NumSubGroups", "simdgroups_per_threadgroup"},
   [SYSTEM_VALUE_SUBGROUP_ID] = {"uint gl_SubGroupID", "gl_SubGroupID", "simdgroup_index_in_threadgroup"},
   [SYSTEM_VALUE_WORKGROUP_ID] = {"uint3 gl_WorkGroupID", "gl_WorkGroupID", "threadgroup_position_in_grid"},
   [SYSTEM_VALUE_LOCAL_INVOCATION_ID] = {"uint3 gl_LocalInvocationID", "gl_LocalInvocationID", "thread_position_in_threadgroup"},
   [SYSTEM_VALUE_GLOBAL_INVOCATION_ID] = {"uint3 gl_GlobalInvocationID", "gl_GlobalInvocationID", "thread_position_in_grid"},
   [SYSTEM_VALUE_NUM_WORKGROUPS] = {"uint3 gl_NumWorkGroups", "gl_NumWorkGroups", "threadgroups_per_grid"},
   [SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] = {"uint gl_LocalInvocationIndex", "gl_LocalInvocationIndex", "thread_index_in_threadgroup"},
   [SYSTEM_VALUE_VERTEX_ID] = {"uint gl_VertexID", "gl_VertexID", "vertex_id"},
   [SYSTEM_VALUE_INSTANCE_ID] = {"uint gl_InstanceID", "gl_InstanceID", "instance_id"},
   [SYSTEM_VALUE_BASE_INSTANCE] = {"uint gl_BaseInstance", "gl_BaseInstance", "base_instance"},
   [SYSTEM_VALUE_FRAG_COORD] = {"float4 gl_FragCoord", "gl_FragCoord", "position"},
   [SYSTEM_VALUE_POINT_COORD] = {"float2 gl_PointCoord", "gl_PointCoord", "point_coord"},
   [SYSTEM_VALUE_FRONT_FACE] = {"bool gl_FrontFacing", "gl_FrontFacing", "front_facing"},
   [SYSTEM_VALUE_LAYER_ID] = {"uint gl_Layer", "gl_Layer", "render_target_array_index"},
   [SYSTEM_VALUE_SAMPLE_ID] = {"uint gl_SampleID", "gl_SampleID", "sample_id"},
   [SYSTEM_VALUE_SAMPLE_MASK_IN] = {"uint gl_SampleMask", "gl_SampleMask", "sample_mask"},
   [SYSTEM_VALUE_PRIMITIVE_ID] = {"uint gl_PrimitiveID", "gl_PrimitiveID", "primitive_id"},
   [SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD] = {"float3 gl_BaryCoord", "gl_BaryCoord", "barycentric_coord, center_perspective"},
   [SYSTEM_VALUE_BARYCENTRIC_LINEAR_COORD] = {"float3 gl_BaryCoordNoPersp", "gl_BaryCoordNoPersp", "barycentric_coord, center_no_perspective"},
   [SYSTEM_VALUE_AMPLIFICATION_ID_KK] = {"uint mtl_AmplificationID", "mtl_AmplificationID", "amplification_id"},
   [SYSTEM_VALUE_FIRST_VERTEX] = {"uint gl_FirstVertex", "gl_FirstVertex", "base_vertex"},
};

enum msl_parameter_mode {
   MSL_PARAMETER_ENTRY, MSL_PARAMETER_BODY, MSL_PARAMETER_ARGUMENT,
};

static void
emit_parameter(struct nir_to_msl_ctx *ctx, const char *declaration,
   const char *argument, const char *semantic, enum msl_parameter_mode mode,
   bool comma)
{
   if (mode == MSL_PARAMETER_ARGUMENT) {
      P_IND(ctx, "%s", argument);
   } else {
      P_IND(ctx, "%s", declaration);
      if (mode == MSL_PARAMETER_ENTRY && semantic)
         P(ctx, " [[%s]]", semantic);
   }
   P(ctx, comma ? ",\n" : "\n");
}

static void
emit_buffer_parameter(struct nir_to_msl_ctx *ctx, const char *declaration,
   const char *argument, uint32_t binding, enum msl_parameter_mode mode, bool comma)
{
   char semantic[32];
   snprintf(semantic, sizeof(semantic), "buffer(%u)", binding);
   emit_parameter(ctx, declaration, argument, semantic, mode, comma);
}

static void
emit_sysvals(struct nir_to_msl_ctx *ctx, nir_shader *shader,
             enum msl_parameter_mode mode)
{
   BITSET_DECLARE(values, SYSTEM_VALUE_MAX);
   memcpy(values, shader->info.system_values_read, sizeof(values));
   if (ctx->raster_vertex_fetch)
      memset(values, 0, sizeof(values));
   if (ctx->raster_vertex_inputs &&
       (ctx->raster_vertex_fetch || mode == MSL_PARAMETER_ENTRY)) {
      BITSET_SET(values, SYSTEM_VALUE_VERTEX_ID);
      BITSET_SET(values, SYSTEM_VALUE_INSTANCE_ID);
      BITSET_SET(values, SYSTEM_VALUE_BASE_INSTANCE);
   }
   unsigned i;
   BITSET_FOREACH_SET(i, values, SYSTEM_VALUE_MAX) {
      if (shader->info.stage == MESA_SHADER_VERTEX &&
          (i == SYSTEM_VALUE_SUBGROUP_SIZE || i == SYSTEM_VALUE_SUBGROUP_INVOCATION))
         continue;
      if (ctx->tile_function &&
          (i == SYSTEM_VALUE_FRAG_COORD || i == SYSTEM_VALUE_LAYER_ID))
         continue;
      const struct msl_parameter *parameter = &sysval_table[i];
      assert(parameter->declaration);
      const char *semantic = parameter->semantic;
      if (shader->info.stage == MESA_SHADER_FRAGMENT &&
          shader->info.fs.post_depth_coverage && i == SYSTEM_VALUE_SAMPLE_MASK_IN)
         semantic = "sample_mask, post_depth_coverage";
      emit_parameter(ctx, parameter->declaration, parameter->argument, semantic, mode, true);
   }
}

#include "msl_interlock_guard.h"

static void
emit_inputs(struct nir_to_msl_ctx *ctx, nir_shader *shader,
            enum msl_parameter_mode mode)
{
   /* KK_WORKAROUND_19: only compute kernels take the threadgroup argument. */
   if (shader->info.stage == MESA_SHADER_COMPUTE &&
       !(ctx->disabled_workarounds & BITFIELD64_BIT(19)))
      emit_parameter(ctx, "threadgroup uint32_t *kk_wa19_tg", "kk_wa19_tg",
                     "threadgroup(0)", mode, true);
   if (ctx->tile_function) {
      P_IND(ctx, "imageblock<KKTileBlock, imageblock_layout_implicit> kk_ib,\n");
      P_IND(ctx, "ushort2 kk_lid [[thread_position_in_threadgroup]],\n");
      P_IND(ctx, "uint2 kk_gid [[thread_position_in_grid]],\n");
      P_IND(ctx, "uint kk_layer [[render_target_array_index]],\n");
   } else if (shader->info.stage == MESA_SHADER_FRAGMENT)
      emit_parameter(ctx, "FragmentIn in", "in", "stage_in", mode, true);
   if (ctx->raster_vertex_inputs && !ctx->raster_vertex_fetch &&
       mode != MSL_PARAMETER_ENTRY)
      emit_parameter(ctx, "VertexIn in", "in", NULL, mode, true);
   if (mode == MSL_PARAMETER_ENTRY)
      msl_interlock_inputs(ctx);
   if (ctx->uses_poly_layer_selector)
      emit_buffer_parameter(ctx, "constant uint2 *poly_layer_selector", "poly_layer_selector",
         KK_ARGUMENT_POLY_LAYER_REPLAY, mode, true);
   emit_buffer_parameter(ctx, "constant Buffer &buf0", "buf0", KK_ARGUMENT_ROOT, mode, true);
   emit_buffer_parameter(ctx, "constant SamplerTable &sampler_table", "sampler_table",
      KK_ARGUMENT_SAMPLERS, mode, ctx->uses_per_draw_data);
   if (ctx->uses_per_draw_data)
      emit_buffer_parameter(ctx, "constant Buffer &per_draw", "per_draw", KK_ARGUMENT_PER_DRAW, mode, false);
}

static void
emit_vertex_fetch_parameters(struct nir_to_msl_ctx *ctx, nir_shader *shader,
                             enum msl_parameter_mode mode)
{
   /* Fetch code has a fixed root/sampler/sysval ABI. Body-only replay and
    * per-draw arguments must not leak into this independent helper. */
   struct nir_to_msl_ctx fetch = {
      .text = ctx->text,
      .shader = shader,
      .indentlevel = ctx->indentlevel + 1,
      .raster_vertex_inputs = ctx->raster_vertex_inputs,
      .raster_vertex_fetch = true,
   };
   emit_sysvals(&fetch, shader, mode);
   emit_inputs(&fetch, shader, mode);
}

static const char *
output_type(struct nir_to_msl_ctx *ctx, bool entry)
{
   nir_shader *shader = ctx->shader;
   if (entry && ctx->raster_vertex_topology_wrapper)
      return "VertexRasterOut";
   if (ctx->raster_vertex_fetch)
      return "VertexIn";
   if (ctx->tile_function)
      return "void";
   switch (shader->info.stage) {
   case MESA_SHADER_VERTEX:
      return "VertexOut";
   case MESA_SHADER_FRAGMENT:
      return "FragmentOut";
   default:
      return "void";
   }
}

static void
emit_local_vars(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   if (shader->info.shared_size) {
      P_IND(ctx, "threadgroup char shared_data[%d];\n",
            shader->info.shared_size);
   }
   if (shader->scratch_size) {
      /* KK_WORKAROUND_1 */
      if (ctx->disabled_workarounds & BITFIELD64_BIT(1)) {
         P_IND(ctx, "uchar scratch[%d];\n", shader->scratch_size);
      } else {
         P_IND(ctx, "uchar scratch[%d] = {0};\n", shader->scratch_size);
      }
   }
}

static bool
is_register(nir_def *def)
{
   return ((nir_def_is_intrinsic(def)) &&
           (nir_def_as_intrinsic(def)->intrinsic == nir_intrinsic_load_reg));
}

static void
writemask_to_msl(struct nir_to_msl_ctx *ctx, unsigned write_mask,
                 unsigned num_components)
{
   if (num_components != util_bitcount(write_mask)) {
      P(ctx, ".");
      for (unsigned i = 0; i < num_components; i++)
         if ((write_mask >> i) & 1)
            P(ctx, "%c", "xyzw"[i]);
   }
}

/* Generated helpers use scalar/vector arguments and one thread-local
 * return pointer. Function temporaries are addressed as locals or elements of
 * local arrays. Application function/deref lowering remains unchanged. */
static void src_to_msl(struct nir_to_msl_ctx *ctx, nir_src *src);

static void
msl_helper_deref(struct nir_to_msl_ctx *ctx, nir_deref_instr *deref)
{
   switch (deref->deref_type) {
   case nir_deref_type_var:
      assert(deref->var->data.mode == nir_var_function_temp);
      P(ctx, "(&local%u)", deref->var->index);
      break;
   case nir_deref_type_array:
      P(ctx, "(&(*");
      msl_helper_deref(ctx, nir_deref_instr_parent(deref));
      P(ctx, ")[");
      src_to_msl(ctx, &deref->arr.index);
      P(ctx, "])");
      break;
   case nir_deref_type_cast: {
      nir_intrinsic_instr *param = nir_src_as_intrinsic(deref->parent);
      if (param && param->intrinsic == nir_intrinsic_load_param) {
         P(ctx, "p%u", nir_intrinsic_param_idx(param));
         break;
      }
      FALLTHROUGH;
   }
   default:
      msl_fail(ctx, "function temporary access without an MSL address");
      P(ctx, "(&kk_unsupported)");
      break;
   }
}

/* buf0 is a parameter of the entry function only. Workarounds that test its
 * address apply there; retained helper functions emit the plain operation. */
static bool
msl_has_buf0(const struct nir_to_msl_ctx *ctx)
{
   return !ctx->current_function || ctx->current_function->is_entrypoint;
}

/* KK_WORKAROUND_14 condition: the guarded value is replaced by 1 when the
 * root buffer address is null. The address is never null at run time, but
 * the compiler cannot prove that, so it cannot fold through the guarded
 * value. Vector results select per component. */
static void
msl_print_nobuf0(struct nir_to_msl_ctx *ctx, unsigned num_components)
{
   ctx->buf0_guard_used = true;
   if (num_components > 1)
      P(ctx, "bool%u(kk_nobuf0)", num_components)
   else
      P(ctx, "kk_nobuf0")
}

/* Bit-preserving storage for function temporaries: numeric scalars and
 * vectors use unsigned words of their width, booleans stay bool, and arrays
 * keep their dimensions. Struct temporaries are split before emission. */
static const char *
msl_local_storage_type(const struct glsl_type *type)
{
   const struct glsl_type *element = glsl_without_array(type);
   if (!glsl_type_is_vector_or_scalar(element))
      return NULL;
   unsigned bit_size = glsl_get_bit_size(element);
   unsigned components = glsl_get_vector_elements(element);
   if ((bit_size != 1 && bit_size != 8 && bit_size != 16 && bit_size != 32 &&
        bit_size != 64) || components < 1 || components > 4)
      return NULL;
   return msl_uint_type(bit_size, components);
}

static void
msl_local_declaration(struct nir_to_msl_ctx *ctx, const nir_variable *var)
{
   const char *storage = msl_local_storage_type(var->type);
   if (!storage) {
      msl_fail(ctx, "function temporary without an MSL storage type");
      storage = "uint";
   }
   P_IND(ctx, "%s local%u", storage, var->index);
   for (const struct glsl_type *type = var->type; glsl_type_is_array(type);
        type = glsl_get_array_element(type)) {
      if (!glsl_get_length(type))
         msl_fail(ctx, "function temporary array without a length");
      P(ctx, "[%u]", MAX2(glsl_get_length(type), 1u));
   }
   P(ctx, ";\n");
}

static void
src_to_msl(struct nir_to_msl_ctx *ctx, nir_src *src)
{
   if (nir_src_is_deref(*src)) {
      msl_helper_deref(ctx, nir_src_as_deref(*src));
      return;
   }
   /* Pointer types cannot use as_type casting */
   const char *bitcast = msl_bitcast_for_src(ctx->types, src);
   if (nir_src_is_const(*src)) {
      msl_src_as_const(ctx, src);
      return;
   }
   if (nir_src_is_undef(*src)) {
      if (src->ssa->num_components == 1) {
         P(ctx, "00");
      } else {
         P(ctx, "%s(", msl_type_for_src(ctx->types, src));
         for (int i = 0; i < src->ssa->num_components; i++) {
            if (i)
               P(ctx, ", ");
            P(ctx, "00");
         }
         P(ctx, ")");
      }
      return;
   }

   if (bitcast)
      P(ctx, "as_type<%s>(", bitcast);
   if (is_register(src->ssa)) {
      nir_intrinsic_instr *instr = nir_def_as_intrinsic(src->ssa);
      const char *type = msl_type_for_def(ctx->types, src->ssa);
      if (src->ssa->bit_size != 1u &&
          type != msl_uint_type(src->ssa->bit_size, src->ssa->num_components)) {
         P(ctx, "as_type<%s>(r%d)", type, instr->src[0].ssa->index);
      } else if (src->ssa->bit_size != 1u) {
         /* Registers are declared with the unsigned type of their width. */
         P(ctx, "r%d", instr->src[0].ssa->index);
      } else {
         P(ctx, "%s(r%d)", msl_type_for_def(ctx->types, src->ssa),
           instr->src[0].ssa->index);
      }
   } else if (nir_src_is_const(*src)) {
      msl_src_as_const(ctx, src);
   } else {
      P(ctx, "t%d", src->ssa->index);
   }
   if (bitcast)
      P(ctx, ")");
}

static void
alu_src_to_msl(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr, int srcn)
{
   nir_alu_src *src = &instr->src[srcn];
   src_to_msl(ctx, &src->src);
   if (!nir_alu_has_trivial_src(instr, srcn) &&
       src->src.ssa->num_components > 1) {
      int num_components = nir_src_num_components(src->src);
      assert(num_components <= 4);

      P(ctx, ".");
      for (int i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
         if (!nir_alu_instr_channel_used(instr, srcn, i))
            continue;
         P(ctx, "%c", "xyzw"[src->swizzle[i]]);
      }
   }
}

static void
alu_funclike(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr, const char *name)
{
   const nir_op_info *info = &nir_op_infos[instr->op];
   P(ctx, "%s(", name);
   for (int i = 0; i < info->num_inputs; i++) {
      alu_src_to_msl(ctx, instr, i);
      if (i < info->num_inputs - 1)
         P(ctx, ", ");
   }
   P(ctx, ")");
}

static void
alu_funclike_precise(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr,
                     const char *name)
{
   /* Metal's precise:: functions are fp32 only */
   if (instr->def.bit_size == 32 && (nir_alu_instr_is_inf_preserve(instr) ||
                                     nir_alu_instr_is_nan_preserve(instr)))
      P(ctx, "precise::");

   alu_funclike(ctx, instr, name);
}

#define ALU_BINOP(op)                                                          \
   do {                                                                        \
      alu_src_to_msl(ctx, instr, 0);                                           \
      P(ctx, " %s ", op);                                                      \
      alu_src_to_msl(ctx, instr, 1);                                           \
   } while (0)

static bool
alu_has_const_src(const nir_alu_instr *instr, unsigned count)
{
   for (unsigned i = 0; i < count; i++)
      if (nir_src_is_const(instr->src[i].src))
         return true;
   return false;
}

static void
alu_fcmp_to_msl(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr,
                const char *op)
{
   /* KK_WORKAROUND_17 Follow up to KK_WORKAROUND_14 since the safe pragma is
    * not enough in macOS26 */
   if (!(ctx->disabled_workarounds & BITFIELD64_BIT(17))) {
      /* fneu is unordered (true on NaN), the others are ordered. */
      bool ordered = instr->op != nir_op_fneu;
      for (unsigned i = 0; i < 2; i++) {
         P(ctx, ordered ? "!isnan(" : "isnan(");
         alu_src_to_msl(ctx, instr, i);
         P(ctx, ordered ? ") && " : ") || ");
      }
   }
   ALU_BINOP(op);
}

static const char *alu_fp_math_mode_pragma(struct nir_to_msl_ctx *ctx,
                                           const nir_alu_instr *alu);

#include "kk_fp32_preserve.h"
#include "kk_integer_wrap.h"

#include "kk_mixed_float_dot.h"
#include "kk_float8.h"
#include "kk_float8_msl.h"

static void
alu_to_msl(struct nir_to_msl_ctx *ctx, nir_alu_instr *instr)
{
   if (kk_emit_float8_alu(ctx, instr)) return;
   switch (instr->op) {
   case nir_op_fadd_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_add");
      break;
   case nir_op_fsub_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_subtract");
      break;
   case nir_op_fmul_preserve_kk:
      alu_funclike(ctx, instr,
         nir_is_denorm_flush_to_zero(ctx->shader->info.float_controls_execution_mode, 32)
            ? "kk_ftz_mul" : "kk_dp_mul");
      break;
   case nir_op_ffma_preserve_kk:
      alu_funclike(ctx, instr,
         nir_is_denorm_flush_to_zero(ctx->shader->info.float_controls_execution_mode, 32)
            ? "kk_ftz_fma" : "kk_dp_fma");
      break;
   case nir_op_flrp_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_lrp");
      break;
   case nir_op_fdiv_preserve_kk:
      alu_funclike(ctx, instr,
         nir_is_denorm_flush_to_zero(ctx->shader->info.float_controls_execution_mode, 32)
            ? "kk_ftz_div" : "kk_dp_div");
      break;
   case nir_op_fsqrt_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_sqrt");
      break;
   case nir_op_frsq_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_rsqrt");
      break;
   case nir_op_fmin_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_min");
      break;
   case nir_op_fmax_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_max");
      break;
   case nir_op_fsat_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_sat");
      break;
   case nir_op_feq_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_eq");
      break;
   case nir_op_fneu_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_ne");
      break;
   case nir_op_flt_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_lt");
      break;
   case nir_op_fge_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_ge");
      break;
   case nir_op_ldexp_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_ldexp");
      break;
   case nir_op_ffloor_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_floor");
      break;
   case nir_op_fceil_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_ceil");
      break;
   case nir_op_fsign_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_sign");
      break;
   case nir_op_fsin_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_sin");
      break;
   case nir_op_flog2_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_log2");
      break;
   case nir_op_fexp2_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_exp2");
      break;
   case nir_op_fpow_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_pow");
      break;
   case nir_op_ffract_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_fract");
      break;
   case nir_op_frem_preserve_kk:
      alu_funclike(ctx, instr, "kk_dp_fmod");
      break;
   case nir_op_frcp_preserve_kk:
      P(ctx, "kk_dp_div(1.0f, ");
      alu_src_to_msl(ctx, instr, 0);
      P(ctx, ")");
      break;
   case nir_op_isign:
      alu_src_to_msl(ctx, instr, 0);
      P(ctx, " == 0 ? 0.0 : ((");
      alu_src_to_msl(ctx, instr, 0);
      P(ctx, " < 0) ? -1 : 1)");
      break;
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_ineg:
   case nir_op_imad:
   case nir_op_iadd3:
      kk_msl_integer_wrap(ctx, instr);
      break;
   case nir_op_fadd:
      ALU_BINOP("+");
      break;
   case nir_op_uadd_sat:
   case nir_op_iadd_sat:
      alu_funclike(ctx, instr, "addsat");
      break;
   case nir_op_fsub:
      ALU_BINOP("-");
      break;
   case nir_op_fmul:
      if (!(ctx->disabled_workarounds & BITFIELD64_BIT(14)) && msl_has_buf0(ctx) &&
          (nir_alu_instr_is_inf_preserve(instr) ||
           nir_alu_instr_is_nan_preserve(instr)) && alu_has_const_src(instr, 2)) {
         if (ctx->buf0_guard) {
            /* select() keeps the guard a single selection, without the
             * branch a conditional expression produces. */
            P(ctx, "select(");
            ALU_BINOP("*");
            P(ctx, ", %s(1), ", msl_type_for_def(ctx->types, &instr->def));
            msl_print_nobuf0(ctx, instr->def.num_components);
            P(ctx, ")");
            break;
         }
         P(ctx, "!&buf0.contents[0] ? 1 : ")
      }
      ALU_BINOP("*");
      break;
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_fdiv:
      ALU_BINOP("/");
      break;
   case nir_op_irem:
      ALU_BINOP("%");
      break;
   case nir_op_ishl:
      ALU_BINOP("<<");
      break;
   case nir_op_ishr:
   case nir_op_ushr:
      ALU_BINOP(">>");
      break;
   case nir_op_ige:
   case nir_op_uge:
      ALU_BINOP(">=");
      break;
   case nir_op_fge:
      alu_fcmp_to_msl(ctx, instr, ">=");
      break;
   case nir_op_ilt:
   case nir_op_ult:
      ALU_BINOP("<");
      break;
   case nir_op_flt:
      alu_fcmp_to_msl(ctx, instr, "<");
      break;
   case nir_op_iand:
      ALU_BINOP("&");
      break;
   case nir_op_ior:
      ALU_BINOP("|");
      break;
   case nir_op_ixor:
      ALU_BINOP("^");
      break;
   case nir_op_bitfield_insert:
      alu_funclike(ctx, instr, "insert_bits");
      break;
   case nir_op_ibitfield_extract:
   case nir_op_ubitfield_extract:
      alu_funclike(ctx, instr, "extract_bits");
      break;
   case nir_op_bitfield_reverse:
      alu_funclike(ctx, instr, "reverse_bits");
      break;
   case nir_op_bit_count:
      alu_funclike(ctx, instr, "popcount");
      break;
   case nir_op_uclz:
      alu_funclike(ctx, instr, "clz");
      break;
   case nir_op_ieq:
      ALU_BINOP("==");
      break;
   case nir_op_feq:
      /* "x == x" is a special case checking for non-NANs */
      if (nir_alu_srcs_equal(instr, instr, 0, 1)) {
         P(ctx, "!isnan(");
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ")");
      } else
         alu_fcmp_to_msl(ctx, instr, "==");
      break;
   case nir_op_ine:
      ALU_BINOP("!=");
      break;
   case nir_op_fneu:
      /* "x != x" is a special case checking for NANs */
      if (nir_alu_srcs_equal(instr, instr, 0, 1)) {
         P(ctx, "isnan(");
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ")");
      } else
         alu_fcmp_to_msl(ctx, instr, "!=");
      break;
   case nir_op_umax:
   case nir_op_imax:
      alu_funclike(ctx, instr, "max");
      break;
   case nir_op_umin:
   case nir_op_imin:
      alu_funclike(ctx, instr, "min");
      break;
   case nir_op_umod:
   case nir_op_imod:
      ALU_BINOP("%");
      break;
   case nir_op_imul_high:
   case nir_op_umul_high:
      alu_funclike(ctx, instr, "mulhi");
      break;
   case nir_op_usub_sat:
      alu_funclike(ctx, instr, "subsat");
      break;
   case nir_op_fsat:
      alu_funclike(ctx, instr, "saturate");
      break;
   /* Functions from <metal_relational> */
   case nir_op_fisfinite:
      alu_funclike(ctx, instr, "isfinite");
      break;
   case nir_op_fisnormal:
      alu_funclike(ctx, instr, "isnormal");
      break;
   /* Functions from <metal_math> */
   case nir_op_fcanonicalize:
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_iabs:
   case nir_op_fabs:
      alu_funclike_precise(ctx, instr, "abs");
      break;
   case nir_op_fceil:
      alu_funclike_precise(ctx, instr, "ceil");
      break;
   case nir_op_fcos:
      alu_funclike_precise(ctx, instr, "cos");
      break;
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4:
      alu_funclike(ctx, instr, "dot");
      break;
   case nir_op_fexp2:
      alu_funclike_precise(ctx, instr, "exp2");
      break;
   case nir_op_ffloor:
      alu_funclike_precise(ctx, instr, "floor");
      break;
   case nir_op_ffma:
      alu_funclike_precise(ctx, instr, "fma");
      break;
   case nir_op_ffract:
      /* Metal's fract returns values [0, 1] disregarding INFs and NANs */
      if (nir_alu_instr_is_inf_preserve(instr) ||
          nir_alu_instr_is_nan_preserve(instr)) {
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, " - ");
         alu_funclike(ctx, instr, "floor");
      } else
         alu_funclike(ctx, instr, "fract");
      break;
   case nir_op_flog2:
      alu_funclike_precise(ctx, instr, "log2");
      break;
   case nir_op_flrp:
      /* Metal defines mix as "a + (b – a) * c" OR "a * (1 - c) + b * c". The
       * former preserves signed zeroes while the latter does for cases like
       * a = b = c = -0.0f
       *
       * former: b - a       = (-0) + (+0) = +0
       *         c * (b - a) = (-0) * (+0) = -0
       *         a + (-0)    = (-0) + (-0) = -0
       *
       * latter: a * (1 - c) = (-0) *  1   = -0
       *         b * c       = (-0) * (-0) = +0
       *         (-0) + (+0)               = +0
       *
       * This means that we need to manually do the lerp when we have to
       * preserve signed zeroes...
       *
       * Test that caught the issue:
       * dEQP-VK.spirv_assembly.instruction.compute.float_controls2.fp*.input_args.reflect_testedWithout_NSZ_arg1_minusZero_arg2_one_res_minusZero_*
       */
      if (nir_alu_instr_is_signed_zero_preserve(instr) ||
          nir_alu_instr_is_inf_preserve(instr) ||
          nir_alu_instr_is_nan_preserve(instr)) {
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, " + (");
         alu_src_to_msl(ctx, instr, 1);
         P(ctx, " - ");
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ") * (");
         bool guard = !(ctx->disabled_workarounds & BITFIELD64_BIT(14)) &&
                      msl_has_buf0(ctx) &&
                      (nir_alu_instr_is_inf_preserve(instr) ||
                       nir_alu_instr_is_nan_preserve(instr)) && alu_has_const_src(instr, 3);
         if (guard && ctx->buf0_guard) {
            P(ctx, "select(");
            alu_src_to_msl(ctx, instr, 2);
            P(ctx, ", %s(1), ", msl_type_for_def(ctx->types, &instr->def));
            msl_print_nobuf0(ctx, instr->def.num_components);
            P(ctx, ")");
         } else {
            if (guard)
               P(ctx, "!&buf0.contents[0] ? 1 : ")
            alu_src_to_msl(ctx, instr, 2);
         }
         P(ctx, ")");
      } else {
         alu_funclike(ctx, instr, "mix");
      }
      break;
   case nir_op_fmax:
   case nir_op_fmin: {
      /* Metal does not preserve signed zeroes for min/max, do that ourselves
       * by convertin min(x, y) to:
       * "x == y ? as_type<floatT>(uintT(as_type<uintT>(x) | as_type<uintT>(y)))
       *         : fmin(x, y)"
       * and max(x, y) to:
       * "x == y ? as_type<floatT>(uintT(as_type<uintT>(x) & as_type<uintT>(y)))
       *         : fmax(x, y)"
       *
       * The "uintT(bitwise OR/AND)" is needed otherwise Metal will promote the
       * value to int which then won't be able to demote for 16-bit values...
       */
      const bool is_min = instr->op == nir_op_fmin;
      if (nir_alu_instr_is_signed_zero_preserve(instr)) {
         const char *ftype = msl_type_for_def(ctx->types, &instr->def);
         const char *utype = msl_uint_type(instr->def.bit_size, 1);
         alu_fcmp_to_msl(ctx, instr, "==");
         P(ctx, " ? as_type<%s>(%s(as_type<%s>(", ftype, utype, utype);
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ") %s as_type<%s>(", is_min ? "|" : "&", utype);
         alu_src_to_msl(ctx, instr, 1);
         P(ctx, "))) : ");
      }
      alu_funclike_precise(ctx, instr, is_min ? "fmin" : "fmax");
      break;
   }
   case nir_op_frem:
      alu_funclike_precise(ctx, instr, "fmod");
      break;
   case nir_op_fpow:
      alu_funclike_precise(ctx, instr, "pow");
      break;
   case nir_op_fround_even:
      alu_funclike(ctx, instr, "rint");
      break;
   case nir_op_frsq:
      alu_funclike_precise(ctx, instr, "rsqrt");
      break;
   case nir_op_fsign:
      alu_funclike(ctx, instr, "sign");
      break;
   case nir_op_fsqrt:
      alu_funclike_precise(ctx, instr, "sqrt");
      break;
   case nir_op_fsin:
      alu_funclike_precise(ctx, instr, "sin");
      break;
   case nir_op_ldexp:
      alu_funclike_precise(ctx, instr, "ldexp");
      break;
   case nir_op_ftrunc:
      alu_funclike(ctx, instr, "trunc");
      break;
   case nir_op_pack_snorm_4x8:
      alu_funclike(ctx, instr, "pack_float_to_snorm4x8");
      break;
   case nir_op_pack_unorm_4x8:
      alu_funclike(ctx, instr, "pack_float_to_unorm4x8");
      break;
   case nir_op_pack_snorm_2x16:
      alu_funclike(ctx, instr, "pack_float_to_snorm2x16");
      break;
   case nir_op_pack_unorm_2x16:
      alu_funclike(ctx, instr, "pack_float_to_unorm2x16");
      break;
   case nir_op_unpack_snorm_4x8:
      alu_funclike(ctx, instr, "unpack_snorm4x8_to_float");
      break;
   case nir_op_unpack_unorm_4x8:
      alu_funclike(ctx, instr, "unpack_unorm4x8_to_float");
      break;
   case nir_op_unpack_snorm_2x16:
      alu_funclike(ctx, instr, "unpack_snorm2x16_to_float");
      break;
   case nir_op_unpack_unorm_2x16:
      alu_funclike(ctx, instr, "unpack_unorm2x16_to_float");
      break;
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_b2b1:
   case nir_op_b2b32:
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
   case nir_op_b2i64:
   case nir_op_b2f16:
   case nir_op_i2f16:
   case nir_op_u2f16:
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_i2i8:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_i2i64:
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i64:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u64:
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f32:
      alu_funclike(ctx, instr, msl_type_for_def(ctx->types, &instr->def));
      break;
   case nir_op_frcp:
      P(ctx, "1/");
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_inot:
      if (instr->src[0].src.ssa->bit_size == 1) {
         P(ctx, "!");
      } else {
         P(ctx, "~");
      }
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_fneg:
      P(ctx, "-");
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_mov:
      alu_src_to_msl(ctx, instr, 0);
      break;
   case nir_op_b2f32:
      alu_src_to_msl(ctx, instr, 0);
      P(ctx, " ? 1.0 : 0.0");
      break;
   case nir_op_bcsel:
      /* KK_WORKAROUND_10 All shaders will have buf0 bound. Must come after the
       * condition, see docs. */
      if (!(ctx->disabled_workarounds & BITFIELD_BIT(10)) &&
          ctx->shader->info.stage == MESA_SHADER_COMPUTE && msl_has_buf0(ctx) &&
          ctx->buf0_guard && instr->def.num_components == 1) {
         /* select() forms the guarded condition without the branch that
          * a short-circuit && produces. */
         ctx->buf0_guard_used = true;
         P(ctx, "select(false, ");
         alu_src_to_msl(ctx, instr, 0);
         P(ctx, ", kk_buf0) ? ");
         alu_src_to_msl(ctx, instr, 1);
         P(ctx, " : ");
         alu_src_to_msl(ctx, instr, 2);
         break;
      }
      alu_src_to_msl(ctx, instr, 0);
      if (!(ctx->disabled_workarounds & BITFIELD_BIT(10)) &&
          ctx->shader->info.stage == MESA_SHADER_COMPUTE && msl_has_buf0(ctx))
         P(ctx, " && (ulong)&buf0.contents[0]");
      P(ctx, " ? ");
      alu_src_to_msl(ctx, instr, 1);
      P(ctx, " : ");
      alu_src_to_msl(ctx, instr, 2);
      break;
   default:
      P(ctx, "ALU %s", nir_op_infos[instr->op].name);
   }
}

#undef ALU_BINOP

static const char *
texture_dim(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      return "1d";
   case GLSL_SAMPLER_DIM_2D:
      return "2d";
   case GLSL_SAMPLER_DIM_3D:
      return "3d";
   case GLSL_SAMPLER_DIM_CUBE:
      return "cube";
   case GLSL_SAMPLER_DIM_BUF:
      return "_buffer";
   case GLSL_SAMPLER_DIM_MS:
      return "2d_ms";
   default:
      fprintf(stderr, "Bad texture dim %d\n", dim);
      assert(!"Bad texture dimension");
      return "BAD";
   }
}

static const char *
tex_type_name(nir_alu_type ty)
{
   switch (ty) {
   case nir_type_int64:
   case nir_type_uint64:
      return "ulong";
   case nir_type_int16:
      return "short";
   case nir_type_int32:
      return "int";
   case nir_type_uint16:
      return "ushort";
   case nir_type_uint32:
      return "uint";
   case nir_type_float16:
      return "half";
   case nir_type_float32:
      return "float";
   default:
      return "BAD";
   }
}

static bool
instrinsic_needs_dest_type(nir_intrinsic_instr *instr)
{
   const nir_intrinsic_info *info = &nir_intrinsic_infos[instr->intrinsic];
   nir_intrinsic_op op = instr->intrinsic;
   if (op == nir_intrinsic_decl_reg || op == nir_intrinsic_load_reg ||
       /* Atomic swaps have a custom codegen */
       op == nir_intrinsic_global_atomic_swap ||
       op == nir_intrinsic_global_atomic_cmpxchg_weak_kk ||
       op == nir_intrinsic_shared_atomic_swap ||
       op == nir_intrinsic_bindless_image_atomic_swap)
      return false;
   return info->has_dest;
}

static const char *
msl_pipe_format_to_msl_type(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R16_FLOAT:
      return "half";
   case PIPE_FORMAT_R32_FLOAT:
      return "float";
   case PIPE_FORMAT_R8_UINT:
      return "uchar";
   case PIPE_FORMAT_R16_UINT:
      return "ushort";
   case PIPE_FORMAT_R32_UINT:
      return "uint";
   case PIPE_FORMAT_R64_UINT:
      return "unsigned long";
   case PIPE_FORMAT_R8_SINT:
      return "char";
   case PIPE_FORMAT_R16_SINT:
      return "short";
   case PIPE_FORMAT_R32_SINT:
      return "int";
   case PIPE_FORMAT_R64_SINT:
      return "long";
   default:
      assert(0);
      return "";
   }
}

static const char *
component_str(uint8_t num_components)
{
   switch (num_components) {
   default:
   case 1:
      return "";
   case 2:
      return "2";
   case 3:
      return "3";
   case 4:
      return "4";
   }
}

static void
round_src_component_to_uint(struct nir_to_msl_ctx *ctx, nir_src *src,
                            char component)
{
   bool is_float = msl_src_is_float(ctx, src);
   if (is_float) {
      P(ctx, "uint(max(int(rint(");
   }
   src_to_msl(ctx, src);
   P(ctx, ".%c", component);
   if (is_float) {
      P(ctx, ")), int(0)))");
   }
}

static void
texture_src_coord_swizzle(struct nir_to_msl_ctx *ctx, nir_src *coord,
                          uint32_t num_components, bool is_cube, bool is_array)
{
   src_to_msl(ctx, coord);

   uint32_t coord_components =
      num_components - (uint32_t)is_array - (uint32_t)is_cube;
   if (coord_components < coord->ssa->num_components) {
      const char *swizzle = "xyzw";
      uint32_t i = 0;
      P(ctx, ".");
      for (i = 0; i < coord_components; i++)
         P(ctx, "%c", swizzle[i]);

      if (is_cube) {
         P(ctx, ", ");
         round_src_component_to_uint(ctx, coord, swizzle[i++]);
      }
      if (is_array) {
         P(ctx, ", ");
         round_src_component_to_uint(ctx, coord, swizzle[i++]);
      }
   }
}

static void
image_coord_swizzle(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   unsigned comps = 0;
   bool is_array = nir_intrinsic_image_array(instr);
   bool is_cube = false;
   switch (nir_intrinsic_image_dim(instr)) {
   case GLSL_SAMPLER_DIM_BUF:
   case GLSL_SAMPLER_DIM_1D:
      comps = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
      comps = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
      comps = 3;
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      comps = 3;
      is_cube = true;
      break;
   default:
      assert(!"Bad dimension for image");
      break;
   }
   if (is_array)
      comps += 1;

   texture_src_coord_swizzle(ctx, &instr->src[1], comps, is_cube, is_array);
}

/* Non-packed types have stricter alignment requirements that packed types.
 * This helps us build a packed format for storage.
 */
static void
src_to_packed(struct nir_to_msl_ctx *ctx, nir_src *src, const char *type,
              uint32_t component_count)
{
   if (component_count == 1) {
      P(ctx, "%s(", type);
   } else {
      P(ctx, "packed_%s(", type);
   }
   src_to_msl(ctx, src);
   P(ctx, ")");
}

/* Non-packed types have stricter alignment requirements that packed types.
 * This helps us cast the pointer to a packed type and then it builds the
 * non-packed type for Metal usage.
 */
static void
src_to_packed_load(struct nir_to_msl_ctx *ctx, nir_src *src,
                   const char *addressing, const char *type,
                   uint32_t component_count)
{
   if (component_count == 1) {
      P(ctx, "*(%s %s*)(", addressing, type);
   } else {
      P(ctx, "%s(*(%s packed_%s*)", type, addressing, type);
   }
   src_to_msl(ctx, src);
   P(ctx, ")");
}

/* Non-packed types have stricter alignment requirements that packed types.
 * This helps us cast the pointer to a packed type and then it builds the
 * non-packed type for Metal usage.
 */
static void
src_to_packed_load_offset(struct nir_to_msl_ctx *ctx, nir_src *src,
                          nir_src *offset, const char *addressing,
                          const char *type, uint32_t component_count)
{
   if (component_count == 1) {
      P(ctx, "*(%s %s*)((", addressing, type);
   } else {
      P(ctx, "%s(*(%s packed_%s*)(", type, addressing, type);
   }
   src_to_msl(ctx, src);
   P(ctx, " + ");
   src_to_msl(ctx, offset);
   P(ctx, "))");
}

/* Non-packed types have stricter alignment requirements that packed types.
 * This helps us cast the pointer to a packed type for storage.
 */
static void
src_to_packed_store(struct nir_to_msl_ctx *ctx, nir_src *src,
                    const char *addressing, const char *type,
                    uint32_t num_components)
{
   if (num_components == 1) {
      P_IND(ctx, "(*(%s %s*)", addressing, type);
   } else {
      P_IND(ctx, "(*(%s packed_%s*)", addressing, type);
   }
   src_to_msl(ctx, src);
   P(ctx, ")");
}

/* Ray tracing stages keep invocation-private arrays in the device-memory
 * continuation frame, where one location is written and read back with
 * different inferred types (a 32-bit boolean stored as uint and loaded as
 * bool, a float stored as uint). Typed pointers let Metal treat those
 * accesses as unrelated and reorder them, and a bool pointer reads one byte
 * of each 32-bit element. These stages access global memory as unsigned
 * integers of the value's width and convert the value. */
static bool
untyped_global_access(struct nir_to_msl_ctx *ctx)
{
   return mesa_shader_stage_is_rt(ctx->shader->info.stage);
}

static void
untyped_global_load(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr,
                    const char *qualifier, const char *type)
{
   const char *utype = msl_uint_type(instr->def.bit_size, instr->def.num_components);
   const char *uscalar = msl_uint_type(instr->def.bit_size, 1);
   const bool boolean = !strncmp(type, "bool", 4);
   P(ctx, boolean ? "%s(" : "as_type<%s>(", type);
   if (instr->def.num_components == 1) {
      P(ctx, "*(%s %s*)(", qualifier, uscalar);
   } else {
      P(ctx, "%s(*(%s packed_%s*)", utype, qualifier, utype);
   }
   src_to_msl(ctx, &instr->src[0]);
   P(ctx, "))");
}

static void
untyped_global_store(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr,
                     const char *qualifier, const char *type)
{
   const unsigned n = instr->src[0].ssa->num_components;
   const char *utype = msl_uint_type(instr->src[0].ssa->bit_size, n);
   const bool boolean = !strncmp(type, "bool", 4);
   src_to_packed_store(ctx, &instr->src[1], qualifier, utype, n);
   writemask_to_msl(ctx, nir_intrinsic_write_mask(instr), instr->num_components);
   P(ctx, n == 1 ? " = %s(" : " = packed_%s(", utype);
   P(ctx, boolean ? "%s(" : "as_type<%s>(", utype);
   src_to_msl(ctx, &instr->src[0]);
   P(ctx, "))");
   writemask_to_msl(ctx, nir_intrinsic_write_mask(instr), instr->num_components);
   P(ctx, ";\n");
}

static const char *
atomic_op_to_msl(nir_atomic_op op)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_fadd:
      return "atomic_fetch_add";
   case nir_atomic_op_umin:
   case nir_atomic_op_imin:
   case nir_atomic_op_fmin:
      return "atomic_fetch_min";
   case nir_atomic_op_umax:
   case nir_atomic_op_imax:
   case nir_atomic_op_fmax:
      return "atomic_fetch_max";
   case nir_atomic_op_iand:
      return "atomic_fetch_and";
   case nir_atomic_op_ior:
      return "atomic_fetch_or";
   case nir_atomic_op_ixor:
      return "atomic_fetch_xor";
   case nir_atomic_op_xchg:
      return "atomic_exchange";
   case nir_atomic_op_cmpxchg:
   case nir_atomic_op_fcmpxchg:
      return "atomic_compare_exchange_weak";
   default:
      UNREACHABLE("Unhandled atomic op");
   }
}

static void
atomic_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr,
              const char *scope, bool shared)
{
   const char *atomic_op = atomic_op_to_msl(nir_intrinsic_atomic_op(instr));
   const char *mem_order = "memory_order_relaxed";

   P(ctx, "%s_explicit((%s atomic_%s*)", atomic_op, scope,
     msl_type_for_def(ctx->types, &instr->def));
   if (shared)
      P(ctx, "&shared_data[%u + ", nir_intrinsic_base(instr));
   src_to_msl(ctx, &instr->src[0]);
   if (shared)
      P(ctx, "]");
   P(ctx, ", ");
   src_to_msl(ctx, &instr->src[1]);
   P(ctx, ", %s", mem_order);
   P(ctx, ");\n");
}

static void
atomic_swap_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr,
                   const char *scope, bool shared)
{
   const char *atomic_op = atomic_op_to_msl(nir_intrinsic_atomic_op(instr));
   const char *mem_order = "memory_order_relaxed";
   const char *type = msl_type_for_def(ctx->types, &instr->def);

   P_IND(ctx, "%s ta%d = ", type, instr->def.index);
   src_to_msl(ctx, &instr->src[1]);
   P(ctx, "; %s_explicit((%s atomic_%s*)", atomic_op, scope, type);
   if (shared)
      P(ctx, "&shared_data[%u + ", nir_intrinsic_base(instr));
   src_to_msl(ctx, &instr->src[0]);
   if (shared)
      P(ctx, "]");
   P(ctx, ", ");
   P(ctx, "&ta%d, ", instr->def.index);
   src_to_msl(ctx, &instr->src[2]);
   P(ctx, ", %s, %s);", mem_order, mem_order);
   P(ctx, "%s t%d = ta%d;\n", type, instr->def.index, instr->def.index);
}

static void
memory_modes_to_msl(struct nir_to_msl_ctx *ctx, nir_variable_mode modes)
{
   bool requires_or = false;
   u_foreach_bit(i, modes) {
      nir_variable_mode single_mode = (1 << i);
      if (requires_or)
         P(ctx, " | ");
      switch (single_mode) {
      case nir_var_image:
         P(ctx, "mem_flags::mem_texture");
         break;
      case nir_var_mem_ssbo:
      case nir_var_mem_global:
         P(ctx, "mem_flags::mem_device");
         break;
      case nir_var_function_temp:
         P(ctx, "mem_flags::mem_none");
         break;
      case nir_var_mem_task_payload:
         P(ctx, "kk_payload_flags(payload)");
         break;
      case nir_var_shader_out:
         P(ctx, "mem_flags::mem_threadgroup");
         break;
      case nir_var_mem_shared:
         P(ctx, "mem_flags::mem_threadgroup");
         break;
      default:
         UNREACHABLE("bad_memory_mode");
      }
      requires_or = true;
   }
   if (!requires_or)
      P(ctx, "mem_flags::mem_none");
}

static void
msl_interpolant_method(struct nir_to_msl_ctx *ctx, nir_src *src)
{
   nir_intrinsic_instr *interpolation_intrin = nir_src_as_intrinsic(*src);
   switch (interpolation_intrin->intrinsic) {
   case nir_intrinsic_load_barycentric_at_offset:
      P(ctx, ".interpolate_at_offset(")
      src_to_msl(ctx, &interpolation_intrin->src[0u]);
      /* Need to add 0.5f since GLSL.std.450 marks the pixel center as the
       * coordinate while Metal is at top-left. */
      P(ctx, " + 0.5f)");
      break;
   case nir_intrinsic_load_barycentric_centroid:
      P(ctx, ".interpolate_at_centroid()");
      break;
   case nir_intrinsic_load_barycentric_at_sample:
      P(ctx, ".interpolate_at_sample(");
      src_to_msl(ctx, &interpolation_intrin->src[0u]);
      P(ctx, ")");
      break;
   case nir_intrinsic_load_barycentric_pixel:
      P(ctx, ".interpolate_at_center()");
      break;
   default:
      break;
   }
}

static void
msl_emit_texture_type(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   assert(instr->intrinsic == nir_intrinsic_load_texture_handle_kk ||
          instr->intrinsic == nir_intrinsic_load_depth_texture_kk);

   const char *dim = texture_dim(nir_intrinsic_image_dim(instr));
   const char *arrayed = nir_intrinsic_image_array(instr) ? "_array" : "";

   if (instr->intrinsic == nir_intrinsic_load_texture_handle_kk) {
      const char *access = "";
      const char *coherent = nir_intrinsic_access(instr) & ACCESS_COHERENT
                                ? ", memory_coherence_device"
                                : "";
      switch (nir_intrinsic_flags(instr)) {
      case MSL_ACCESS_READ:
         access = ", access::read";
         break;
      case MSL_ACCESS_WRITE:
         access = ", access::write";
         break;
      case MSL_ACCESS_READ_WRITE:
         access = ", access::read_write";
         /* TODO_KOSMICKRISP We shouldn't need this line below but it doesn't
          * seem we get the correct access values for what should be device
          * coherent textures from NIR. Example test:
          * dEQP-VK.memory_model.message_passing.ext.u32.coherent.fence_fence.atomicwrite.device.payload_local.image.guard_local.buffer.comp
          * This test declares the texture as devicecoherent, but in NIR it
          * appears as resctrict only with no coherent.
          */
         coherent = ", memory_coherence_device";
         break;
      }
      /* Without ulong textures, R64 texels are two 32-bit words. */
      const nir_alu_type type = nir_intrinsic_dest_type(instr);
      const char *element =
         nir_alu_type_get_type_size(type) == 64 && !ctx->native_atomic64_minmax
            ? "uint" : tex_type_name(type);
      P(ctx, "texture%s%s<%s%s%s>", dim, arrayed, element, access, coherent);
   } else if (instr->intrinsic == nir_intrinsic_load_depth_texture_kk) {
      P(ctx, "depth%s%s<float>", dim, arrayed);
   }
}

static const char *
global_access_qualifier(struct nir_to_msl_ctx *ctx,
                        enum gl_access_qualifier access)
{
   if (!(ctx->disabled_workarounds & BITFIELD64_BIT(6)))
      return "coherent device";
   if (access & ACCESS_VOLATILE) {
      /* KK_WORKAROUND_15 */
      const bool drop_coherent =
         !(ctx->disabled_workarounds & BITFIELD64_BIT(15));
      if ((access & ACCESS_COHERENT) && !drop_coherent)
         return "volatile coherent device";
      return "volatile device";
   }
   return access & ACCESS_COHERENT ? "coherent device" : "device";
}

#include "kk_atomic_int64.h"
#include "kk_image_atomic_int64_msl.h"

#include "kk_matrix_tile.h"

#include "msl_sparse.h"

#include "kk_mesh_runtime.h"
#include "kk_mesh_intrinsics.h"
#include "kk_rt_intrinsics.h"


static void
intrinsic_to_msl(struct nir_to_msl_ctx *ctx, nir_intrinsic_instr *instr)
{
   if (kk_emit_matrix_tile(ctx, instr)) return;
   if (msl_interlock_intrinsic(ctx, instr))
      return;
   /* These instructions are only used to understand interpolation modes, they
    * don't generate any code. */
   if (instr->intrinsic == nir_intrinsic_load_barycentric_pixel ||
       instr->intrinsic == nir_intrinsic_load_barycentric_centroid ||
       instr->intrinsic == nir_intrinsic_load_barycentric_sample ||
       instr->intrinsic == nir_intrinsic_load_barycentric_at_sample ||
       instr->intrinsic == nir_intrinsic_load_barycentric_at_offset)
      return;

   if (instr->intrinsic == nir_intrinsic_load_param && ctx->current_function &&
       !ctx->current_function->is_entrypoint &&
       ctx->current_function->params[nir_intrinsic_param_idx(instr)].is_return)
      return; /* The return deref names its thread pointer directly. */
   if (kk_emit_image64(ctx, instr)) return;
   if (kk_emit_atomic64(ctx, instr)) return;
   bool guarded = msl_interlock_side_effect(ctx, instr);
   if (guarded) {
      P_IND(ctx, "if (kk_rog_live) {\n");
      ctx->indentlevel++;
   }
   const nir_intrinsic_info *info = &nir_intrinsic_infos[instr->intrinsic];
   if (instrinsic_needs_dest_type(instr)) {
      if (msl_def_has_sparse_residency(ctx, &instr->def)) {
         P_IND(ctx, "auto sparse%d = ", instr->def.index);
      } else {
         if (!guarded)
            msl_def_assigned(ctx, &instr->def);
         P_IND(ctx, "t%d = ", instr->def.index);
      }
   }
   switch (instr->intrinsic) {
   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_store_task_payload:
   case nir_intrinsic_launch_mesh_workgroups:
   case nir_intrinsic_set_vertex_and_primitive_count:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output:
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_load_per_primitive_output:
      kk_mesh_intrinsic_to_msl(ctx, instr);
      break;
   case nir_intrinsic_load_param:
      if (ctx->current_function && !ctx->current_function->is_entrypoint) {
         unsigned index = nir_intrinsic_param_idx(instr);
         const nir_parameter *param = &ctx->current_function->params[index];
         const char *type = msl_type_for_def(ctx->types, &instr->def);
         if (param->is_return) {
            P(ctx, "(ulong)p%u;\n", index);
         } else if (type == msl_uint_type(param->bit_size, param->num_components)) {
            /* The parameter already has the value's type. */
            P(ctx, "p%u;\n", index);
         } else {
            P(ctx, "as_type<%s>(p%u);\n", type, index);
         }
      } else {
         kk_rt_parameter_to_msl(ctx, instr);
      }
      break;
   case nir_intrinsic_load_deref: {
      nir_deref_instr *deref = nir_src_as_deref(instr->src[0]);
      const char *type = msl_type_for_def(ctx->types, &instr->def);
      if (type == msl_local_storage_type(deref->type)) {
         /* The storage already has the value's type. */
         P(ctx, "*");
         msl_helper_deref(ctx, deref);
         P(ctx, ";\n");
         break;
      }
      /* Booleans cannot be reinterpreted with as_type. */
      P(ctx, instr->def.bit_size == 1 ? "%s(*" : "as_type<%s>(*", type);
      msl_helper_deref(ctx, deref);
      P(ctx, ");\n");
      break;
   }
   case nir_intrinsic_store_deref: {
      nir_deref_instr *deref = nir_src_as_deref(instr->src[0]);
      const char *storage = msl_local_storage_type(deref->type);
      if (!storage) {
         msl_fail(ctx, "function temporary store without an MSL storage type");
         storage = "uint";
      }
      P_IND(ctx, "*"); msl_helper_deref(ctx, deref);
      if (msl_printed_type_for_src(ctx->types, &instr->src[1],
                                   instr->src[1].ssa->num_components) == storage) {
         /* The value is already printed with the storage type. */
         P(ctx, " = ");
         src_to_msl(ctx, &instr->src[1]);
         P(ctx, ";\n");
         break;
      }
      P(ctx, instr->src[1].ssa->bit_size == 1 ? " = %s(" : " = as_type<%s>(", storage);
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   }
   case nir_intrinsic_decl_reg:
      /* Registers are declared at function scope with the SSA values
       * (predeclare_ssa_values), so a value can cross guarded siblings. */
      break;
   case nir_intrinsic_load_reg:
      // register loads get inlined into the uses
      break;
   case nir_intrinsic_store_reg:
      P_IND(ctx, "r%d", instr->src[1].ssa->index);
      writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                       instr->num_components);
      /* Registers don't store the component count, so get it from the value we
       * are assigning */
      if (instr->src[0].ssa->bit_size == 1u) {
         P(ctx, " = bool%s((", component_str(instr->num_components));
      } else if (nir_src_is_const(instr->src[0])) {
         /* Const vector types already build the type */
         if (instr->src[0].ssa->num_components > 1) {
            P(ctx, " = as_type<%s>((",
              msl_uint_type(instr->src[0].ssa->bit_size,
                            instr->src[0].ssa->num_components));
         } else {
            P(ctx, " = as_type<%s>(%s(",
              msl_uint_type(instr->src[0].ssa->bit_size,
                            instr->src[0].ssa->num_components),
              msl_type_for_src(ctx->types, &instr->src[0]));
         }
      } else {
         P(ctx, " = as_type<%s>((",
           msl_uint_type(instr->src[0].ssa->bit_size,
                         instr->src[0].ssa->num_components));
      }
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "));\n");
      break;
   case nir_intrinsic_is_sparse_resident_zink:
      P(ctx, "sparse%d.resident();\n", instr->src[0].ssa->index);
      break;
   case nir_intrinsic_load_subgroup_size:
      P(ctx, "gl_SubGroupSize;\n");
      break;
   case nir_intrinsic_load_subgroup_invocation:
      P(ctx, "gl_SubGroupInvocation;\n");
      break;
   case nir_intrinsic_load_num_subgroups:
      P(ctx, "gl_NumSubGroups;\n");
      break;
   case nir_intrinsic_load_subgroup_id:
      P(ctx, "gl_SubGroupID;\n");
      break;
   case nir_intrinsic_load_workgroup_id:
      P(ctx, "gl_WorkGroupID;\n");
      break;
   case nir_intrinsic_load_local_invocation_id:
      P(ctx, "gl_LocalInvocationID;\n");
      break;
   case nir_intrinsic_load_global_invocation_id:
      P(ctx, "gl_GlobalInvocationID;\n");
      break;
   case nir_intrinsic_load_num_workgroups:
      P(ctx, "gl_NumWorkGroups;\n");
      break;
   case nir_intrinsic_load_local_invocation_index:
      P(ctx, "gl_LocalInvocationIndex;\n");
      break;
   case nir_intrinsic_load_frag_coord:
      P(ctx, "gl_FragCoord;\n");
      break;
   case nir_intrinsic_load_point_coord:
      P(ctx, "gl_PointCoord;\n");
      break;
   case nir_intrinsic_load_first_vertex:
      P(ctx, "gl_FirstVertex;\n");
      break;
   case nir_intrinsic_load_vertex_id:
      P(ctx, "gl_VertexID;\n");
      break;
   case nir_intrinsic_load_instance_id:
      P(ctx, "gl_InstanceID;\n");
      break;
   case nir_intrinsic_load_base_instance:
      P(ctx, "gl_BaseInstance;\n");
      break;
   /* load_helper_invocation is undefined after a demote, so we can just assume
    * it'll be called before that and map it to simd_is_helper_thread. */
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
      P(ctx, "simd_is_helper_thread();\n");
      break;
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      P(ctx, "dfdx(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      P(ctx, "dfdy(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_load_front_face:
      P(ctx, "gl_FrontFacing;\n");
      break;
   case nir_intrinsic_load_layer_id:
      P(ctx, "gl_Layer;\n");
      break;
   case nir_intrinsic_load_sample_id:
      P(ctx, "gl_SampleID;\n");
      break;
   case nir_intrinsic_load_sample_mask_in:
      P(ctx, "gl_SampleMask;\n");
      break;
   case nir_intrinsic_load_primitive_id:
      P(ctx, "gl_PrimitiveID;\n");
      break;
   case nir_intrinsic_load_barycentric_coord_pixel:
      if (nir_intrinsic_interp_mode(instr) == INTERP_MODE_NOPERSPECTIVE) {
         P(ctx, "gl_BaryCoordNoPersp;\n");
      } else {
         P(ctx, "gl_BaryCoord;\n");
      }
      break;
   case nir_intrinsic_load_sample_pos:
      P(ctx, "get_sample_position(gl_SampleID);\n");
      break;
   case nir_intrinsic_load_amplification_id_kk:
      P(ctx, "mtl_AmplificationID;\n");
      break;
   case nir_intrinsic_load_interpolated_input: {
      unsigned idx = nir_src_as_uint(instr->src[1u]);
      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      uint32_t component = nir_intrinsic_component(instr);
      uint32_t location = io.location + idx;

      msl_input_name(ctx, location, component);
      if (ctx->inputs_info[location].uses_interpolant)
         msl_interpolant_method(ctx, &instr->src[0u]);
      if (instr->num_components < msl_input_num_components(ctx, location)) {
         P(ctx, ".");
         for (unsigned i = 0; i < instr->num_components; i++)
            P(ctx, "%c", "xyzw"[component + i]);
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_input_vertex:
   case nir_intrinsic_load_per_vertex_input: {
      unsigned location = nir_intrinsic_io_semantics(instr).location +
                          nir_src_as_uint(instr->src[1]);
      unsigned component = nir_intrinsic_component(instr);
      assert(ctx->per_vertex_inputs && ctx->inputs_info[location].per_vertex);
      msl_input_name(ctx, location, component);
      P(ctx, ".get(");
      if (nir_src_is_const(instr->src[0])) {
         const char *corner[] = {"first", "second", "third"};
         P(ctx, "vertex_index::%s", corner[MIN2(nir_src_as_uint(instr->src[0]), 2)]);
      } else {
         /* Preserve the emulated path's unsigned clamp to the third corner.
          * Do not assume the implementation's vertex_index enum values. */
         src_to_msl(ctx, &instr->src[0]);
         P(ctx, " == 0u ? vertex_index::first : ");
         src_to_msl(ctx, &instr->src[0]);
         P(ctx, " == 1u ? vertex_index::second : vertex_index::third");
      }
      P(ctx, ")");
      if (instr->num_components < msl_input_num_components(ctx, location)) {
         P(ctx, ".");
         for (unsigned i = 0; i < instr->num_components; i++)
            P(ctx, "%c", "xyzw"[component + i]);
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_per_primitive_input:
   case nir_intrinsic_load_input: {
      unsigned idx = nir_src_as_uint(instr->src[0u]);
      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      uint32_t component = nir_intrinsic_component(instr);
      uint32_t location = io.location + idx;

      bool raw_vertex = ctx->raster_vertex_inputs &&
         ctx->shader->info.stage == MESA_SHADER_VERTEX;
      if (raw_vertex && instr->def.bit_size != 32) {
         msl_fail(ctx, "unsupported split vertex input width");
         return;
      }
      if (raw_vertex)
         P(ctx, "as_type<%s>(", msl_type_for_def(ctx->types, &instr->def));
      msl_input_name(ctx, location, component);
      if (instr->num_components < msl_input_num_components(ctx, location)) {
         P(ctx, ".");
         for (unsigned i = 0; i < instr->num_components; i++)
            P(ctx, "%c", "xyzw"[component + i]);
      }
      if (raw_vertex) P(ctx, ")");
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_sample_pos_from_id: {
      P(ctx, "get_sample_position(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   }
   case nir_intrinsic_load_output: {
      /* Should have been constant folded by now to 0 */
      assert(nir_src_as_uint(instr->src[0]) == 0u);

      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      bool needs_padding =
         FRAG_RESULT_DATA0 <= io.location && io.location <= FRAG_RESULT_DATA7;
      if (needs_padding) {
         const char *type = tex_type_name(nir_intrinsic_dest_type(instr));
         uint32_t num_components =
            ctx->outputs_info[io.location].num_components;
         if (num_components == 1) {
            P(ctx, "%s4(as_type<%s>(", type, type);
         } else {
            P(ctx, "%s4(as_type<%s%d>(", type, type, num_components);
         }
      }

      uint64_t output_mask = 1 << (io.location);
      bool load_from_input = !(output_mask & ctx->shader->info.outputs_written);
      msl_output_name(ctx, io.location, 0, load_from_input);

      if (needs_padding) {
         P(ctx, ")");
         for (uint32_t i = ctx->outputs_info[io.location].num_components;
              i < 4u; ++i)
            P(ctx, ", %c", "0001"[i]);
         P(ctx, ")");
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_store_output: {
      if (nir_intrinsic_io_semantics(instr).location == VARYING_SLOT_PRIMITIVE_COUNT) {
         P_IND(ctx, "if (gl_LocalInvocationIndex == 0) kk_counts[1] = ");
         src_to_msl(ctx, &instr->src[0]);
         P(ctx, ";\n");
         break;
      }
      uint32_t idx = nir_src_as_uint(instr->src[1]);
      nir_io_semantics io = nir_intrinsic_io_semantics(instr);
      uint32_t location = io.location + idx;
      uint32_t write_mask = nir_intrinsic_write_mask(instr);
      uint32_t component = nir_intrinsic_component(instr);
      uint32_t dst_num_components = msl_output_num_components(ctx, location);
      uint32_t num_components = instr->num_components;

      msl_output_name(ctx, location, component, false);
      if (dst_num_components > 1u) {
         P(ctx, ".");
         for (unsigned i = 0; i < num_components; i++)
            if ((write_mask >> i) & 1)
               P(ctx, "%c", "xyzw"[component + i]);
      }
      P(ctx, " = ");
      if (ctx->raster_vertex_fetch) {
         unsigned components = util_bitcount(write_mask);
         if (components > 1) {
            P(ctx, "as_type<uint%u>(", components);
         } else {
            P(ctx, "as_type<uint>(");
         }
      }
      src_to_msl(ctx, &instr->src[0]);
      if (num_components > 1u) {
         P(ctx, ".");
         for (unsigned i = 0; i < num_components; i++)
            if ((write_mask >> i) & 1)
               P(ctx, "%c", "xyzw"[i]);
      }
      if (ctx->raster_vertex_fetch) P(ctx, ")");
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_push_constant: {
      const char *ty = msl_type_for_def(ctx->types, &instr->def);
      assert(nir_intrinsic_base(instr) == 0);
      P(ctx, "*((constant %s*)&buf.push_consts[", ty);
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "]);\n");
      break;
   }
   case nir_intrinsic_increment_pipeline_statistic_kk:
      assert(instr->src[0].ssa->bit_size == 64);
      P(ctx, "{\n");
      ctx->indentlevel++;
      P_IND(ctx, "device atomic_uint *kk_statistic = (device atomic_uint *)");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ";\n");
      P_IND(ctx, "uint kk_statistic_old = atomic_fetch_add_explicit(kk_statistic, 1u, memory_order_relaxed);\n");
      P_IND(ctx, "if (kk_statistic_old == 0xffffffffu)\n");
      ctx->indentlevel++;
      P_IND(ctx, "atomic_fetch_add_explicit(kk_statistic + 1, 1u, memory_order_relaxed);\n");
      ctx->indentlevel--;
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
      break;
   case nir_intrinsic_load_sampler_emulation_enabled_kk:
      P(ctx, nir_intrinsic_base(instr) ? "kk_non_seamless_cube_active;\n" :
              "kk_sampler_emulation_active;\n");
      break;
   case nir_intrinsic_load_pipeline_statistics_enabled_kk:
      P(ctx, "kk_pipeline_statistics_active;\n");
      break;
   case nir_intrinsic_load_buffer_ptr_kk:
      if (nir_intrinsic_binding(instr) == KK_ARGUMENT_PER_DRAW) {
         P(ctx, "(ulong)&per_draw.contents[0];\n");
      } else if (nir_intrinsic_binding(instr) == KK_ARGUMENT_POLY_LAYER_REPLAY) {
         P(ctx, "(ulong)poly_layer_selector;\n");
      } else {
         P(ctx, "(ulong)&buf%d.contents[0];\n", nir_intrinsic_binding(instr));
      }
      break;
   case nir_intrinsic_load_per_draw_ptr_kk:
      P(ctx, "(ulong)&per_draw.contents[0];\n");
      break;
   case nir_intrinsic_load_imageblock_sample_kk: {
      nir_alu_type t = nir_alu_type_get_base_type(nir_intrinsic_dest_type(instr));
      P(ctx, "%s4(kk_ib.read(kk_lid, ushort(",
        t == nir_type_float ? "float" : t == nir_type_int ? "int" : "uint");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "), imageblock_data_rate::sample).c%u);\n", nir_intrinsic_base(instr));
      break;
   }
   case nir_intrinsic_rate_map_physical_to_screen_kk:
   case nir_intrinsic_rate_map_screen_to_physical_kk:
      P(ctx, "rasterization_rate_map_decoder(*(constant "
             "rasterization_rate_map_data*)(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ")).map_%s_coordinates(",
        instr->intrinsic == nir_intrinsic_rate_map_physical_to_screen_kk
           ? "physical_to_screen"
           : "screen_to_physical");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[2]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_load_global: {
      enum gl_access_qualifier access = nir_intrinsic_access(instr);
      const char *type = msl_type_for_def(ctx->types, &instr->def);
      const char *qualifier = global_access_qualifier(ctx, access);
      if (access & ACCESS_ATOMIC) {
         assert(instr->num_components == 1u &&
                "We can only do single component with atomics");
         P(ctx, "atomic_load_explicit((%s atomic_%s*)", qualifier, type);
         src_to_msl(ctx, &instr->src[0]);
         P(ctx, ", memory_order_relaxed);\n");
      } else if (untyped_global_access(ctx)) {
         untyped_global_load(ctx, instr, qualifier, type);
         P(ctx, ";\n");
      } else {
         src_to_packed_load(ctx, &instr->src[0], qualifier, type,
                            instr->def.num_components);
         P(ctx, ";\n");
      }
      break;
   }
   case nir_intrinsic_load_global_constant: {
      src_to_packed_load(ctx, &instr->src[0], "constant",
                         msl_type_for_def(ctx->types, &instr->def),
                         instr->def.num_components);
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_load_global_constant_bounded: {
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, " < ");
      src_to_msl(ctx, &instr->src[2]);
      P(ctx, " ? ");
      src_to_packed_load_offset(ctx, &instr->src[0], &instr->src[1], "constant",
                                msl_type_for_def(ctx->types, &instr->def),
                                instr->def.num_components);
      P(ctx, " : 0;\n");
      break;
   }
   case nir_intrinsic_load_global_constant_offset: {
      src_to_packed_load_offset(ctx, &instr->src[0], &instr->src[1], "constant",
                                msl_type_for_def(ctx->types, &instr->def),
                                instr->def.num_components);
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_global_atomic:
      atomic_to_msl(ctx, instr, "device", false);
      break;
   case nir_intrinsic_global_atomic_cmpxchg_weak_kk:
      P_IND(ctx, "uint ta%u = ", instr->def.index);
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "; bool tb%u = atomic_compare_exchange_weak_explicit((device atomic_uint*)", instr->def.index);
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", &ta%u, ", instr->def.index);
      src_to_msl(ctx, &instr->src[2]);
      P(ctx, ", memory_order_relaxed, memory_order_relaxed); uint2 t%u = uint2(ta%u, uint(tb%u));\n",
        instr->def.index, instr->def.index, instr->def.index);
      break;
   case nir_intrinsic_global_atomic_swap:
      atomic_swap_to_msl(ctx, instr, "device", false);
      break;
   case nir_intrinsic_shared_atomic:
      if (nir_intrinsic_atomic_op(instr) == nir_atomic_op_fadd)
         ctx->requires_msl41 = true;
      atomic_to_msl(ctx, instr, "threadgroup", true);
      break;
   case nir_intrinsic_shared_atomic_swap:
      atomic_swap_to_msl(ctx, instr, "threadgroup", true);
      break;
   case nir_intrinsic_store_global: {
      enum gl_access_qualifier access = nir_intrinsic_access(instr);
      const char *type = msl_type_for_src(ctx->types, &instr->src[0]);
      const char *qualifier = global_access_qualifier(ctx, access);
      if (access & ACCESS_ATOMIC) {
         assert(instr->num_components == 1u &&
                "We can only do single component with atomics");
         P_IND(ctx, "atomic_store_explicit((%s atomic_%s*)", qualifier, type);
         src_to_msl(ctx, &instr->src[1]);
         P(ctx, ", ")
         src_to_packed(ctx, &instr->src[0], type,
                       instr->src[0].ssa->num_components);
         P(ctx, ", memory_order_relaxed);\n");
      } else if (untyped_global_access(ctx)) {
         untyped_global_store(ctx, instr, qualifier, type);
      } else {
         src_to_packed_store(ctx, &instr->src[1], qualifier, type,
                             instr->src[0].ssa->num_components);
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
         P(ctx, " = ")
         src_to_packed(ctx, &instr->src[0], type,
                       instr->src[0].ssa->num_components);
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
         P(ctx, ";\n");
      }
      break;
   }
   case nir_intrinsic_barrier: {
      mesa_scope execution_scope = nir_intrinsic_execution_scope(instr);
      nir_variable_mode memory_modes = nir_intrinsic_memory_modes(instr);
      if (execution_scope == SCOPE_SUBGROUP) {
         P_IND(ctx, "simdgroup_barrier(");
         memory_modes_to_msl(ctx, memory_modes);
      } else if (execution_scope == SCOPE_WORKGROUP) {
         P_IND(ctx, "threadgroup_barrier(");
         memory_modes_to_msl(ctx, memory_modes);
      } else if (execution_scope == SCOPE_NONE) {
         /* Empty barrier */
         if (memory_modes == 0u)
            break;

         P_IND(ctx, "atomic_thread_fence(");
         memory_modes_to_msl(ctx, memory_modes);
         P(ctx, ", memory_order_seq_cst, ");
         switch (nir_intrinsic_memory_scope(instr)) {
         case SCOPE_SUBGROUP:
            P(ctx, "thread_scope::thread_scope_simdgroup");
            break;
         case SCOPE_WORKGROUP:
            /* TODO_KOSMICKRISP This if case should not be needed but we fail
             * the following CTS tests otherwise:
             * dEQP-VK.memory_model.*.ext.u32.*coherent.*.atomicwrite.workgroup.payload_*local.*.guard_local.*.comp
             * The last two wild cards being either 'workgroup' or 'physbuffer'
             */
            if (memory_modes &
                (nir_var_mem_global | nir_var_mem_ssbo | nir_var_image)) {
               P(ctx, "thread_scope::thread_scope_device");
            } else {
               P(ctx, "thread_scope::thread_scope_threadgroup");
            }

            break;
         case SCOPE_QUEUE_FAMILY:
         case SCOPE_DEVICE:
         /* Shader calls run as visible functions of the calling thread; the
          * device scope also orders their image and buffer accesses. */
         case SCOPE_SHADER_CALL:
            P(ctx, "thread_scope::thread_scope_device");
            break;
         default:
            P(ctx, "bad_scope");
            assert(!"bad scope");
            break;
         }
      } else {
         UNREACHABLE("bad_execution scope");
      }
      P(ctx, ");\n");
      break;
   }
   case nir_intrinsic_demote:
      P_IND(ctx, "discard_fragment();\n");
      break;
   case nir_intrinsic_demote_if:
      P_IND(ctx, "if (")
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ")\n");
      ctx->indentlevel++;
      P_IND(ctx, "discard_fragment();\n");
      ctx->indentlevel--;
      break;
   case nir_intrinsic_terminate:
      P_IND(ctx, "discard_fragment();\n");
      P_IND(ctx, "return {};\n");
      break;
   case nir_intrinsic_terminate_if:
      P_IND(ctx, "if (")
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ") {\n");
      ctx->indentlevel++;
      P_IND(ctx, "discard_fragment();\n");
      P_IND(ctx, "return {};\n");
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
      break;
   /* This is only used by OpenCL shaders (because poly uses printf_abort even
    * if we don't expose printf, need to actually fix this or implement printf
    * in KK). Kinda hacked, but need to get things going. TODO_KOSMICKRISP */
   case nir_intrinsic_printf_abort:
      P_IND(ctx, "return;\n");
      break;
   case nir_intrinsic_load_shared:
      P(ctx, "*(threadgroup %s*)&shared_data[%u + ",
        msl_type_for_def(ctx->types, &instr->def), nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "];\n");
      break;
   case nir_intrinsic_store_shared:
      P_IND(ctx, "(*(threadgroup %s*)&shared_data[%u + ",
            msl_type_for_src(ctx->types, &instr->src[0]),
            nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "])");
      writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                       instr->num_components);
      P(ctx, " = ");
      src_to_msl(ctx, &instr->src[0]);
      if (instr->src[0].ssa->num_components > 1)
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_constant:
      P(ctx, "*(constant %s*)((constant uchar *)constant_data + %u + ",
        msl_type_for_def(ctx->types, &instr->def), nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_load_scratch:
      P(ctx, "*(thread %s*)&scratch[",
        msl_type_for_def(ctx->types, &instr->def));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, "];\n");
      break;
   case nir_intrinsic_store_scratch:
      P_IND(ctx, "(*(thread %s*)&scratch[",
            msl_type_for_src(ctx->types, &instr->src[0]));
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "])");
      writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                       instr->num_components);
      P(ctx, " = ");
      src_to_msl(ctx, &instr->src[0]);
      if (instr->src[0].ssa->num_components > 1)
         writemask_to_msl(ctx, nir_intrinsic_write_mask(instr),
                          instr->num_components);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_texture_handle_kk:
   case nir_intrinsic_load_depth_texture_kk:
      P(ctx, "*(constant ");
      msl_emit_texture_type(ctx, instr);
      P(ctx, "*)");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_sampler_handle_kk:
      if (instr->src[0].ssa->bit_size == 64) {
         P(ctx, "*(constant sampler*)");
         src_to_msl(ctx, &instr->src[0]);
         P(ctx, ";\n");
      } else {
         P(ctx, "sampler_table.handles[");
         src_to_msl(ctx, &instr->src[0]);
         P(ctx, "];\n");
      }
      break;
   case nir_intrinsic_load_constant_agx: {
      const char *type = msl_type_for_def(ctx->types, &instr->def);
      const char *no_component_type =
         msl_pipe_format_to_msl_type(nir_intrinsic_format(instr));
      if (instr->def.num_components == 1) {
         P(ctx, "(*(((constant %s*)", type);
      } else {
         P(ctx, "%s(*(constant packed_%s*)(((constant %s*)", type, type,
           no_component_type);
      }
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ") + ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, "));\n");
      break;
   }
   case nir_intrinsic_bindless_image_levels:
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".get_num_mip_levels();\n");
      break;
   case nir_intrinsic_bindless_image_load: {
      bool sparse = msl_def_has_sparse_residency(ctx, &instr->def);
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, sparse ? ".sparse_read(" : ".read(");
      image_coord_swizzle(ctx, instr);
      if (nir_intrinsic_image_dim(instr) != GLSL_SAMPLER_DIM_BUF) {
         P(ctx, ", ");
         src_to_msl(ctx, &instr->src[3]);
      }
      /* read will always return vec4 and we may try to assign that to an uint
       * which is illegal. */
      if (sparse) {
         P(ctx, ");\n");
         P_IND(ctx, "t%d = sparse%d.value().", instr->def.index, instr->def.index);
      } else {
         P(ctx, ").");
      }
      for (uint32_t i = 0u; i < instr->def.num_components; ++i) {
         P(ctx, "%c", "xyzw"[i]);
      }
      P(ctx, ";\n");
      break;
   }
   case nir_intrinsic_bindless_image_store:
      P_INDENT(ctx);
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".write(");
      src_to_msl(ctx, &instr->src[3]);
      P(ctx, ", ");
      image_coord_swizzle(ctx, instr);
      if (nir_intrinsic_image_dim(instr) != GLSL_SAMPLER_DIM_BUF) {
         P(ctx, ", ");
         src_to_msl(ctx, &instr->src[4]);
      }
      P(ctx, ");\n");
      break;
   case nir_intrinsic_bindless_image_atomic:
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".%s(", atomic_op_to_msl(nir_intrinsic_atomic_op(instr)));
      image_coord_swizzle(ctx, instr);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[3]);
      P(ctx, ").x;\n");
      break;
   case nir_intrinsic_bindless_image_atomic_swap: {
      const char *type = msl_type_for_def(ctx->types, &instr->def);
      P_IND(ctx, "%s4 ta%d = ", type, instr->def.index);
      src_to_msl(ctx, &instr->src[3]);
      P(ctx, "; ");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".%s(", atomic_op_to_msl(nir_intrinsic_atomic_op(instr)));
      image_coord_swizzle(ctx, instr);
      P(ctx, ", &ta%d, ", instr->def.index);
      src_to_msl(ctx, &instr->src[4]);
      P(ctx, "); %s t%d = ta%d.x;\n", type, instr->def.index, instr->def.index);
      break;
   }
   case nir_intrinsic_bindless_image_fence_kk: {
      P_INDENT(ctx);
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ".fence();\n");
      break;
   }
   case nir_intrinsic_ballot:
      P(ctx, "(ulong)simd_ballot(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_elect:
      P(ctx, "simd_is_first();\n");
      break;
   case nir_intrinsic_read_first_invocation:
      P(ctx, "simd_broadcast_first(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_read_invocation:
      P(ctx, "simd_broadcast(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_rotate:
      P(ctx, "simd_shuffle_rotate_down(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_shuffle:
      P(ctx, "simd_shuffle(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_shuffle_xor:
      P(ctx, "simd_shuffle_xor(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_shuffle_up:
      P(ctx, "simd_shuffle_up(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_shuffle_down:
      P(ctx, "simd_shuffle_down(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;

   case nir_intrinsic_vote_all:
      P(ctx, "simd_all(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_vote_any:
      P(ctx, "simd_any(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_quad_vote_all:
      P(ctx, "quad_all(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_quad_vote_any:
      P(ctx, "quad_any(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_quad_broadcast:
      P(ctx, "quad_broadcast(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", ");
      src_to_msl(ctx, &instr->src[1]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_quad_swap_horizontal:
      P(ctx, "quad_shuffle_xor(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", 1);\n");
      break;
   case nir_intrinsic_quad_swap_vertical:
      P(ctx, "quad_shuffle_xor(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", 2);\n");
      break;
   case nir_intrinsic_quad_swap_diagonal:
      P(ctx, "quad_shuffle_xor(");
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ", 3);\n");
      break;
   case nir_intrinsic_reduce:
      /* Metal's simd_* reductions always cover the whole simdgroup */
      assert(nir_intrinsic_cluster_size(instr) == 0 ||
             nir_intrinsic_cluster_size(instr) >= 32);
      switch (nir_intrinsic_reduction_op(instr)) {
      case nir_op_iadd:
      case nir_op_fadd:
         P(ctx, "simd_sum(");
         break;
      case nir_op_imul:
      case nir_op_fmul:
         P(ctx, "simd_product(");
         break;
      case nir_op_imin:
      case nir_op_umin:
      case nir_op_fmin:
         P(ctx, "simd_min(");
         break;
      case nir_op_imax:
      case nir_op_umax:
      case nir_op_fmax:
         P(ctx, "simd_max(");
         break;
      case nir_op_iand:
         P(ctx, "simd_and(");
         break;
      case nir_op_ior:
         P(ctx, "simd_or(");
         break;
      case nir_op_ixor:
         P(ctx, "simd_xor(");
         break;
      default:
         UNREACHABLE("Bad reduction op");
      }

      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ");\n");
      break;
   case nir_intrinsic_store_clip_distance_kk:
      P_IND(ctx, "out.gl_ClipDistance[%d] = ", nir_intrinsic_base(instr));
      src_to_msl(ctx, &instr->src[0]);
      P(ctx, ";\n");
      break;
   case nir_intrinsic_load_ro_sink_address_poly:
      /* Point to NULL, not really used currently */
      P(ctx, "0x0;\n");
      break;
   default:
      P_IND(ctx, "Unknown intrinsic %s\n", info->name);
   }
   if (guarded) {
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
   }
}

static nir_src *
nir_tex_get_src(struct nir_tex_instr *tex, nir_tex_src_type type)
{
   int idx = nir_tex_instr_src_index(tex, type);
   if (idx == -1)
      return NULL;
   return &tex->src[idx].src;
}

static void
tex_coord_swizzle(struct nir_to_msl_ctx *ctx, nir_tex_instr *tex)
{
   texture_src_coord_swizzle(ctx, nir_tex_get_src(tex, nir_tex_src_coord),
                             tex->coord_components, false, tex->is_array);
}

static void tex_to_msl(struct nir_to_msl_ctx *ctx, nir_tex_instr *tex);

#include "kk-sampler-helpers-msl.h"

static void
tex_to_msl(struct nir_to_msl_ctx *ctx, nir_tex_instr *tex)
{
   if (kk_sample_emit_call(ctx, tex)) return;
   nir_src *texhandle = nir_tex_get_src(tex, nir_tex_src_texture_handle);
   nir_src *sampler = nir_tex_get_src(tex, nir_tex_src_sampler_handle);
   // Projectors have to be lowered away to regular arithmetic
   assert(!nir_tex_get_src(tex, nir_tex_src_projector));

   bool sparse = msl_def_has_sparse_residency(ctx, &tex->def);
   if (sparse) {
      P_IND(ctx, "auto sparse%d = ", tex->def.index);
   } else {
      msl_def_assigned(ctx, &tex->def);
      P_IND(ctx, "t%d = ", tex->def.index);
   }

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd: {
      nir_src *bias = nir_tex_get_src(tex, nir_tex_src_bias);
      nir_src *lod = nir_tex_get_src(tex, nir_tex_src_lod);
      nir_src *ddx = nir_tex_get_src(tex, nir_tex_src_ddx);
      nir_src *ddy = nir_tex_get_src(tex, nir_tex_src_ddy);
      nir_src *min_lod_clamp = nir_tex_get_src(tex, nir_tex_src_min_lod);
      nir_src *offset = nir_tex_get_src(tex, nir_tex_src_offset);
      nir_src *comparator = nir_tex_get_src(tex, nir_tex_src_comparator);
      src_to_msl(ctx, texhandle);
      if (comparator) {
         P(ctx, sparse ? ".sparse_sample_compare(" : ".sample_compare(");
      } else {
         P(ctx, sparse ? ".sparse_sample(" : ".sample(");
      }
      src_to_msl(ctx, sampler);
      P(ctx, ", ");
      tex_coord_swizzle(ctx, tex);
      if (comparator) {
         P(ctx, ", ");
         src_to_msl(ctx, comparator);
      }
      if (bias) {
         P(ctx, ", bias(");
         src_to_msl(ctx, bias);
         P(ctx, ")");
      }
      if (lod) {
         P(ctx, ", level(");
         src_to_msl(ctx, lod);
         P(ctx, ")");
      }
      /* Metal has no cube sample() overload that takes both level() and
       * min_lod_clamp(), so a native cube LOD carries the minimum LOD in its
       * level, as the sampler helpers do. */
      bool min_lod_in_level = false;
      if (ddx && (tex->backend_flags & KK_SAMPLE_NATIVE_CUBE_LOD)) {
         min_lod_in_level = min_lod_clamp != NULL;
         P(ctx, min_lod_in_level ? ", level(max(float(" : ", level(");
         src_to_msl(ctx, nir_tex_get_src(tex, nir_tex_src_backend2));
         if (min_lod_in_level) {
            P(ctx, ".x), float(");
            src_to_msl(ctx, min_lod_clamp);
            P(ctx, ")))");
         } else {
            P(ctx, ".x)");
         }
      } else if (ddx) {
         P(ctx, ", gradient%s(", texture_dim(tex->sampler_dim));
         src_to_msl(ctx, ddx);
         P(ctx, ", ");
         src_to_msl(ctx, ddy);
         P(ctx, ")");
      }
      if (min_lod_clamp && !min_lod_in_level) {
         P(ctx, ", min_lod_clamp(");
         src_to_msl(ctx, min_lod_clamp);
         P(ctx, ")");
      }
      if (offset) {
         P(ctx, ", ");
         src_to_msl(ctx, offset);
      }
      P(ctx, ");\n");
      break;
   }
   case nir_texop_txf: {
      src_to_msl(ctx, texhandle);
      P(ctx, sparse ? ".sparse_read(" : ".read(");
      tex_coord_swizzle(ctx, tex);
      nir_src *lod = nir_tex_get_src(tex, nir_tex_src_lod);
      if (lod) {
         P(ctx, ", ");
         src_to_msl(ctx, lod);
      }
      P(ctx, ");\n");
      break;
   }
   case nir_texop_txf_ms:
      src_to_msl(ctx, texhandle);
      P(ctx, ".read(");
      tex_coord_swizzle(ctx, tex);
      P(ctx, ", ");
      src_to_msl(ctx, nir_tex_get_src(tex, nir_tex_src_ms_index));
      P(ctx, ");\n");
      break;
   case nir_texop_txs: {
      nir_src *lod = nir_tex_get_src(tex, nir_tex_src_lod);
      if (tex->def.num_components > 1u) {
         P(ctx, "%s%d(", tex_type_name(tex->dest_type),
           tex->def.num_components);
      } else {
         P(ctx, "%s(", tex_type_name(tex->dest_type));
      }
      src_to_msl(ctx, texhandle);
      P(ctx, ".get_width(")
      if (lod && tex->sampler_dim != GLSL_SAMPLER_DIM_MS &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
         src_to_msl(ctx, lod);
      P(ctx, ")");
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF) {
         P(ctx, ", ");
         src_to_msl(ctx, texhandle);
         P(ctx, ".get_height(");
         if (lod && tex->sampler_dim != GLSL_SAMPLER_DIM_MS &&
             tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
            src_to_msl(ctx, lod);
         P(ctx, ")");
      }
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D) {
         P(ctx, ", ");
         src_to_msl(ctx, texhandle);
         P(ctx, ".get_depth(");
         if (lod)
            src_to_msl(ctx, lod);
         P(ctx, ")");
      }
      if (tex->is_array) {
         P(ctx, ", ");
         src_to_msl(ctx, texhandle);
         P(ctx, ".get_array_size()");
      }
      P(ctx, ");\n")
      break;
   }
   case nir_texop_query_levels:
      src_to_msl(ctx, texhandle);
      P(ctx, ".get_num_mip_levels();\n");
      break;
   case nir_texop_tg4: {
      nir_src *offset = nir_tex_get_src(tex, nir_tex_src_offset);
      nir_src *comparator = nir_tex_get_src(tex, nir_tex_src_comparator);
      src_to_msl(ctx, texhandle);
      if (comparator) {
         P(ctx, sparse ? ".sparse_gather_compare(" : ".gather_compare(");
      } else {
         P(ctx, sparse ? ".sparse_gather(" : ".gather(");
      }
      src_to_msl(ctx, sampler);
      P(ctx, ", ");
      tex_coord_swizzle(ctx, tex);
      if (comparator) {
         P(ctx, ", ");
         src_to_msl(ctx, comparator);
      }

      /* SPIR-V does not allow offsets for cube samplers (neither does MSL).
       * nir_opt_constant_folding will remove offsets that are 0, so we need to
       * add them here. */
      if (offset) {
         P(ctx, ", ");
         src_to_msl(ctx, offset);
      } else if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE) {
         P(ctx, ", int2(0)");
      }

      /* Non-depth textures require component */
      if (!comparator) {
         P(ctx, ", component::%c", "xyzw"[tex->component]);
      }

      P(ctx, ");\n");
      break;
   }

   case nir_texop_texture_samples:
      src_to_msl(ctx, texhandle);
      P(ctx, ".get_num_samples();\n");
      break;
   case nir_texop_lod: {
      /* Descriptor lowering routes all unsupported native queries through
       * kk_sample's gradient/metadata fallback, including immutable samplers.
       * Do not emit an unavailable builtin for an unlowered query. */
      if (!ctx->native_query_texture_lod)
         UNREACHABLE("LOD query requires the sampler helper fallback");
      nir_src *coord = nir_tex_get_src(tex, nir_tex_src_coord);
      nir_src *bias = nir_tex_get_src(tex, nir_tex_src_bias);
      nir_src *min = nir_tex_get_src(tex, nir_tex_src_min_lod);
      nir_src *max = nir_tex_get_src(tex, nir_tex_src_max_lod_kk);
      /* Delegate the mip layer clamping to Metal, then apply bias and clamp
       * again to ensure we are within expected LOD. */
      P(ctx, "float2(clamp(")
      src_to_msl(ctx, texhandle);
      P(ctx, ".calculate_clamped_lod(");
      src_to_msl(ctx, sampler);
      P(ctx, ", ");
      src_to_msl(ctx, coord);
      P(ctx, ")");
      if (bias) {
         P(ctx, " + ");
         src_to_msl(ctx, bias);
      }
      P(ctx, ", ");
      src_to_msl(ctx, min);
      P(ctx, ", ");
      src_to_msl(ctx, max);
      P(ctx, "), ");
      src_to_msl(ctx, texhandle);
      P(ctx, ".calculate_unclamped_lod(");
      src_to_msl(ctx, sampler);
      P(ctx, ", ");
      src_to_msl(ctx, coord);
      P(ctx, ")");
      P(ctx, ");\n");
      break;
   }
   default:
      assert(!"Unsupported texture op");
   }
   if (sparse) {
      P_IND(ctx, "t%d = sparse%d.value();\n", tex->def.index, tex->def.index);
   }
}

static void
jump_instr_to_msl(struct nir_to_msl_ctx *ctx, nir_jump_instr *jump)
{
   switch (jump->type) {
   case nir_jump_halt:
      if (ctx->shader->info.stage == MESA_SHADER_TASK ||
          mesa_shader_stage_is_rt(ctx->shader->info.stage)) {
         P_IND(ctx, "return;\n");
         break;
      }
      FALLTHROUGH;
   case nir_jump_abort:
      P_IND(ctx, "TODO: halt/abort\n");
      assert(!"Unimplemented");
      break;
   case nir_jump_break:
      /* KK_WORKAROUND_9 */
      if (ctx->disabled_workarounds & BITFIELD64_BIT(9)) {
         P_IND(ctx, "break;\n");
      } else {
         P_IND(ctx, "if ((ulong)simd_active_threads_mask()) break;\n");
      }
      break;
   case nir_jump_continue:
      P_IND(ctx, "continue;\n");
      break;
   case nir_jump_return:
      if ((ctx->current_function && !ctx->current_function->is_entrypoint) ||
          mesa_shader_stage_is_rt(ctx->shader->info.stage)) {
         P_IND(ctx, "return;\n");
         break;
      }
      assert(!"functions should have been inlined by now");
      break;
   case nir_jump_goto:
   case nir_jump_goto_if:
      assert(!"Unstructured control flow not supported");
      break;
   }
}

#include "kosmickrisp-float-controls.h"

static const char *
alu_fp_math_mode_pragma(struct nir_to_msl_ctx *ctx, const nir_alu_instr *alu)
{
   unsigned fp_math_ctrl = alu->fp_math_ctrl;

   /* TODO_KOSMICKRISP Investigate why bcsel do not have inf nan preserve */
   if (alu->op == nir_op_bcsel) {
      for (unsigned i = 0; i < 3; i++) {
         const nir_instr *parent = nir_def_instr(alu->src[i].src.ssa);
         if (parent->type == nir_instr_type_alu) {
            const nir_alu_instr *src_alu = nir_instr_as_alu(parent);
            fp_math_ctrl |= src_alu->fp_math_ctrl;
         }
      }
   }

   /* KK_WORKAROUND_14 Since comparison operations must always preserve NANs,
    * this is always applied */
   if (!(ctx->disabled_workarounds & BITFIELD64_BIT(14))) {
      bool is_min_max_sz = (alu->op == nir_op_fmin || alu->op == nir_op_fmax) &&
                           (fp_math_ctrl & nir_fp_preserve_signed_zero);
      if (is_min_max_sz || nir_alu_instr_is_comparison(alu))
         return "safe";
   }

   if (fp_math_ctrl & (nir_fp_no_contract | nir_fp_no_reassoc))
      return "safe";

   /* TODO_KOSMICKRISP nir_fp_preserve_signed_zero should be preserved even if
    * fast math, but we are just being overly cautious here, probably not
    * needed. */
   if (fp_math_ctrl & (nir_fp_preserve_inf | nir_fp_preserve_nan |
                       nir_fp_preserve_signed_zero))
      return "relaxed";
   return NULL;
}

/* ALU statements print inside a scope that sets their floating-point math
 * mode; consecutive statements with the same mode share the scope. Any other
 * printed statement and the end of a block close it. */
static void
msl_set_math_mode(struct nir_to_msl_ctx *ctx, const char *mode)
{
   const char *open = ctx->open_math_mode;
   if (open == mode || (open && mode && !strcmp(open, mode)))
      return;
   if (open)
      P_IND(ctx, "}\n");
   if (mode) {
      P_IND(ctx, "{\n");
      P_IND(ctx, "#pragma METAL fp math_mode(%s)\n", mode);
   }
   ctx->open_math_mode = mode;
}

static bool
instr_prints_nothing(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_deref:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_reg;
   default:
      return false;
   }
}

static void
instr_to_msl(struct nir_to_msl_ctx *ctx, nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu && !instr_prints_nothing(instr))
      msl_set_math_mode(ctx, NULL);
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      msl_set_math_mode(ctx, alu_fp_math_mode_pragma(ctx, alu));
      P_IND(ctx, "t%d = ", alu->def.index);
      alu_to_msl(ctx, alu);
      P(ctx, ";\n");
      break;
   }
   case nir_instr_type_deref:
      /* Raw helper return pointers are printed at their uses. */
      assert(nir_instr_as_deref(instr)->modes == nir_var_function_temp);
      break;
   case nir_instr_type_call: {
      nir_call_instr *call = nir_instr_as_call(instr);
      assert(call->callee->dont_inline);
      P_IND(ctx, "%s(", call->callee->name);
      for (unsigned i = 0; i < call->num_params; ++i) {
         if (i) P(ctx, ", ");
         const nir_parameter *param = &call->callee->params[i];
         const char *type = param->is_return ? NULL :
            msl_uint_type(param->bit_size, param->num_components);
         /* Arguments already printed with the parameter type need no
          * conversion. Booleans cannot be reinterpreted with as_type. */
         if (type && msl_printed_type_for_src(ctx->types, &call->params[i],
                                              param->num_components) == type)
            type = NULL;
         if (type)
            P(ctx, param->bit_size == 1 ? "%s(" : "as_type<%s>(", type);
         src_to_msl(ctx, &call->params[i]);
         if (type) P(ctx, ")");
      }
      P(ctx, ");\n");
      break;
   }
   case nir_instr_type_cmat_call:
      assert(!"We should have inlined all functions by now");
      break;
   case nir_instr_type_tex:
      tex_to_msl(ctx, nir_instr_as_tex(instr));
      break;
   case nir_instr_type_intrinsic:
      intrinsic_to_msl(ctx, nir_instr_as_intrinsic(instr));
      break;
   case nir_instr_type_load_const:
      // consts get inlined into their uses
      break;
   case nir_instr_type_jump:
      jump_instr_to_msl(ctx, nir_instr_as_jump(instr));
      break;
   case nir_instr_type_undef:
      // undefs get inlined into their uses (and we shouldn't see them hopefully)
      break;
   case nir_instr_type_phi:
      assert(!"NIR should be taken out of SSA");
      break;
   }
}

static void cf_node_to_metal(struct nir_to_msl_ctx *ctx, nir_cf_node *node);

/* Metal's parser rejects more than 256 nested brackets. ALU sources already
 * name temporaries, so only structured control flow nests that deep, as in
 * long selection ladders. Past MSL_MAX_SELECTION_NESTING, a selection keeps
 * its predicates in named booleans and emits its arms as sibling blocks
 * guarded by them. Conditions are captured before either arm runs, and no
 * instruction or memory operation is speculated. Loops stay intact, so break
 * and continue keep their targets. */
#define MSL_MAX_SELECTION_NESTING 128

static void guarded_cf_list_to_metal(struct nir_to_msl_ctx *ctx,
                                     struct exec_list *list, unsigned guard);

static void
guarded_if_to_metal(struct nir_to_msl_ctx *ctx, nir_if *ifnode, unsigned guard)
{
   const unsigned then_guard = ++ctx->next_cf_predicate;
   P_IND(ctx, "bool cf%u = ", then_guard);
   if (guard)
      P(ctx, "cf%u && ", guard);
   P(ctx, "bool(");
   src_to_msl(ctx, &ifnode->condition);
   P(ctx, ");\n");

   unsigned else_guard = 0;
   if (!nir_cf_list_is_empty_block(&ifnode->else_list)) {
      else_guard = ++ctx->next_cf_predicate;
      P_IND(ctx, "bool cf%u = ", else_guard);
      if (guard)
         P(ctx, "cf%u && ", guard);
      P(ctx, "!cf%u;\n", then_guard);
   }

   guarded_cf_list_to_metal(ctx, &ifnode->then_list, then_guard);
   if (else_guard)
      guarded_cf_list_to_metal(ctx, &ifnode->else_list, else_guard);
}

static void
guarded_cf_list_to_metal(struct nir_to_msl_ctx *ctx, struct exec_list *list,
                         unsigned guard)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         guarded_if_to_metal(ctx, nir_cf_node_as_if(node), guard);
         continue;
      }
      if (node->type == nir_cf_node_block &&
          exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list))
         continue;
      P_IND(ctx, "if (cf%u) {\n", guard);
      ctx->indentlevel++;
      cf_node_to_metal(ctx, node);
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
   }
}

static void
cf_node_to_metal(struct nir_to_msl_ctx *ctx, nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         instr_to_msl(ctx, instr);
      }
      msl_set_math_mode(ctx, NULL);
      break;
   }
   case nir_cf_node_if: {
      nir_if *ifnode = nir_cf_node_as_if(node);
      if (ctx->indentlevel >= MSL_MAX_SELECTION_NESTING) {
         guarded_if_to_metal(ctx, ifnode, 0);
         break;
      }
      P_IND(ctx, "if (");
      src_to_msl(ctx, &ifnode->condition);
      P(ctx, ") {\n");
      ctx->indentlevel++;
      foreach_list_typed(nir_cf_node, node, node, &ifnode->then_list) {
         cf_node_to_metal(ctx, node);
      }
      ctx->indentlevel--;
      if (!nir_cf_list_is_empty_block(&ifnode->else_list)) {
         P_IND(ctx, "} else {\n");
         ctx->indentlevel++;
         foreach_list_typed(nir_cf_node, node, node, &ifnode->else_list) {
            cf_node_to_metal(ctx, node);
         }
         ctx->indentlevel--;
      }
      P_IND(ctx, "}\n");
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      assert(!nir_loop_has_continue_construct(loop));
      /* KK_WORKAROUND_2 */
      if (ctx->disabled_workarounds & BITFIELD64_BIT(2)) {
         P_IND(ctx, "while (true) {\n");
      } else {
         P_IND(ctx,
               "for (uint64_t no_crash = 0u; no_crash < %" PRIu64
               "; ++no_crash) {\n",
               UINT64_MAX);
      }
      ctx->indentlevel++;
      foreach_list_typed(nir_cf_node, node, node, &loop->body) {
         cf_node_to_metal(ctx, node);
      }
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
      break;
   }
   case nir_cf_node_function:
      assert(!"All functions are supposed to be inlined");
   }
}

static void
emit_tile_writes(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   static const char *types[] = {NULL, "float", "uint", "int"};
   for (uint32_t i = 0; i < MAX_DRAW_BUFFERS; i++) {
      uint32_t location = FRAG_RESULT_DATA0 + i;
      if (!ctx->tile_rt_kind[i] ||
          !(shader->info.outputs_written & BITFIELD64_BIT(location)))
         continue;
      const char *t = types[ctx->tile_rt_kind[i]];
      unsigned n = ctx->outputs_info[location].num_components;
      const char *pad = n == 1 ? ", 0, 0, 1" : n == 2 ? ", 0, 1" : n == 3 ? ", 1" : "";
      P_IND(ctx, "{\n");
      ctx->indentlevel++;
      P_IND(ctx,
            "texture2d_array<%s, access::write> kk_t = *(constant "
            "texture2d_array<%s, access::write>*)((ulong)&buf0.contents[0] + %uu);\n",
            t, t, ctx->tile_outputs_offset + i * 8u);
      P_IND(ctx, "if (kk_gid.x < kk_t.get_width() && kk_gid.y < kk_t.get_height())\n");
      P_IND(ctx, "    kk_t.write(%s4(out.%s%s), kk_gid, kk_layer);\n", t,
            msl_fs_output_name(location), pad);
      ctx->indentlevel--;
      P_IND(ctx, "}\n");
   }
}

static void
emit_output_return(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   if (ctx->tile_function) {
      emit_tile_writes(ctx, shader);
      return;
   }
   if (shader->info.stage == MESA_SHADER_VERTEX ||
       shader->info.stage == MESA_SHADER_FRAGMENT)
      P_IND(ctx, "return out;\n");
}

static void
rename_main_entrypoint(struct nir_shader *nir)
{
   /* Rename entrypoint to avoid MSL limitations after we've removed all others.
    * We don't really care what it's named as long as it's not "main"
    */
   if (mesa_shader_stage_is_rt(nir->info.stage))
      return;
   const char *entrypoint_name = "main_entrypoint";
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
   struct nir_function *function = entrypoint->function;
   ralloc_free((void *)function->name);
   function->name = ralloc_strdup(function, entrypoint_name);
}

#include "kk_soft_fp64.h"

static bool
kk_scalarize_filter(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   return true;
}

static bool
msl_soft_fp64_helper(const nir_function *function)
{
   return function->dont_inline && function->name &&
          strncmp(function->name, "__kk_fp64_", 10) == 0;
}

#include "kk_register_arrays.h"

void
msl_preprocess_nir_with(struct nir_shader *nir, bool register_arrays)
{
   /* First, inline away all the functions. Derived programs run this again
    * on a clone; the software binary64 helpers an earlier run outlined stay
    * functions, so they are hidden from the inliner and kept. */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   struct util_dynarray outlined;
   util_dynarray_init(&outlined, NULL);
   nir_foreach_function(function, nir) {
      if (function->impl && msl_soft_fp64_helper(function)) {
         util_dynarray_append(&outlined, function->impl);
         function->impl = NULL;
      }
   }
   NIR_PASS(_, nir, nir_inline_functions);
   util_dynarray_foreach(&outlined, nir_function_impl *, impl)
      (*impl)->function->impl = *impl;
   util_dynarray_fini(&outlined);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_foreach_function_safe(function, nir) {
      if (!function->is_entrypoint && !msl_soft_fp64_helper(function))
         exec_node_remove(&function->node);
   }

   /* nir_lower_io_to_temporaries is required before nir_lower_blend since the
    * blending pass sinks writes to the end of the block where we may have a
    * jump, which is illegal.
    */
   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir), nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   kk_lower_matrix_tile(nir);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, nir_lower_continue_constructs);

   NIR_PASS(_, nir, nir_shader_instructions_pass, kk_lower_mixed_float_dot,
            nir_metadata_control_flow, NULL);

   if (kk_fp32_preserve(nir))
      NIR_PASS(_, nir, nir_shader_instructions_pass, kk_fp32_preserve_prepare, nir_metadata_control_flow, NULL);
   kk_soft_fp64_lower(nir);
   NIR_PASS(_, nir, nir_lower_frexp);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   /* SPIR-V passes a combined image/sampler to a function by value: it packs
    * the image and sampler derefs into a vec2 stored through a function_temp.
    * The common runtime folds this away after inlining, but the temp survives
    * into the driver (it never runs vars_to_ssa). The vars_to_ssa above then
    * promotes it and re-exposes deref_cast(mov(vec2(deref,deref).<comp>)),
    * where the cast no longer sits on a deref, so the descriptor-aware passes
    * (ycbcr, descriptors) can't recover the variable via nir_src_as_deref().
    * Refold the packing so the casts rest on the source derefs again. */
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);

   nir_move_options move_all = nir_move_const_undef | nir_move_load_ubo |
                               nir_move_load_input | nir_move_load_frag_coord |
                               nir_move_comparisons | nir_move_copies |
                               nir_move_load_ssbo | nir_move_alu;
   NIR_PASS(_, nir, nir_opt_sink, move_all);
   NIR_PASS(_, nir, nir_opt_move, move_all);

   /* lower_system_values needs to go before is_helper_invocation since it will
    * generate discards. */
   NIR_PASS(_, nir, nir_lower_system_values);

   /* nir_lower_vars_to_ssa may remove instructions due to undef values such as
    * store from an undef image sample. Fixes VVL test
    * PositiveShaderImageAccess.UndefImage */
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_memcpy);

   NIR_PASS(_, nir, nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, kk_scalarize_filter, NULL);

   NIR_PASS(_, nir, nir_opt_large_constants, glsl_get_natural_size_align_bytes,
            32);

   if (register_arrays)
      NIR_PASS(_, nir, kk_register_arrays);

   /* If we do 256 here MSL compiler crashes with
    * dEQP-VK.graphicsfuzz.stable-binarysearch-tree-nested-if-and-conditional */
   NIR_PASS(_, nir, nir_lower_vars_to_scratch, 32,
            glsl_get_natural_size_align_bytes, glsl_get_word_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out,
            UINT32_MAX);

   msl_nir_lower_subgroups(nir);
}

#include "kk_helper_side_effects.h"

static nir_mem_access_size_align
kk_mem_access_size_align(UNUSED nir_intrinsic_op intrin, uint8_t bytes,
                         uint8_t bit_size, uint32_t align_mul,
                         uint32_t align_offset, UNUSED bool offset_is_const,
                         enum gl_access_qualifier access,
                         UNUSED const void *cb_data)
{
   const unsigned align = nir_combined_align(align_mul, align_offset);
   /* Atomic loads/stores retain the full-width atomic implementation. */
   if (!(access & ACCESS_ATOMIC))
      bit_size = MIN2(bit_size / 8, align) * 8;

   return (nir_mem_access_size_align){
      .num_components = MIN2(bytes / (bit_size / 8), 4),
      .bit_size = bit_size,
      .align = MIN2(bit_size / 8, align),
      .shift = nir_mem_access_shift_method_scalar,
   };
}

/* A surviving MSL loop can carry a 64-bit guard on every iteration
 * (KK_WORKAROUND_2). After scalarization and loop simplification we can
 * identify short texture loops that were too expensive to unroll early.
 * Only request one level, to bound growth in nested searches. */
static bool
msl_unroll_texture_loops(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_loop_analysis,
                        nir->options->force_indirect_unrolling,
                        (int)nir->options->force_indirect_unrolling_sampler);
   bool found = false;
   nir_foreach_block(block, impl) {
      nir_loop *loop = nir_block_get_following_loop(block);
      if (!loop || loop->control != nir_loop_control_none)
         continue;

      nir_loop_info *info = loop->info;
      if (!info->exact_trip_count_known || !info->limiting_terminator ||
          info->complex_loop || !info->max_trip_count ||
          info->max_trip_count > nir->options->max_unroll_iterations ||
          info->instr_cost > 64)
         continue;

      bool sampled = false;
      nir_foreach_block_in_cf_node(body, &loop->cf_node) {
         if (nir_block_get_following_loop(body)) {
            sampled = false;
            break;
         }
         nir_foreach_instr(instr, body) {
            if (instr->type == nir_instr_type_tex)
               sampled = true;
         }
      }
      if (sampled) {
         /* Reuse NIR's unroller and its iteration limit. Leave the
          * shader's explicit loop controls alone. */
         info->force_unroll = true;
         found = true;
      }
   }
   return found && nir_opt_loop_unroll(nir);
}

bool
msl_optimize_nir(struct nir_shader *nir)
{
   bool progress;
   bool try_unroll = nir->info.stage == MESA_SHADER_COMPUTE;
   const nir_lower_mem_access_bit_sizes_options memory_options = {
      .callback = kk_mem_access_size_align,
      .modes = nir_var_mem_global | nir_var_mem_constant,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &memory_options);
   NIR_PASS(_, nir, nir_lower_int64);
   do {
      progress = false;

      NIR_PASS(progress, nir, nir_split_struct_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_lower_var_copies);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      if (nir->info.stage == MESA_SHADER_COMPUTE &&
          nir->info.cs.has_cooperative_matrix)
         NIR_PASS(progress, nir, nir_lower_phis_to_scalar, kk_matrix_phi_width, NULL);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);
      NIR_PASS(progress, nir, nir_opt_combine_stores, nir_var_all);
      NIR_PASS(progress, nir, nir_remove_dead_variables, nir_var_function_temp,
               NULL);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_licm, NULL);
      NIR_PASS(progress, nir, nir_lower_pack);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, kk_scalarize_filter,
               NULL);

      /* Run once at the fixed point. Unrolling exposes constant conditions
       * which need the regular cleanup passes before MSL type inference. */
      if (!progress && try_unroll) {
         try_unroll = false;
         NIR_PASS(progress, nir, msl_unroll_texture_loops);
      }
   } while (progress);
   /* nir_opt_shrink_stores needs to go after nir_opt_remove_phis since
    * writes may be dependent on phis. We could have a situation such that the
    * stored vector can be (valid,undef,undef,undef) or
    * (undef,undef,undef,undef). After nir_opt_remove_phis this gets optimized
    * to a single store for x, and nir_opt_shrink_stores will correctly reduce
    * the store. */
   /* Share the fragment info walk with the caller: early API shader info can
    * predate discards inserted by line, cull and sample-mask lowering. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (kk_nir_lower_helper_side_effects(nir))
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   }
   NIR_PASS(_, nir, nir_opt_shrink_stores, false);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, msl_nir_lower_algebraic_late);
   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   /* Register loads are inlined into their uses by the MSL emitter. Keep
    * their snapshot copies after any pass that propagates moves. */
   NIR_PASS(_, nir, nir_trivialize_registers);

   return progress;
}

static bool
lower_ballot(nir_builder *b, nir_intrinsic_instr *intrin, void *_unused)
{
   if (intrin->intrinsic != nir_intrinsic_ballot)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *invocation = nir_load_subgroup_invocation(b);
   nir_def *mask = nir_ishl(b, nir_b2i32(b, intrin->src[0].ssa), invocation);
   nir_def *reduce = nir_reduce(b, mask, .reduction_op = nir_op_ior);
   nir_def_rewrite_uses(&intrin->def, reduce);

   return true;
}

void
msl_preprocess_nir_workarounds(struct nir_shader *nir,
                               uint64_t disabled_workarounds)
{
   /* KK_WORKAROUND_3 */
   if (!(disabled_workarounds & BITFIELD64_BIT(3))) {
      const nir_lower_subgroups_options subgroups_options = {
         .subgroup_size = 32,
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_vote = true,
         .lower_quad_vote = true,
      };
      NIR_PASS(_, nir, nir_lower_subgroups, &subgroups_options);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_ballot,
               nir_metadata_control_flow, NULL);
   }
}

static void
kk_mesh_init_msl_info(struct nir_to_msl_ctx *ctx,
                      const struct nir_to_msl_options *options)
{
   static const struct kk_mesh_msl_options defaults;
   const struct kk_mesh_msl_options *mesh = options->mesh ? options->mesh : &defaults;
   ctx->mesh = (struct kk_mesh_msl_info) {
      .queries = mesh->queries,
      .view_mask = mesh->view_mask,
      .view_index_offset = mesh->view_index_offset,
      .flat_heap = mesh->flat_heap,
      .projected_basis = mesh->projected_basis,
      .flat_heap_offset = mesh->flat_heap_offset,
      .provoking_last = mesh->provoking_last,
      .provoking_dynamic = mesh->provoking_dynamic,
      .provoking_offset = mesh->provoking_offset,
      .point_reader = mesh->point_reader,
   };
   ctx->uses_per_draw_data = ctx->mesh.flat_heap || ctx->mesh.view_mask ||
      ctx->mesh.provoking_dynamic || msl_gather_uses_per_draw_data(ctx->shader);
}

static void
msl_gather_info(struct nir_to_msl_ctx *ctx, struct nir_to_msl_options *options)
{
   ctx->types = msl_infer_types(ctx);

   /* TODO_KOSMICKRISP
    * Reindex blocks and ssa. This allows us to optimize things we don't at the
    * moment. */
   nir_foreach_function_impl(function_impl, ctx->shader) {
      nir_index_blocks(function_impl);
      nir_index_ssa_defs(function_impl);
      nir_function_impl_index_vars(function_impl);
   }

   switch (ctx->shader->info.stage) {
   case MESA_SHADER_TASK:
      kk_mesh_init_msl_info(ctx, options);
      break;
   case MESA_SHADER_MESH:
      kk_mesh_init_msl_info(ctx, options);
      goto gather_io;
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_FRAGMENT:
      ctx->uses_per_draw_data = msl_gather_uses_per_draw_data(ctx->shader);
   gather_io:
      msl_gather_io_info(ctx, ctx->inputs_info, ctx->outputs_info);

      if (ctx->shader->info.stage == MESA_SHADER_FRAGMENT) {
         /* Metal does not have a system value for sample position but an
          * entrypoint "get_sample_position" that take the sample index aka
          * sample id. Ensure we have the required system values present. */
         if (BITSET_TEST(ctx->shader->info.system_values_read,
                         SYSTEM_VALUE_SAMPLE_POS)) {
            BITSET_CLEAR(ctx->shader->info.system_values_read,
                         SYSTEM_VALUE_SAMPLE_POS);
            BITSET_SET(ctx->shader->info.system_values_read,
                       SYSTEM_VALUE_SAMPLE_ID);
         }

         /* In Metal this is a function call. */
         BITSET_CLEAR(ctx->shader->info.system_values_read,
                      SYSTEM_VALUE_HELPER_INVOCATION);

         /* Metal's sample mask has all the bits when we only care about the bit
          * the fragment was generated for. This is why we need to compute it
          * using sample id. */
         if (BITSET_TEST(ctx->shader->info.system_values_read,
                         SYSTEM_VALUE_SAMPLE_MASK_IN) &&
             (!(ctx->shader->info.fs.pixel_interlock_ordered ||
                ctx->shader->info.fs.pixel_interlock_unordered) ||
              ctx->shader->info.fs.uses_sample_shading))
            BITSET_SET(ctx->shader->info.system_values_read,
                       SYSTEM_VALUE_SAMPLE_ID);

         for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
            uint32_t location = i + FRAG_RESULT_DATA0;
            ctx->outputs_info[location].num_components =
               options->rts_component_count[i];
         }
      }
      break;
   default:
      ctx->uses_per_draw_data = msl_gather_uses_per_draw_data(ctx->shader);
      break;
   }
}

static void
predeclare_ssa_values(struct nir_to_msl_ctx *ctx, nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def;
         switch (instr->type) {
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            def = &alu->def;
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_decl_reg) {
               const char *type = msl_uint_type(nir_intrinsic_bit_size(intr),
                                                nir_intrinsic_num_components(intr));
               P_IND(ctx, "%s r%u = %s(0);\n", type, intr->def.index, type);
               continue;
            }
            if (!instrinsic_needs_dest_type(intr))
               continue;
            def = &intr->def;
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            def = &tex->def;
            break;
         }
         default:
            continue;
         }
         if (msl_def_is_texture(ctx, def)) {
            P_INDENT(ctx);
            msl_emit_texture_type(ctx, nir_instr_as_intrinsic(instr));
            P(ctx, " t%u;\n", def->index);
         } else {
            const char *type = msl_type_for_def(ctx->types, def);
            if (!type)
               continue;
            if (msl_def_is_sampler(ctx, def)) {
               P_IND(ctx, "%s t%u;\n", type, def->index);
            } else if (instr->type == nir_instr_type_alu ||
                       (ctx->assigned_defs &&
                        BITSET_TEST(ctx->assigned_defs, def->index))) {
               /* The instruction assigns every component unconditionally. */
               P_IND(ctx, "%s t%u;\n", type, def->index);
            } else {
               /* Guarded, sparse and separately emitted results retain
                * their zero. */
               P_IND(ctx, "%s t%u = %s(0);\n", type, def->index, type);
            }
         }
      }
   }
}

/* Emitted as uint words rather than individual bytes to keep the
 * generated source small.
 */
static void
msl_emit_constant_data(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   if (!shader->constant_data_size)
      return;

   const uint8_t *cdata = (const uint8_t *)shader->constant_data;
   const uint32_t size = shader->constant_data_size;

   P(ctx, "constant uint constant_data[%u] = {", DIV_ROUND_UP(size, 4u));
   for (uint32_t i = 0u; i < size; i += 4u) {
      uint32_t word = 0u;
      for (uint32_t b = 0u; b < 4u && i + b < size; ++b)
         word |= (uint32_t)cdata[i + b] << (b * 8u);
      P(ctx, "%s0x%xu", i ? "," : "", word);
   }
   P(ctx, "};\n");
}

/* Prints the body before the value declarations so that declarations can
 * omit the zero for values the body assigns unconditionally. The entry
 * shader also prints its output return in the body. */
static void
msl_emit_impl(struct nir_to_msl_ctx *ctx, nir_function_impl *impl,
              nir_shader *entry)
{
   struct _mesa_string_buffer *declarations = ctx->text;
   struct _mesa_string_buffer *body = _mesa_string_buffer_create(declarations, 4096);
   BITSET_WORD *assigned = body ? rzalloc_array(body, BITSET_WORD,
                                                BITSET_WORDS(impl->ssa_alloc)) : NULL;
   if (!assigned) {
      /* Without a body buffer, every declaration keeps its zero and the
       * workarounds test the root buffer address inline. */
      bool buf0_guard = ctx->buf0_guard;
      ctx->buf0_guard = false;
      if (body)
         _mesa_string_buffer_destroy(body);
      predeclare_ssa_values(ctx, impl);
      foreach_list_typed(nir_cf_node, node, node, &impl->body)
         cf_node_to_metal(ctx, node);
      if (entry)
         emit_output_return(ctx, entry);
      ctx->buf0_guard = buf0_guard;
      return;
   }
   ctx->text = body;
   ctx->assigned_defs = assigned;
   foreach_list_typed(nir_cf_node, node, node, &impl->body)
      cf_node_to_metal(ctx, node);
   if (entry)
      emit_output_return(ctx, entry);
   ctx->text = declarations;
   if (ctx->buf0_guard_used) {
      P_IND(ctx, "const bool kk_buf0 = (ulong)&buf0.contents[0] != 0;\n");
      P_IND(ctx, "const bool kk_nobuf0 = !kk_buf0;\n");
      ctx->buf0_guard_used = false;
   }
   predeclare_ssa_values(ctx, impl);
   ctx->assigned_defs = NULL;
   _mesa_string_buffer_append_len(declarations, body->buf, body->length);
   _mesa_string_buffer_destroy(body);
}

static void
msl_helper_locals(struct nir_to_msl_ctx *ctx, nir_function_impl *impl)
{
   nir_foreach_function_temp_variable(var, impl)
      msl_local_declaration(ctx, var);
}

static void
msl_emit_helpers(struct nir_to_msl_ctx *ctx)
{
   nir_foreach_function_impl(impl, ctx->shader) {
      nir_function *function = impl->function;
      if (function->is_entrypoint) continue;
      assert(function->dont_inline);
      ctx->current_function = function;
      P(ctx, "__attribute__((noinline)) void %s(", function->name);
      for (unsigned i = 0; i < function->num_params; ++i) {
         const nir_parameter *param = &function->params[i];
         if (i) P(ctx, ", ");
         const char *type = param->is_return ? msl_local_storage_type(param->type)
                                             : msl_uint_type(param->bit_size, param->num_components);
         if (!type || (param->is_return && glsl_type_is_array(param->type))) {
            msl_fail(ctx, "helper parameter without an MSL type");
            type = "uint";
         }
         P(ctx, param->is_return ? "thread %s *p%u" : "%s p%u", type, i);
      }
      P(ctx, ")\n{\n"); ctx->indentlevel++;
      msl_helper_locals(ctx, impl);
      msl_emit_impl(ctx, impl, NULL);
      ctx->indentlevel--; P(ctx, "}\n");
   }
   ctx->current_function = nir_shader_get_entrypoint(ctx->shader)->function;
}

#include "kk_mesh_msl.h"

#include "kk_rt_msl.h"

char *
nir_to_msl(nir_shader *shader, struct nir_to_msl_options *options)
{
   if (options->raster_module != MSL_RASTER_ENTRY &&
       ((shader->info.stage != MESA_SHADER_VERTEX && shader->info.stage != MESA_SHADER_FRAGMENT) ||
        !options->raster_body_name || !options->raster_body_name[0] ||
        msl_interlock_shader(shader)))
      return ralloc_strdup(options->mem_ctx,
         "#error \"unsupported independent raster module\"\n");

   if ((options->raster_vertex_inputs || options->raster_module == MSL_RASTER_VERTEX_FETCH) &&
       (shader->info.stage != MESA_SHADER_VERTEX ||
        options->raster_module == MSL_RASTER_ENTRY ||
        !options->raster_vertex_inputs ||
        (options->raster_module == MSL_RASTER_WRAPPER &&
         (!options->raster_vertex_fetch_name || !options->raster_vertex_fetch_name[0]))))
      return ralloc_strdup(options->mem_ctx,
         "#error \"unsupported split vertex input module\"\n");

   if (options->raster_vertex_inputs) {
      uint64_t attributes = (uint64_t)options->raster_vertex_inputs << VERT_ATTRIB_GENERIC0;
      uint64_t used = options->raster_module == MSL_RASTER_VERTEX_FETCH ?
         shader->info.outputs_written : shader->info.inputs_read;
      if (used & ~attributes)
         return ralloc_strdup(options->mem_ctx,
            "#error \"split vertex interface omits an attribute\"\n");
   }

   if (options->raster_vertex_topology_wrapper &&
       (shader->info.stage != MESA_SHADER_VERTEX ||
        options->raster_module != MSL_RASTER_WRAPPER))
      return ralloc_strdup(options->mem_ctx,
         "#error \"unsupported vertex topology wrapper\"\n");

   /* Need to rename the entrypoint here since hardcoded shaders used by vk_meta
    * don't go through the preprocess step since we are the ones creating them.
    */
   rename_main_entrypoint(shader);
   kk_float_controls_lower(shader);

   /* Meta shaders can reach emission without the application optimization
    * passes. Struct temporaries become one temporary per member. Only
    * surviving deref storage needs a local declaration; dead aggregate or
    * opaque variables have no MSL storage type. */
   NIR_PASS(_, shader, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, shader, nir_remove_dead_variables, nir_var_function_temp, NULL);

   struct nir_to_msl_ctx ctx;
   memset(&ctx, 0, offsetof(struct nir_to_msl_ctx, mesh));
   ctx.shader = shader;
   ctx.interlock = msl_interlock_shader(shader);
   ctx.text = _mesa_string_buffer_create(options->mem_ctx, 1024);
   ctx.disabled_workarounds = options->disabled_workarounds;
   ctx.native_sampler_lod_bias = options->native_sampler_lod_bias;
   ctx.native_query_texture_lod = options->native_query_texture_lod;
   ctx.native_atomic64_minmax = options->native_atomic64_minmax;
   ctx.independent_interface = options->independent_interface;
   ctx.raster_vertex_inputs = options->raster_vertex_inputs;
   ctx.raster_vertex_fetch = options->raster_module == MSL_RASTER_VERTEX_FETCH;
   ctx.raster_vertex_topology_wrapper = options->raster_vertex_topology_wrapper &&
      options->raster_module == MSL_RASTER_WRAPPER;
   ctx.raster_vertex_point_size = options->raster_vertex_point_size;
   ctx.per_vertex_inputs = options->per_vertex_inputs;
   ctx.tile_function = options->tile_function;
   ctx.tile_outputs_offset = options->tile_outputs_offset;
   memcpy(ctx.tile_rt_kind, options->tile_rt_kind, sizeof(ctx.tile_rt_kind));
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   msl_interlock_prepare(shader);
   bool fp32_controls_helpers = kk_fp32_controls_lower(&ctx);
   msl_gather_info(&ctx, options);

   P(&ctx, "// Generated by Mesa compiler\n");
   if (shader->info.stage == MESA_SHADER_COMPUTE ||
       shader->info.stage == MESA_SHADER_TESS_CTRL)
      P(&ctx, "#include <metal_compute>\n");
   P(&ctx, "#include <metal_stdlib>\n");
   if (ctx.per_vertex_inputs && shader->info.stage == MESA_SHADER_FRAGMENT)
      P(&ctx, "#include <metal_vertex_value>\n");
   if (shader->info.stage == MESA_SHADER_COMPUTE && shader->info.cs.has_cooperative_matrix)
      P(&ctx, "#include <metal_simdgroup_matrix>\n");
   P(&ctx, "using namespace metal;\n");
   if (ctx.uses_sampler_emulation) {
      P(&ctx, "constant bool kk_sampler_emulation [[function_constant(%u)]];\n",
        KK_FUNCTION_CONSTANT_SAMPLER_EMULATION);
      /* Required Bool10 is supplied by the actual stage specialization.
       * The existing C8 validator rejects a descriptor missing this value. */
      P(&ctx, "constant bool kk_sampler_emulation_active = kk_sampler_emulation;\n");
      P(&ctx, "constant bool kk_non_seamless_cube_active [[function_constant(%u)]];\n",
        KK_FUNCTION_CONSTANT_NON_SEAMLESS_CUBE);
   } else if (ctx.has_sampler_helpers) {
      /* Native QueryLOD/cube corrections are base Vulkan work. They need
       * neither sampler-state specialization nor a runtime device check. */
      P(&ctx, "constant bool kk_sampler_emulation_active = false;\n");
   }
   if (ctx.uses_pipeline_statistics) {
      P(&ctx, "constant bool kk_pipeline_statistics_enabled "
              "[[function_constant(%u)]];\n",
        KK_FUNCTION_CONSTANT_PIPELINE_STATISTICS);
      P(&ctx, "constant bool kk_pipeline_statistics_active = "
              "is_function_constant_defined(kk_pipeline_statistics_enabled) ? "
              "kk_pipeline_statistics_enabled : false;\n");
   }
   if (kk_uses_float8(shader)) P(&ctx, "%s", kk_float8_msl);
   bool atomic64 = ctx.uses_atomic64 || ctx.uses_image_atomic64;
   options->uses_atomic64_locks = atomic64;
   if (atomic64) {
      P(&ctx, "constant ulong kk_atomic64_lock_table [[function_constant(%u)]];\n",
        KK_FUNCTION_CONSTANT_ATOMIC64_LOCK_TABLE);
      P(&ctx, "#define KK_NATIVE_ULONG_MINMAX %u\n", options->native_atomic64_minmax);
      P(&ctx, "%s", kk_atomic64_msl);
   }

   if (ctx.uses_image_atomic64)
      P(&ctx, "%s", ctx.native_atomic64_minmax ? kk_image_atomic64_msl
                                               : kk_image_atomic64_words_msl);
   if (fp32_controls_helpers) {
      P(&ctx, "%s", kk_fp32_preserve_msl);
      if (nir_is_denorm_flush_to_zero(shader->info.float_controls_execution_mode, 32))
         P(&ctx, "%s", kk_fp32_flush_msl);
   }

   if (shader->info.stage == MESA_SHADER_TASK || shader->info.stage == MESA_SHADER_MESH)
      P(&ctx, "%s", kk_mesh_runtime_msl);

   msl_emit_constant_data(&ctx, shader);

   msl_emit_io_blocks(&ctx, shader);
   if (options->raster_module != MSL_RASTER_WRAPPER)
      msl_emit_helpers(&ctx);
   if (ctx.has_sampler_helpers && options->raster_module != MSL_RASTER_WRAPPER)
      kk_sample_emit_helpers(&ctx);
   if (mesa_shader_stage_is_rt(shader->info.stage)) {
      kk_rt_emit_function(&ctx, impl);
   } else if (shader->info.stage == MESA_SHADER_TASK || shader->info.stage == MESA_SHADER_MESH) {
      kk_mesh_emit_functions(&ctx, impl);
   } else {
   if (options->raster_module == MSL_RASTER_WRAPPER) {
      if (ctx.raster_vertex_inputs) {
         P(&ctx, "[[visible]] VertexIn %s(\n", options->raster_vertex_fetch_name);
         emit_vertex_fetch_parameters(&ctx, shader, MSL_PARAMETER_BODY);
         P(&ctx, ");\n");
      }
      P(&ctx, "[[visible]] %s %s(\n", output_type(&ctx, false), options->raster_body_name);
      ctx.indentlevel++;
      emit_sysvals(&ctx, shader, MSL_PARAMETER_BODY);
      emit_inputs(&ctx, shader, MSL_PARAMETER_BODY);
      ctx.indentlevel--;
      P(&ctx, ");\n");
   }
   if (options->raster_module != MSL_RASTER_BODY && !ctx.tile_function &&
       shader->info.stage == MESA_SHADER_FRAGMENT && shader->info.fs.early_fragment_tests)
      P(&ctx, "[[early_fragment_tests]]\n");
   const bool visible = options->raster_module == MSL_RASTER_BODY || ctx.raster_vertex_fetch;
   P(&ctx, "%s %s %s(\n",
     visible ? "[[visible]]" : ctx.tile_function ? "kernel" :
     get_stage_string(shader->info.stage),
     output_type(&ctx, true), visible ? options->raster_body_name : get_entrypoint_name(shader));
   ctx.indentlevel++;
   enum msl_parameter_mode parameter_mode = visible ? MSL_PARAMETER_BODY : MSL_PARAMETER_ENTRY;
   emit_sysvals(&ctx, shader, parameter_mode);
   emit_inputs(&ctx, shader, parameter_mode);
   ctx.indentlevel--;
   P(&ctx, ")\n");
   P(&ctx, "{\n");
   ctx.indentlevel++;
   /* KK_WORKAROUND_19 keeps indirect-dispatch spill storage valid on M1/M2. */
   if (shader->info.stage == MESA_SHADER_COMPUTE &&
       !(ctx.disabled_workarounds & BITFIELD64_BIT(19))) {
      P_IND(&ctx, "if (buf0.contents[0] == 0xFFFFFFFFFFFFFFFFul) {\n"
                  "    kk_wa19_tg[0] = 1u;\n"
                  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                  "    *(device uint *)(buf0.contents[0]) = kk_wa19_tg[1];\n"
                  "}\n");
   }
   if (options->raster_module == MSL_RASTER_WRAPPER) {
      if (ctx.raster_vertex_inputs) {
         P_IND(&ctx, "VertexIn in = %s(\n", options->raster_vertex_fetch_name);
         emit_vertex_fetch_parameters(&ctx, shader, MSL_PARAMETER_ARGUMENT);
         P_IND(&ctx, ");\n");
      }
      if (ctx.raster_vertex_topology_wrapper) {
         P_IND(&ctx, "VertexOut value = %s(\n", options->raster_body_name);
      } else {
         P_IND(&ctx, "return %s(\n", options->raster_body_name);
      }
      ctx.indentlevel++;
      emit_sysvals(&ctx, shader, MSL_PARAMETER_ARGUMENT);
      emit_inputs(&ctx, shader, MSL_PARAMETER_ARGUMENT);
      ctx.indentlevel--;
      P_IND(&ctx, ");\n");
      if (ctx.raster_vertex_topology_wrapper)
         msl_emit_vertex_raster_copy(&ctx);
   } else {
   if (ctx.tile_function) {
      if (BITSET_TEST(shader->info.system_values_read, SYSTEM_VALUE_FRAG_COORD))
         P_IND(&ctx, "float4 gl_FragCoord = float4(float2(kk_gid) + 0.5, 0.0, 1.0);\n");
      if (BITSET_TEST(shader->info.system_values_read, SYSTEM_VALUE_LAYER_ID))
         P_IND(&ctx, "uint gl_Layer = kk_layer;\n");
   }
   msl_emit_output_var(&ctx, shader);
   emit_local_vars(&ctx, shader);
   msl_helper_locals(&ctx, impl);
   msl_interlock_locals(&ctx);
   if (shader->info.stage == MESA_SHADER_VERTEX) {
      if (BITSET_TEST(shader->info.system_values_read, SYSTEM_VALUE_SUBGROUP_SIZE))
         P_IND(&ctx, "const uint gl_SubGroupSize = 32u;\n");
      if (BITSET_TEST(shader->info.system_values_read, SYSTEM_VALUE_SUBGROUP_INVOCATION)) {
         P_IND(&ctx, "uint kk_active_lanes = (uint)(ulong)simd_active_threads_mask();\n");
         P_IND(&ctx, "uint kk_active_rank = simd_prefix_exclusive_sum(1u);\n");
         P_IND(&ctx, "uint gl_SubGroupInvocation = kk_active_rank;\n");
         /* Full and partially filled prefix waves already number physical
          * lanes by rank. Preserve the real-mask selection for sparse waves. */
         P_IND(&ctx, "if ((kk_active_lanes & (kk_active_lanes + 1u)) != 0u) {\n");
         P_IND(&ctx, "   while (kk_active_rank != 0u) { kk_active_lanes &= kk_active_lanes - 1u; --kk_active_rank; }\n");
         P_IND(&ctx, "   gl_SubGroupInvocation = ctz(kk_active_lanes);\n");
         P_IND(&ctx, "}\n");
      }
   }
   ctx.buf0_guard = true;
   msl_emit_impl(&ctx, impl, shader);
   ctx.buf0_guard = false;
   }
   ctx.indentlevel--;
   P(&ctx, "}\n");
   }
   if (shader->info.stage == MESA_SHADER_MESH && options->mesh && options->mesh->retained_strides) {
      options->mesh->retained_strides[0] = ctx.mesh.retained_vertex_stride;
      options->mesh->retained_strides[1] = ctx.mesh.retained_primitive_stride;
   }
   if (shader->info.stage == MESA_SHADER_MESH && options->mesh && options->mesh->retained_fields)
      memcpy(options->mesh->retained_fields, ctx.mesh.retained_fields, sizeof(ctx.mesh.retained_fields));
   options->requires_msl41 = ctx.requires_msl41;
   options->uses_matrix_coordinates = ctx.uses_matrix_coordinates;
   options->uses_pipeline_statistics = ctx.uses_pipeline_statistics;
   options->uses_sampler_emulation = ctx.uses_sampler_emulation;
   options->requires_sampler_emulation = ctx.requires_sampler_emulation;
   /* A construct without an MSL form, including a missing type name, yields
    * source that Metal rejects with the reason, so pipeline creation fails
    * instead of compiling a partial program. */
   if (!ctx.error && strstr(ctx.text->buf, "(null)"))
      ctx.error = "value without an MSL type";
   char *ret;
   if (ctx.error) {
      mesa_loge("KosmicKrisp: MSL translation failed: %s", ctx.error);
      ret = ralloc_asprintf(options->mem_ctx,
                            "#error \"KosmicKrisp: MSL translation failed: %s\"\n",
                            ctx.error);
   } else {
      ret = ctx.text->buf;
      /* The finished source can outlive compilation in a pipeline cache.
       * Release the capacity left by geometric growth; keep the original
       * buffer if shrinking fails. */
      size_t text_size = (size_t)ctx.text->length + 1;
      if (text_size < ctx.text->capacity) {
         char *trimmed = reralloc_size(ctx.text, ret, text_size);
         if (trimmed != NULL)
            ret = trimmed;
      }
      ralloc_steal(options->mem_ctx, ret);
   }
   if (ctx.sampler_helpers) _mesa_hash_table_destroy(ctx.sampler_helpers, NULL);
   _mesa_hash_table_destroy(ctx.types, NULL);
   ralloc_free(ctx.text);
   return ret;
}
