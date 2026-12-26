/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

/* This file primarily concerns itself with mapping from the NIR (and Vulkan)
 * model of I/O to the Metal one. */

#include "msl_private.h"
#include "nir_to_msl.h"

#include "nir_builder.h"
#include "kosmickrisp/libkk/kk_argument_table.h"

/* Mapping from alu type to Metal scalar type */
static const char *
alu_type_to_string(nir_alu_type type)
{
   switch (type) {
   case nir_type_uint8:
      return "uchar";
   case nir_type_uint16:
      return "ushort";
   case nir_type_uint32:
      return "uint";
   case nir_type_uint64:
      return "ulong";
   case nir_type_int8:
      return "char";
   case nir_type_int16:
      return "short";
   case nir_type_int32:
      return "int";
   case nir_type_int64:
      return "long";
   case nir_type_float16:
      return "half";
   case nir_type_float32:
      return "float";
   default:
      UNREACHABLE("Unsupported nir_alu_type");
   }
};

/* Type suffix for a vector of a given size. */
static const char *vector_suffixes[] = {
   [1] = "",
   [2] = "2",
   [3] = "3",
   [4] = "4",
};

/* The type names of the generated output structs */
static const char *VERTEX_OUTPUT_TYPE = "VertexOut";
static const char *FRAGMENT_OUTPUT_TYPE = "FragmentOut";

/* Mapping from NIR's varying slots to the generated struct member name */
static const struct {
   const char *name;
   bool user;
   bool scalarized;
} VARYING_SLOT_INFO[NUM_TOTAL_VARYING_SLOTS] = {
   [VARYING_SLOT_POS] = {"position"},
   [VARYING_SLOT_PNTC] = {"polygon_point_coord", .user = true},
   [VARYING_SLOT_FOGC] = {"polygon_line_coord", .user = true},
   [KK_MESH_POINT_FRONT_SLOT] = {"polygon_front_face", .user = true},
   [VARYING_SLOT_PSIZ] = {"point_size"},
   [VARYING_SLOT_PRIMITIVE_ID] = {"primitive_id"},
   [VARYING_SLOT_LAYER] = {"render_target_array_index"},
   [VARYING_SLOT_VIEWPORT] = {"viewport_array_index"},
   [VARYING_SLOT_PRIMITIVE_SHADING_RATE] = {"primitive_shading_rate", .user = true},
   [VARYING_SLOT_CLIP_DIST0] = {"clip_0", .user = true, .scalarized = true},
   [VARYING_SLOT_CLIP_DIST1] = {"clip_1", .user = true, .scalarized = true},
   [VARYING_SLOT_CULL_DIST0] = {"cull_0", .user = true, .scalarized = true},
   [VARYING_SLOT_CULL_DIST1] = {"cull_1", .user = true, .scalarized = true},
   [VARYING_SLOT_CULL_PRIMITIVE] = {"cull_primitive_0", .user = true,
                                    .scalarized = true},
   /* Using cull primitive slots to emulate cull distances in fragment shader,
    * which may extend to one varying extra (which is otherwise unused) */
   [VARYING_SLOT_CULL_PRIMITIVE + 1] = {"cull_primitive_1", .user = true,
                                        .scalarized = true},
   [VARYING_SLOT_VAR0] = {"vary_00", .user = true},
   [VARYING_SLOT_VAR1] = {"vary_01", .user = true},
   [VARYING_SLOT_VAR2] = {"vary_02", .user = true},
   [VARYING_SLOT_VAR3] = {"vary_03", .user = true},
   [VARYING_SLOT_VAR4] = {"vary_04", .user = true},
   [VARYING_SLOT_VAR5] = {"vary_05", .user = true},
   [VARYING_SLOT_VAR6] = {"vary_06", .user = true},
   [VARYING_SLOT_VAR7] = {"vary_07", .user = true},
   [VARYING_SLOT_VAR8] = {"vary_08", .user = true},
   [VARYING_SLOT_VAR9] = {"vary_09", .user = true},
   [VARYING_SLOT_VAR10] = {"vary_10", .user = true},
   [VARYING_SLOT_VAR11] = {"vary_11", .user = true},
   [VARYING_SLOT_VAR12] = {"vary_12", .user = true},
   [VARYING_SLOT_VAR13] = {"vary_13", .user = true},
   [VARYING_SLOT_VAR14] = {"vary_14", .user = true},
   [VARYING_SLOT_VAR15] = {"vary_15", .user = true},
   [VARYING_SLOT_VAR16] = {"vary_16", .user = true},
   [VARYING_SLOT_VAR17] = {"vary_17", .user = true},
   [VARYING_SLOT_VAR18] = {"vary_18", .user = true},
   [VARYING_SLOT_VAR19] = {"vary_19", .user = true},
   [VARYING_SLOT_VAR20] = {"vary_20", .user = true},
   [VARYING_SLOT_VAR21] = {"vary_21", .user = true},
   [VARYING_SLOT_VAR22] = {"vary_22", .user = true},
   [VARYING_SLOT_VAR23] = {"vary_23", .user = true},
   [VARYING_SLOT_VAR24] = {"vary_24", .user = true},
   [VARYING_SLOT_VAR25] = {"vary_25", .user = true},
   [VARYING_SLOT_VAR26] = {"vary_26", .user = true},
   [VARYING_SLOT_VAR27] = {"vary_27", .user = true},
   [VARYING_SLOT_VAR28] = {"vary_28", .user = true},
   [VARYING_SLOT_VAR29] = {"vary_29", .user = true},
   [VARYING_SLOT_VAR30] = {"vary_30", .user = true},
   [VARYING_SLOT_VAR31] = {"vary_31", .user = true},
};

static void
varying_slot_name(struct nir_to_msl_ctx *ctx, unsigned location,
                  unsigned component)
{
   if (VARYING_SLOT_INFO[location].scalarized) {
      P(ctx, "%s_%c", VARYING_SLOT_INFO[location].name, "xyzw"[component]);
   } else {
      P(ctx, "%s", VARYING_SLOT_INFO[location].name);
   }
}

static void
varying_slot_semantic(struct nir_to_msl_ctx *ctx, unsigned location,
                      unsigned component)
{
   if (VARYING_SLOT_INFO[location].user) {
      P(ctx, "[[user(");
      varying_slot_name(ctx, location, component);
      P(ctx, ")]]");
   } else {
      P(ctx, "[[");
      varying_slot_name(ctx, location, component);
      P(ctx, "]]");
   }
}

/* Mapping from NIR fragment output slot to MSL struct member name */
static const char *FS_OUTPUT_NAME[] = {
   [FRAG_RESULT_DEPTH] = "depth_out",
   [FRAG_RESULT_STENCIL] = "stencil_out",
   [FRAG_RESULT_SAMPLE_MASK] = "sample_mask_out",
   [FRAG_RESULT_DATA0] = "color_0",
   [FRAG_RESULT_DATA1] = "color_1",
   [FRAG_RESULT_DATA2] = "color_2",
   [FRAG_RESULT_DATA3] = "color_3",
   [FRAG_RESULT_DATA4] = "color_4",
   [FRAG_RESULT_DATA5] = "color_5",
   [FRAG_RESULT_DATA6] = "color_6",
   [FRAG_RESULT_DATA7] = "color_7",
};

/* Mapping from NIR fragment output slot to MSL struct member attribute */
static const char *FS_OUTPUT_SEMANTIC[] = {
   [FRAG_RESULT_DEPTH] = "", // special case, depends on depth layout
   [FRAG_RESULT_STENCIL] = "stencil", [FRAG_RESULT_SAMPLE_MASK] = "sample_mask",
   [FRAG_RESULT_DATA0] = "color(0)",  [FRAG_RESULT_DATA1] = "color(1)",
   [FRAG_RESULT_DATA2] = "color(2)",  [FRAG_RESULT_DATA3] = "color(3)",
   [FRAG_RESULT_DATA4] = "color(4)",  [FRAG_RESULT_DATA5] = "color(5)",
   [FRAG_RESULT_DATA6] = "color(6)",  [FRAG_RESULT_DATA7] = "color(7)",
};

const char *depth_layout_arg[8] = {
   [FRAG_DEPTH_LAYOUT_ANY] = "any",
   [FRAG_DEPTH_LAYOUT_GREATER] = "greater",
   [FRAG_DEPTH_LAYOUT_LESS] = "less",
   [FRAG_DEPTH_LAYOUT_UNCHANGED] = "any",
};

/* Generate the struct definition for the vertex shader return value */
static void
vs_output_block(nir_shader *shader, struct nir_to_msl_ctx *ctx,
                const char *name, bool point_size)
{
   P(ctx, "struct %s {\n", name);
   ctx->indentlevel++;
   u_foreach_bit64(location, shader->info.outputs_written) {
      if (!point_size && location == VARYING_SLOT_PSIZ)
         continue;
      struct io_slot_info info = ctx->outputs_info[location];
      bool scalarized = VARYING_SLOT_INFO[location].scalarized;
      const char *type = alu_type_to_string(info.type);
      const char *vector_suffix =
         scalarized ? "" : vector_suffixes[info.num_components];
      unsigned components = scalarized ? info.num_components : 1;
      for (int c = 0; c < components; c++) {
         P_IND(ctx, "%s%s ", type, vector_suffix);
         varying_slot_name(ctx, location, c);
         P(ctx, " ");
         varying_slot_semantic(ctx, location, c);
         P(ctx, ";\n");
      }
   }

   if (shader->info.clip_distance_array_size)
      P_IND(ctx, "float gl_ClipDistance [[clip_distance]] [%d];\n",
            shader->info.clip_distance_array_size);
   ctx->indentlevel--;
   P(ctx, "};\n");
}

static void
fs_input_interpolant(struct nir_to_msl_ctx *ctx, uint64_t location)
{
   struct io_slot_info info = ctx->inputs_info[location];
   bool scalarized = VARYING_SLOT_INFO[location].scalarized;
   const char *type = alu_type_to_string(info.type);
   const char *vector_suffix =
      scalarized ? "" : vector_suffixes[info.num_components];
   unsigned components = scalarized ? info.num_components : 1;
   const char *interp = "";
   switch (info.interpolation) {
   case INTERP_MODE_SMOOTH:
      interp = "interpolation::perspective";
      break;
   case INTERP_MODE_NOPERSPECTIVE:
      interp = "interpolation::no_perspective";
      break;
   default:
      UNREACHABLE("Only perspective and no-perspective are allowed");
   }
   for (int c = 0; c < components; c++) {
      P_IND(ctx, "interpolant<%s%s, %s> ", type, vector_suffix, interp);
      varying_slot_name(ctx, location, c);
      P(ctx, " ");
      varying_slot_semantic(ctx, location, c);
      P(ctx, ";\n");
   }
}

static void
fs_input_no_interpolant(struct nir_to_msl_ctx *ctx, uint64_t location)
{
   struct io_slot_info info = ctx->inputs_info[location];
   bool scalarized = VARYING_SLOT_INFO[location].scalarized;
   const char *type = alu_type_to_string(info.type);
   const char *vector_suffix =
      scalarized ? "" : vector_suffixes[info.num_components];
   unsigned components = scalarized ? info.num_components : 1;
   const char *interp = "";
   switch (info.interpolation) {
   case INTERP_MODE_NOPERSPECTIVE:
      if (info.centroid)
         interp = "[[centroid_no_perspective]]";
      else if (info.sample)
         interp = "[[sample_no_perspective]]";
      else
         interp = "[[center_no_perspective]]";
      break;
   case INTERP_MODE_FLAT:
      interp = "[[flat]]";
      break;
   default:
      if (info.centroid)
         interp = "[[centroid_perspective]]";
      else if (info.sample)
         interp = "[[sample_perspective]]";
      break;
   }
   for (int c = 0; c < components; c++) {
      P_IND(ctx, "%s%s ", type, vector_suffix);
      varying_slot_name(ctx, location, c);
      P(ctx, " ");
      varying_slot_semantic(ctx, location, c);
      P(ctx, " %s;\n", interp);
   }
}

static void
fs_input_per_vertex(struct nir_to_msl_ctx *ctx, unsigned location)
{
   struct io_slot_info info = ctx->inputs_info[location];
   P_IND(ctx, "vertex_value<%s%s> ", alu_type_to_string(info.type),
         vector_suffixes[info.num_components]);
   varying_slot_name(ctx, location, 0);
   P(ctx, " ");
   varying_slot_semantic(ctx, location, 0);
   P(ctx, ";\n");
}

/* Generate the struct definition for the fragment shader input argument */
static void
fs_input_block(nir_shader *shader, struct nir_to_msl_ctx *ctx)
{
   /* Function constants remove inactive framebuffer inputs from the Metal
    * interface. Undefined constants preserve the fully active interface. */
   u_foreach_bit64(location, shader->info.outputs_read) {
      if (location < FRAG_RESULT_DATA0 || location > FRAG_RESULT_DATA7)
         continue;
      unsigned color = location - FRAG_RESULT_DATA0;
      P(ctx, "constant bool kk_color_enabled_%u [[function_constant(%u)]];\n",
        color, color);
      P(ctx, "constant bool kk_color_present_%u = "
             "is_function_constant_defined(kk_color_enabled_%u) ? "
             "kk_color_enabled_%u : true;\n", color, color, color);
   }
   P(ctx, "struct FragmentIn {\n");
   ctx->indentlevel++;
   u_foreach_bit64(location, shader->info.inputs_read) {
      struct io_slot_info info = ctx->inputs_info[location];
      if (info.per_vertex)
         fs_input_per_vertex(ctx, location);
      else if (info.uses_interpolant)
         fs_input_interpolant(ctx, location);
      else
         fs_input_no_interpolant(ctx, location);
   }

   /* Enable reading from framebuffer */
   u_foreach_bit64(location, shader->info.outputs_read) {
      struct io_slot_info info = ctx->outputs_info[location];
      const char *type = alu_type_to_string(info.type);
      const char *vector_suffix = vector_suffixes[info.num_components];
      if (location >= FRAG_RESULT_DATA0 && location <= FRAG_RESULT_DATA7) {
         P_IND(ctx, "%s%s %s [[%s, function_constant(kk_color_present_%u)]];\n",
               type, vector_suffix, FS_OUTPUT_NAME[location],
               FS_OUTPUT_SEMANTIC[location], (unsigned)(location - FRAG_RESULT_DATA0));
      } else {
         P_IND(ctx, "%s%s %s [[%s]];\n", type, vector_suffix,
               FS_OUTPUT_NAME[location], FS_OUTPUT_SEMANTIC[location]);
      }
   }

   ctx->indentlevel--;
   P(ctx, "};\n");
}

/* Generate the struct definition for the fragment shader return value */
static void
fs_output_block(nir_shader *shader, struct nir_to_msl_ctx *ctx)
{
   P_IND(ctx, "struct %s {\n", FRAGMENT_OUTPUT_TYPE);
   ctx->indentlevel++;
   u_foreach_bit64(location, shader->info.outputs_written) {
      struct io_slot_info info = ctx->outputs_info[location];
      const char *type = alu_type_to_string(info.type);
      const char *vector_suffix = vector_suffixes[info.num_components];
      P_IND(ctx, "%s%s ", type, vector_suffix);
      if (location == FRAG_RESULT_DEPTH) {
         enum gl_frag_depth_layout depth_layout = shader->info.fs.depth_layout;
         assert(depth_layout_arg[depth_layout]);
         P(ctx, "%s [[depth(%s)]];\n", FS_OUTPUT_NAME[location],
           depth_layout_arg[depth_layout]);
      } else {
         // TODO: scalarized fs outputs
         if (ctx->tile_function) {
            P(ctx, "%s;\n", FS_OUTPUT_NAME[location]);
         } else {
            P(ctx, "%s [[%s]];\n", FS_OUTPUT_NAME[location],
              FS_OUTPUT_SEMANTIC[location]);
         }
      }
   }
   ctx->indentlevel--;
   P_IND(ctx, "};\n")
}

const char *
msl_fs_output_name(unsigned location)
{
   return FS_OUTPUT_NAME[location];
}

static void
tile_block(struct nir_to_msl_ctx *ctx)
{
   static const char *kinds[] = {NULL, "float4", "uint4", "int4"};
   P(ctx, "struct KKTileBlock {\n");
   for (uint32_t i = 0; i < MAX_DRAW_BUFFERS; i++)
      if (ctx->tile_rt_kind[i])
         P(ctx, "    %s c%u [[color(%u)]];\n", kinds[ctx->tile_rt_kind[i]], i, i);
   P(ctx, "};\n");
}

struct gather_ctx {
   struct nir_to_msl_ctx *compiler;
   struct io_slot_info *input;
   struct io_slot_info *output;
};

#include "kk_mesh_iomap.h"

static bool
msl_nir_gather_io_info(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   struct gather_ctx *ctx = (struct gather_ctx *)data;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_buffer_ptr_kk:
      ctx->compiler->uses_poly_layer_selector |=
         nir_intrinsic_binding(intrin) == KK_ARGUMENT_POLY_LAYER_REPLAY;
      break;
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output:
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_load_per_primitive_output:
      kk_mesh_gather_io(intrin, ctx->output);
      break;
   case nir_intrinsic_load_interpolated_input: {
      unsigned component = nir_intrinsic_component(intrin);
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
      assert(io.num_slots == 1u && "We don't support arrays");

      unsigned location = nir_src_as_uint(intrin->src[1u]) + io.location;
      ctx->input[location].type = nir_intrinsic_dest_type(intrin);
      ctx->input[location].num_components =
         MAX2(ctx->input[location].num_components,
              intrin->num_components + component);
      assert(ctx->input[location].num_components <= 4u &&
             "Cannot have more than a vec4");

      nir_intrinsic_instr *interp_intrin =
         nir_src_as_intrinsic(intrin->src[0u]);
      ctx->input[location].interpolation =
         nir_intrinsic_interp_mode(interp_intrin);
      ctx->input[location].centroid =
         interp_intrin->intrinsic == nir_intrinsic_load_barycentric_centroid;
      ctx->input[location].sample =
         interp_intrin->intrinsic == nir_intrinsic_load_barycentric_sample;
      ctx->input[location].uses_interpolant |=
         interp_intrin->intrinsic == nir_intrinsic_load_barycentric_at_sample ||
         interp_intrin->intrinsic == nir_intrinsic_load_barycentric_at_offset;
      break;
   }
   case nir_intrinsic_load_input_vertex:
   case nir_intrinsic_load_per_vertex_input:
      /* The linked native interface below supplies the complete producer
       * type even when this intrinsic reads just one component. */
      assert(ctx->compiler->per_vertex_inputs);
      break;
   case nir_intrinsic_load_per_primitive_input:
   case nir_intrinsic_load_input: {
      unsigned component = nir_intrinsic_component(intrin);
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
      assert(io.num_slots == 1u && "We don't support arrays");

      unsigned location = nir_src_as_uint(intrin->src[0u]) + io.location;
      if (ctx->compiler->raster_vertex_inputs &&
          ctx->compiler->shader->info.stage == MESA_SHADER_VERTEX &&
          (location < VERT_ATTRIB_GENERIC0 || location > (VERT_ATTRIB_GENERIC0 + 31) ||
           !(ctx->compiler->raster_vertex_inputs &
             BITFIELD_BIT(location - VERT_ATTRIB_GENERIC0)))) {
         msl_fail(ctx->compiler, "split vertex interface omits an attribute");
         break;
      }
      ctx->input[location].type = nir_intrinsic_dest_type(intrin);
      ctx->input[location].interpolation = INTERP_MODE_FLAT;
      ctx->input[location].num_components =
         MAX2(ctx->input[location].num_components,
              intrin->num_components + component);
      assert(ctx->input[location].num_components <= 4u &&
             "Cannot have more than a vec4");
      break;
   }
   case nir_intrinsic_load_output: {
      unsigned component = nir_intrinsic_component(intrin);
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
      assert(io.num_slots == 1u && "We don't support arrays");

      unsigned location = nir_src_as_uint(intrin->src[0u]) + io.location;
      ctx->output[location].type = nir_intrinsic_dest_type(intrin);
      ctx->output[location].num_components =
         MAX2(ctx->output[location].num_components,
              intrin->num_components + component);
      assert(ctx->output[location].num_components <= 4u &&
             "Cannot have more than a vec4");
      break;
   }
   case nir_intrinsic_store_output: {
      unsigned component = nir_intrinsic_component(intrin);
      unsigned write_mask = nir_intrinsic_write_mask(intrin);
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
      assert(io.num_slots == 1u && "We don't support arrays");

      /* Due to nir_lower_blend that doesn't generate intrinsics with the same
       * num_components as destination, we need to compute current store's
       * num_components using offset and mask. */
      unsigned num_components = component + 1u;
      unsigned mask_left_most_index = 0u;
      for (unsigned i = 0u; i < intrin->num_components; ++i) {
         if ((write_mask >> i) & 1u)
            mask_left_most_index = i;
      }
      num_components += mask_left_most_index;
      unsigned location = nir_src_as_uint(intrin->src[1u]) + io.location;
      ctx->output[location].type = nir_intrinsic_src_type(intrin);
      ctx->output[location].num_components =
         MAX3(ctx->output[location].num_components, num_components,
              intrin->num_components);
      assert(ctx->output[location].num_components <= 4u &&
             "Cannot have more than a vec4");
      break;
   }
   default:
      break;
   }

   return false;
}

void
msl_gather_io_info(struct nir_to_msl_ctx *ctx,
                   struct io_slot_info *info_array_input,
                   struct io_slot_info *info_array_output)
{
   struct gather_ctx gather_ctx = {
      .compiler = ctx,
      .input = info_array_input,
      .output = info_array_output,
   };
   nir_shader_intrinsics_pass(ctx->shader, msl_nir_gather_io_info,
                              nir_metadata_all, &gather_ctx);
   if (ctx->independent_interface) {
      /* No producer/consumer pair is available to shrink both sides together.
       * Keep semantic locations and declaration widths stable independently;
       * emitted stores retain their masks and the output block starts at zero.
       * Builtins and fragment outputs retain their original native types. */
      struct io_slot_info *varyings =
         ctx->shader->info.stage == MESA_SHADER_VERTEX ? info_array_output :
         ctx->shader->info.stage == MESA_SHADER_FRAGMENT ? info_array_input : NULL;
      if (varyings) {
         for (unsigned location = VARYING_SLOT_VAR0;
              location <= VARYING_SLOT_VAR31; ++location) {
            if (varyings[location].num_components)
               varyings[location].num_components = 4;
         }
      }
   }
   if (ctx->per_vertex_inputs) {
      /* A vertex_value<T> input must have exactly its producer's T. Late
       * scalarization/shrinking may change either stage's instructions, but
       * must not independently shrink their native interface declarations. */
      u_foreach_bit64(location, ctx->per_vertex_inputs->locations) {
         unsigned slot = location - VARYING_SLOT_VAR0;
         struct io_slot_info *info = ctx->shader->info.stage == MESA_SHADER_FRAGMENT
            ? &info_array_input[location] : &info_array_output[location];
         info->type = ctx->per_vertex_inputs->type[slot];
         info->num_components = ctx->per_vertex_inputs->components[slot];
         info->per_vertex = ctx->shader->info.stage == MESA_SHADER_FRAGMENT;
      }
   }
}

/* This is an internal value type, never a Metal stage_in layout. Formats,
 * normalization and divisors belong to the separately compiled fetch helper. */
static void
vertex_input_block(struct nir_to_msl_ctx *ctx)
{
   P(ctx, "struct VertexIn {\n");
   ctx->indentlevel++;
   u_foreach_bit(attribute, ctx->raster_vertex_inputs)
      P_IND(ctx, "uint4 attr_%u;\n", attribute);
   ctx->indentlevel--;
   P(ctx, "};\n");
}

/* Generate all the struct definitions needed for shader I/O */
void
msl_emit_io_blocks(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   switch (ctx->shader->info.stage) {
   case MESA_SHADER_VERTEX:
      if (ctx->raster_vertex_inputs)
         vertex_input_block(ctx);
      if (!ctx->raster_vertex_fetch)
         vs_output_block(shader, ctx, VERTEX_OUTPUT_TYPE, true);
      if (ctx->raster_vertex_topology_wrapper)
         vs_output_block(shader, ctx, "VertexRasterOut", ctx->raster_vertex_point_size);
      break;
   case MESA_SHADER_FRAGMENT:
      if (ctx->tile_function)
         tile_block(ctx);
      else
         fs_input_block(shader, ctx);
      fs_output_block(shader, ctx);
      break;
   case MESA_SHADER_MESH:
      kk_mesh_io_blocks(ctx);
      break;
   case MESA_SHADER_TASK:
   case MESA_SHADER_RAYGEN:
   case MESA_SHADER_ANY_HIT:
   case MESA_SHADER_CLOSEST_HIT:
   case MESA_SHADER_MISS:
   case MESA_SHADER_INTERSECTION:
   case MESA_SHADER_CALLABLE:
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_TESS_CTRL:
      break;
   default:
      assert(0);
   }
   // TODO_KOSMICKRISP This should not exist. We need to create input structs in
   // nir that will later be translated
   P(ctx, "struct Buffer {\n");
   ctx->indentlevel++;
   P_IND(ctx, "uint64_t contents[1];\n"); // TODO_KOSMICKRISP This should not be
                                          // a cpu pointer
   ctx->indentlevel--;
   P(ctx, "};\n")

   P(ctx, "struct SamplerTable {\n");
   ctx->indentlevel++;
   P_IND(ctx, "sampler handles[%d];\n", MSL_MAX_SAMPLERS);
   ctx->indentlevel--;
   P(ctx, "};\n")
}

void
msl_emit_vertex_raster_copy(struct nir_to_msl_ctx *ctx)
{
   P_IND(ctx, "VertexRasterOut out = {};\n");
   u_foreach_bit64(location, ctx->shader->info.outputs_written) {
      if (!ctx->raster_vertex_point_size && location == VARYING_SLOT_PSIZ)
         continue;
      unsigned components = VARYING_SLOT_INFO[location].scalarized ?
         ctx->outputs_info[location].num_components : 1;
      for (unsigned c = 0; c < components; ++c) {
         P_IND(ctx, "out.");
         varying_slot_name(ctx, location, c);
         P(ctx, " = value.");
         varying_slot_name(ctx, location, c);
         P(ctx, ";\n");
      }
   }
   for (unsigned i = 0; i < ctx->shader->info.clip_distance_array_size; ++i)
      P_IND(ctx, "out.gl_ClipDistance[%u] = value.gl_ClipDistance[%u];\n", i, i);
   P_IND(ctx, "return out;\n");
}

void
msl_emit_output_var(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   switch (shader->info.stage) {
   case MESA_SHADER_VERTEX:
      P_IND(ctx, "%s out = {};\n", ctx->raster_vertex_fetch ? "VertexIn" : VERTEX_OUTPUT_TYPE);
      break;
   case MESA_SHADER_FRAGMENT:
      P_IND(ctx, "%s out = {};\n", FRAGMENT_OUTPUT_TYPE);

      /* Load inputs to output */
      uint64_t actual_io =
         shader->info.outputs_read & shader->info.outputs_written;
      u_foreach_bit64(location, actual_io) {
         if (location >= FRAG_RESULT_DATA0 && location <= FRAG_RESULT_DATA7) {
            struct io_slot_info info = ctx->outputs_info[location];
            P_IND(ctx, "out.%s = kk_color_present_%u ? in.%s : %s%s(0);\n",
                  FS_OUTPUT_NAME[location], (unsigned)(location - FRAG_RESULT_DATA0),
                  FS_OUTPUT_NAME[location], alu_type_to_string(info.type),
                  vector_suffixes[info.num_components]);
         } else {
            P_IND(ctx, "out.%s = in.%s;\n", FS_OUTPUT_NAME[location],
                  FS_OUTPUT_NAME[location]);
         }
      }
      break;
   default:
      break;
   }
}

void
msl_output_name(struct nir_to_msl_ctx *ctx, unsigned location,
                unsigned component, bool load_from_input)
{
   if (load_from_input && ctx->shader->info.stage == MESA_SHADER_FRAGMENT &&
       location >= FRAG_RESULT_DATA0 && location <= FRAG_RESULT_DATA7) {
      struct io_slot_info info = ctx->outputs_info[location];
      P(ctx, "(kk_color_present_%u ? in.%s : %s%s(0))",
        location - FRAG_RESULT_DATA0, FS_OUTPUT_NAME[location],
        alu_type_to_string(info.type), vector_suffixes[info.num_components]);
      return;
   }
   switch (ctx->shader->info.stage) {
   case MESA_SHADER_VERTEX:
      if (ctx->raster_vertex_fetch) {
         assert(location >= VERT_ATTRIB_GENERIC0 && location <= (VERT_ATTRIB_GENERIC0 + 31));
         P(ctx, "out.attr_%u", location - VERT_ATTRIB_GENERIC0);
         return;
      }
      P(ctx, load_from_input ? "in." : "out.");
      FALLTHROUGH;
   case MESA_SHADER_MESH:
      varying_slot_name(ctx, location, component);
      break;
   case MESA_SHADER_FRAGMENT:
      P(ctx, "%s%s", load_from_input ? "in." : "out.", FS_OUTPUT_NAME[location]);
      break;
   default:
      UNREACHABLE("Invalid shader stage");
   }
}

void
msl_input_name(struct nir_to_msl_ctx *ctx, unsigned location,
               unsigned component)
{
   P(ctx, "in.");
   switch (ctx->shader->info.stage) {
   case MESA_SHADER_VERTEX:
      assert(ctx->raster_vertex_inputs && location >= VERT_ATTRIB_GENERIC0 &&
             location <= (VERT_ATTRIB_GENERIC0 + 31));
      P(ctx, "attr_%u", location - VERT_ATTRIB_GENERIC0);
      break;
   case MESA_SHADER_FRAGMENT:
      varying_slot_name(ctx, location, component);
      break;
   default:
      UNREACHABLE("Invalid shader stage");
   }
}

uint32_t
msl_input_num_components(struct nir_to_msl_ctx *ctx, uint32_t location)
{
   if (ctx->raster_vertex_inputs && ctx->shader->info.stage == MESA_SHADER_VERTEX)
      return 4;
   if (ctx->shader->info.stage == MESA_SHADER_FRAGMENT &&
       VARYING_SLOT_INFO[location].scalarized)
      return 1;
   else
      return ctx->inputs_info[location].num_components;
}

uint32_t
msl_output_num_components(struct nir_to_msl_ctx *ctx, uint32_t location)
{
   if (ctx->raster_vertex_fetch)
      return 4;
   if ((ctx->shader->info.stage == MESA_SHADER_VERTEX ||
        ctx->shader->info.stage == MESA_SHADER_MESH) &&
       VARYING_SLOT_INFO[location].scalarized)
      return 1;
   else
      return ctx->outputs_info[location].num_components;
}
