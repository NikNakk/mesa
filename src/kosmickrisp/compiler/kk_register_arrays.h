/* SPDX-License-Identifier: MIT */
#pragma once

#include "nir.h"

/* register_arrays: unroll short loops that index a local array.
 *
 * A function_temp array indexed by a loop counter would otherwise become MSL
 * scratch memory. On Apple GPUs with dynamic caching that memory shares the
 * tile cache with registers and attachments, and the occupancy manager then
 * runs far fewer threads for the whole pass. Once the loop is unrolled every
 * index is constant, so the array becomes SSA values. */
#define KK_REGISTER_ARRAYS_MAX_TRIPS 16
#define KK_REGISTER_ARRAYS_MAX_COST  2048
/* Each round unrolls at least one loop. */
#define KK_REGISTER_ARRAYS_MAX_ROUNDS 16

static bool
kk_mark_array_loops(struct exec_list *list)
{
   bool found = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         found |= kk_mark_array_loops(&nif->then_list);
         found |= kk_mark_array_loops(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         found |= kk_mark_array_loops(&loop->body);

         /* The shader's own loop controls stay as they are. A loop marked in an
          * earlier round still counts: nir_opt_loop_unroll unrolls one loop per
          * block list each time. */
         const nir_loop_info *info = loop->info;
         if (loop->control == nir_loop_control_dont_unroll ||
             !info->force_unroll || !info->limiting_terminator ||
             info->guessed_trip_count || !info->max_trip_count ||
             info->max_trip_count > KK_REGISTER_ARRAYS_MAX_TRIPS ||
             info->instr_cost * info->max_trip_count >
                KK_REGISTER_ARRAYS_MAX_COST)
            continue;

         loop->control = nir_loop_control_unroll;
         found = true;
      }
   }
   return found;
}

/* The loop analysis needs SSA counters and folded bounds, and an unrolled
 * inner loop can give an outer loop a known trip count. */
static bool
kk_register_arrays(nir_shader *nir)
{
   bool indirect = false, any = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            indirect |= deref->deref_type == nir_deref_type_array &&
                        nir_deref_mode_is(deref, nir_var_function_temp) &&
                        !nir_src_is_const(deref->arr.index);
         }
      }
   }
   if (!indirect)
      return false;

   for (unsigned round = 0; round < KK_REGISTER_ARRAYS_MAX_ROUNDS; ++round) {
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
         NIR_PASS(progress, nir, nir_opt_copy_prop);
         NIR_PASS(progress, nir, nir_opt_constant_folding);
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, nir_opt_dce);
         NIR_PASS(progress, nir, nir_opt_dead_cf);
         NIR_PASS(progress, nir, nir_opt_remove_phis);
         NIR_PASS(progress, nir, nir_opt_loop);
         NIR_PASS(progress, nir, nir_opt_deref);
         NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
         NIR_PASS(progress, nir, nir_opt_dead_write_vars);
      } while (progress);

      bool found = false;
      nir_foreach_function_impl(impl, nir) {
         nir_metadata_require(impl, nir_metadata_loop_analysis,
                              nir_var_function_temp, (int)false);
         found |= kk_mark_array_loops(&impl->body);
      }
      if (!found || !nir_opt_loop_unroll(nir))
         break;
      any = true;
   }

   if (any) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   return any;
}
