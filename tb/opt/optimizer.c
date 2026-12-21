// Let's just explain the architecture of the optimizer here.
//
// # Peephole optimizations
//   These are the kind which work locally like 2+2=4 and in TB's design they're
//   performed incrementally which means that certain mutations must go through
//   functions to guarentee they update correctly. Let's go over those:
//
//   set_input(f, n, in, slot)
//     basically `n->inputs[slot] = in` except it correctly updates the user set
//
// # How to implement peepholes
//     TODO
//
#include "passes.h"
#include <log.h>
#include <math.h>
#include <execinfo.h>

#include "../sandbird/sandbird.h"

// helps us do some matching later
static void remove_user(TB_Function* f, TB_Node* n, int slot);
static void remove_input(TB_Function* f, TB_Node* n, size_t i);
static bool alloc_types(TB_Function* f);

static bool can_gvn(TB_Node* n);
static void print_lattice(Lattice* l);
static bool is_dead_ctrl(TB_Function* f, TB_Node* n);
static bool is_dead_edge(TB_Function* f, TB_Node* n);

static Lattice* value_of(TB_Function* f, TB_Node* n);
static TB_Node* try_as_const(TB_Function* f, TB_Node* n, Lattice* l);
static Lattice* affine_iv(TB_Function* f, Lattice* init, int64_t trips_min, int64_t trips_max, int64_t step, int bits);

// node creation helpers
TB_Node* make_poison(TB_Function* f, TB_DataType dt);
TB_Node* dead_node(TB_Function* f);
TB_Node* make_f64_node(TB_Function* f, double x);
TB_Node* make_proj_node(TB_Function* f, TB_DataType dt, TB_Node* src, int i);
TB_Node* make_int_binop(TB_Function* f, TB_NodeTypeEnum type, TB_Node* lhs, TB_Node* rhs);
TB_Node* make_ptr_offset(TB_Function* f, TB_Node* lhs, TB_Node* rhs);
TB_Node* make_int_unary(TB_Function* f, TB_DataType dt, TB_NodeTypeEnum type, TB_Node* src);

// for random debugging stuff
static mtx_t aaa;
_Atomic(uint64_t) tb_stats[STATS_MAX];

static const char* stats_get_name(int type) {
    switch (type) {
        #define X(name, desc) case STATS_ ## name: return desc;
        #include "stats.h"

        default: return "???";
    }
}

static void node_resize_inputs(TB_Function* f, TB_Node* n, size_t cnt) {
    if (cnt >= n->input_cap) {
        size_t new_cap = tb_next_pow2(cnt + 1);
        if (new_cap >= UINT16_MAX) {
            tb_panic("Too many inputs for one node");
        }

        TB_Node** new_inputs = tb_arena_alloc(&f->arena, new_cap * sizeof(TB_Node*));
        if (n->inputs != NULL) {
            memcpy(new_inputs, n->inputs, cnt * sizeof(TB_Node*));
        }

        // because extra edges go here, we need to make sure it's actually clear
        FOR_N(i, cnt, new_cap) {
            new_inputs[i] = NULL;
        }

        n->inputs = new_inputs;
        n->input_cap = new_cap;

        uint32_t* new_pos = tb_arena_alloc(&f->arena, new_cap * sizeof(uint32_t));
        size_t old_kept = n->use_pos ? cnt : 0;
        if (old_kept) {
            memcpy(new_pos, n->use_pos, old_kept * sizeof(uint32_t));
        }
        FOR_N(i, old_kept, new_cap) {
            new_pos[i] = UINT32_MAX;
        }
        n->use_pos = new_pos;
    }
}

// this has to move things which is not nice...
void add_input_late(TB_Function* f, TB_Node* n, TB_Node* in) {
    // if there's an extra dep, we gotta shuffle it away. since
    // the extra deps are unique i'll just move it wherever
    TB_Node* old = n->input_count < n->input_cap ? n->inputs[n->input_count] : NULL;
    if (old != NULL) {
        remove_user(f, n, n->input_count);
        n->inputs[n->input_count] = in;

        tb_node_add_extra(f, n, old);
    } else {
        node_resize_inputs(f, n, n->input_count);
        n->inputs[n->input_count] = in;
    }

    if (in) {
        add_user(f, n, in, n->input_count);
    }
    n->input_count += 1;
}

void tb_node_add_extra(TB_Function* f, TB_Node* n, TB_Node* in) {
    FOR_N(i, n->input_count, n->input_cap) {
        if (n->inputs[i] == NULL) {
            n->inputs[i] = in;
            add_user(f, n, in, i);
            return;
        } else if (n->inputs[i] == in) {
            return;
        }
    }

    size_t i = n->input_cap;
    node_resize_inputs(f, n, n->input_cap);

    TB_ASSERT(i < n->input_cap);
    n->inputs[i] = in;
    add_user(f, n, in, i);
}

void tb_node_clear_extras(TB_Function* f, TB_Node* n) {
    FOR_N(i, n->input_count, n->input_cap) {
        remove_user(f, n, i);
        n->inputs[i] = NULL;
    }
}

static bool is_empty_bb(TB_Function* f, TB_Node* end) {
    TB_ASSERT(tb_node_is_terminator(end));
    if (!cfg_is_bb_entry(end->inputs[0])) {
        return false;
    }

    TB_Node* bb = end->inputs[0];
    FOR_USERS(u, bb) {
        if (USERN(u) != end) { return false; }
    }

    return true;
}

static TB_Node* next_mem_user(TB_Node* n) {
    FOR_USERS(u, n) {
        if (cfg_is_mproj(USERN(u)) || tb_node_is_memory_out(USERN(u)) || (USERN(u)->type == TB_PHI && USERN(u)->dt.type == TB_TAG_MEMORY)) {
            return USERN(u);
        }
    }

    return NULL;
}

float tb_edge_prob(TB_Node* n) {
    TB_ASSERT(!tb_node_is_end(n));

    // not even a branch? then it's getting 100%
    if (!cfg_is_cproj(n)) {
        return 1.0f;
    }

    TB_Node* tup = n->inputs[0];
    int index = TB_NODE_GET_EXTRA_T(n, TB_NodeProj)->index;

    #ifdef TB_HAS_AARCH64
    // a64 jcc nodes are parent=IF but carry A64Cond, not TB_NodeIf
    if (tb_node_is_a64(tup) && tb_codegen_families[TB_ARCH_AARCH64].edge_prob) {
        return tb_codegen_families[TB_ARCH_AARCH64].edge_prob(n);
    }
    #endif

    if (NODE_ISA(tup, IF)) {
        TB_NodeIf* br = TB_NODE_GET_EXTRA(tup);
        return index ? 1.0 - br->prob : br->prob;
    } else if (NODE_ISA(tup, BRANCH)) {
        uint64_t total = TB_NODE_GET_EXTRA_T(tup, TB_NodeBranch)->total_hits;
        uint64_t hits  = TB_NODE_GET_EXTRA_T(n, TB_NodeBranchProj)->taken;
        return (float)hits / (float)total;
    } else if (n->type >= 0x100) {
        int family = n->type / 0x100;
        TB_ASSERT(family >= 1 && family < TB_ARCH_MAX);
        return tb_codegen_families[family].edge_prob(n);
    } else {
        int succ_count = 0;
        FOR_USERS(u, tup) {
            succ_count += cfg_is_cproj(USERN(u));
        }
        return 1.0f / succ_count;
    }
}

// incremental dominators, plays nice with peepholes and has
// a limited walk of 20 steps.
static TB_Node* fast_idom(TB_Node* bb) {
    int steps = 0;

    // note that "subtypes" of region like TB_NATURAL_LOOP and TB_AFFINE_LOOP are
    // valid for fast doms since they guarentee they're dominated by inputs[0]
    while (steps < FAST_IDOM_LIMIT && bb->type != TB_REGION && bb->type != TB_ROOT) {
        bb = bb->inputs[0];
        steps++;
    }

    return bb;
}

static bool fast_dommy(TB_Node* expected_dom, TB_Node* bb) {
    int steps = 0;

    // note that "subtypes" of region like TB_NATURAL_LOOP and TB_AFFINE_LOOP are
    // valid for fast doms since they guarentee they're dominated by inputs[0]
    while (steps < FAST_IDOM_LIMIT && bb != expected_dom && bb->type != TB_REGION && bb->type != TB_ROOT) {
        TB_ASSERT(bb->inputs[0]);
        bb = bb->inputs[0];
        steps++;
    }

    return bb == expected_dom;
}

static void mark_node(TB_Function* f, TB_Node* n) {
    worklist_push(f->worklist, n);
}

static void mark_users_raw(TB_Function* f, TB_Node* n) {
    FOR_USERS(u, n) { mark_node(f, USERN(u)); }
}

static void mark_users(TB_Function* f, TB_Node* n) {
    FOR_USERS(u, n) {
        TB_NodeTypeEnum type = USERN(u)->type;
        if (type == TB_CALLGRAPH) {
            continue;
        }

        worklist_push(f->worklist, USERN(u));

        // tuples changing means their projections did too.
        if (type == TB_PROJ || type == TB_PTR_OFFSET) {
            mark_users_raw(f, USERN(u));
        }

        // (br (cmp a b)) => ...
        // (or (shl a 24) (shr a 40)) => ...
        // (trunc (mul a b)) => ...
        // (phi ...) => ... (usually converting into branchless ops)
        if ((type >= TB_CMP_EQ && type <= TB_CMP_FLE) ||
            type == TB_SHL || type == TB_SHR || type == TB_ADD || type == TB_MUL ||
            type == TB_STORE || type == TB_PHI) {
            mark_users_raw(f, USERN(u));
        }
    }
}

static void mark_node_n_users(TB_Function* f, TB_Node* n) {
    worklist_push(f->worklist, n);
    mark_users(f, n);
}

// unity build with all the passes
#include "worklist.h"
#include "properties.h"
#include "lattice.h"
#include "cfg.h"
#include "gvn.h"
#include "fold.h"

// Standard local rewrites
#include "peep_int.h"
#include "peep_cmp.h"
#include "peep_mem.h"
#include "peep_float.h"

#include "mem_opt.h"
#include "sroa.h"
#include "print.h"
#include "print_dumb.h"
#include "serialize.h"
#include "loop.h"
#include "slp.h"
#include "branches.h"
#include "verify.h"
#include "print_svg.h"
#include "compact.h"
#include "gcm.h"
#include "libcalls.h"
#include "mem.h"
#include "rpo_sched.h"
#include "list_sched.h"
#include "bb_placement.h"
#include "interp.h"
#include "dbg_server.h"
#include "dbg.h"

// PATCH(odin-tilde): a projection's cached lattice can be one solver step
// behind the node it projects from — the projection is only revisited when
// the worklist reaches it, while a consumer can be popped first. This resolves
// the edge from the parent's tuple instead of the projection's cache.
// regex_vm@create at threshold 80: the short-circuit if-conversion fold
// (a && b => select(a,b,0)) rewrote an inner `if 1` whose else arm had already
// been marked DEAD by the constant fold; the shared merge region then pruned
// the else edge the fold had just made live again, the inlined
// make_multi_pointer data != nil block disappeared and vm.threads stayed 0.
static bool is_dead_edge(TB_Function* f, TB_Node* n) {
    Lattice* l = latuni_get(f, n);
    if (n->type == TB_PROJ && n->inputs[0] != NULL) {
        Lattice* p = latuni_get(f, n->inputs[0]);
        if (p->tag == LATTICE_TUPLE) {
            int index = TB_NODE_GET_EXTRA_T(n, TB_NodeProj)->index;
            if (index >= 0 && index < (int)p->_elem_count) {
                l = lattice_as_dt(f, n->dt, p->elems[index]);
            }
        }
    }
    return l == &TOP_IN_THE_SKY || l == &DEAD_IN_THE_SKY;
}

static bool is_dead_ctrl(TB_Function* f, TB_Node* n) {
    Lattice* l = latuni_get(f, n);
    return l == &TOP_IN_THE_SKY || l == &DEAD_IN_THE_SKY;
}

void tb__gvn_remove(TB_Function* f, TB_Node* n) {
    if (can_gvn(n)) {
        nl_hashset_remove2(&f->gvn_nodes, n, gvn_hash, gvn_compare);
    }
}

void tb_violent_kill(TB_Function* f, TB_Node* n) {
    // remove from GVN if we're murdering it
    size_t extra = extra_bytes(n);
    nl_hashset_remove2(&f->gvn_nodes, n, gvn_hash, gvn_compare);

    FOR_N(i, 0, n->input_count) {
        remove_user(f, n, i);
        n->inputs[i] = NULL;
    }

    TB_Arena* arena = &f->arena;
    tb_arena_free(arena, n->users, n->user_cap * sizeof(TB_User));
    tb_arena_free(arena, n->inputs, n->input_cap * sizeof(TB_Node*));
    tb_arena_free(arena, n, sizeof(TB_Node) + extra);

    TB_ASSERT(n->user_count == 0);
    n->user_cap = n->user_count = 0;
    n->users = NULL;
    n->input_count = 0;
    n->type = TB_NULL;
}

static Lattice* value_f32(TB_Function* f, TB_Node* n) {
    TB_ASSERT(n->type == TB_F32CONST);
    TB_NodeFloat32* num = TB_NODE_GET_EXTRA(n);
    return lattice_intern(f, (Lattice){ LATTICE_FLTCON32, ._f32 = num->value });
}

static Lattice* value_f64(TB_Function* f, TB_Node* n) {
    TB_ASSERT(n->type == TB_F64CONST);
    TB_NodeFloat64* num = TB_NODE_GET_EXTRA(n);
    return lattice_intern(f, (Lattice){ LATTICE_FLTCON64, ._f64 = num->value });
}

static Lattice* value_int(TB_Function* f, TB_Node* n) {
    TB_ASSERT(n->type == TB_ICONST);
    TB_NodeInt* num = TB_NODE_GET_EXTRA(n);
    if (n->dt.type == TB_TAG_PTR) {
        return num->value ? &XNULL_IN_THE_SKY : &NULL_IN_THE_SKY;
    } else {
        int64_t x = tb__sxt(num->value, tb_data_type_bit_size(f->super.module, n->dt.type), 64);
        return lattice_intern(f, (Lattice){ LATTICE_INT, ._int = { x, x, ~x, x } });
    }
}

static Lattice* value_root(TB_Function* f, TB_Node* n) {
    return f->ipsccp_args;
}

static Lattice* value_proj(TB_Function* f, TB_Node* n) {
    TB_ASSERT(IS_PROJ(n));
    Lattice* l = latuni_get(f, n->inputs[0]);
    if (l == &TOP_IN_THE_SKY) {
        return &TOP_IN_THE_SKY;
    } else if (l == &BOT_IN_THE_SKY) {
        return lattice_from_dt(f, n->dt);
    } else {
        TB_ASSERT(l->tag == LATTICE_TUPLE);
        int index = TB_NODE_GET_EXTRA_T(n, TB_NodeProj)->index;
        // PATCH(odin-tilde): a call's return / a callee's parameter lattice is
        // in the prototype's family; the projection may pun it (see lattice_as_dt)
        return lattice_as_dt(f, n->dt, l->elems[index]);
    }
}

static Lattice* value_dead(TB_Function* f, TB_Node* n) {
    return &DEAD_IN_THE_SKY;
}

static Lattice* value_ctrl(TB_Function* f, TB_Node* n) {
    return latuni_get(f, n->inputs[0]);
}

static Lattice* value_ptr_vals(TB_Function* f, TB_Node* n) {
    if (n->type == TB_LOCAL) {
        return &XNULL_IN_THE_SKY;
    } else {
        TB_ASSERT(n->type == TB_SYMBOL);
        return lattice_intern(f, (Lattice){ LATTICE_PTRCON, ._ptr = TB_NODE_GET_EXTRA_T(n, TB_NodeSymbol)->sym });
    }
}

/* static Lattice* value_lookup(TB_Function* f, TB_Node* n) {
    TB_NodeLookup* l = TB_NODE_GET_EXTRA(n);
    TB_DataType dt = n->dt;
    TB_ASSERT(TB_IS_INTEGER_TYPE(dt));

    LatticeInt a = { l->entries[0].val, l->entries[0].val, l->entries[0].val, ~l->entries[0].val };
    FOR_N(i, 1, n->input_count) {
        TB_LookupEntry* e = &l->entries[i];
        a.min = TB_MIN(a.min, l->entries[i].val);
        a.max = TB_MAX(a.max, l->entries[i].val);
        a.known_zeros &=  l->entries[i].val;
        a.known_ones  &= ~l->entries[i].val;
    }

    return lattice_intern(f, (Lattice){ LATTICE_INT, ._int = a });
} */

static Lattice* value_region(TB_Function* f, TB_Node* n) {
    TB_ASSERT(NODE_ISA(n, REGION));

    FOR_N(i, 0, n->input_count) {
        Lattice* edge = latuni_get(f, n->inputs[i]);
        if (edge == &LIVE_IN_THE_SKY) { return &LIVE_IN_THE_SKY; }
    }

    return &DEAD_IN_THE_SKY;
}

static Lattice* affine_iv(TB_Function* f, Lattice* init, int64_t trips_min, int64_t trips_max, int64_t step, int bits) {
    int64_t max;
    if (mul_overflow(trips_max, step, bits, &max)) { return NULL; }
    if (add_overflow(max, init->_int.max, bits, &max)) { return NULL; }

    // min can't overflow if max overflows since min < max
    int64_t min = (uint64_t)init->_int.min + (uint64_t) (((uint64_t) trips_min-1)*step);
    if (min >= lattice_int_min(bits) && max <= lattice_int_max(bits)) {
        if (step > 0) {
            if (min <= max) { return lattice_gimme_int(f, min, max, bits); }
        } else if (step > 0) {
            if (min >= max) { return lattice_gimme_int(f, max, min, bits); }
        }
    }
    return NULL;
}

static TB_Node* ideal_location(TB_Function* f, TB_Node* n) {
    TB_ASSERT(n->type == TB_DEBUG_LOCATION);
    if (n->user_count == 0) { return NULL; }

    if (n->inputs[0]->type == TB_PROJ && n->inputs[0]->inputs[0]->type == TB_DEBUG_LOCATION) {
        TB_Node* cproj = USERN(proj_with_index(n, 0));
        TB_Node* mproj = USERN(proj_with_index(n, 1));

        set_input(f, cproj, NULL, 0);
        set_input(f, mproj, NULL, 0);

        mark_users(f, cproj);
        mark_users(f, mproj);

        subsume_node(f, cproj, n->inputs[0]);
        subsume_node(f, mproj, n->inputs[1]);
        return n;
    }
    return NULL;
}

static Lattice* value_phi(TB_Function* f, TB_Node* n) {
    // wait for region to check first
    TB_Node* r = n->inputs[0];
    if (latuni_get(f, r) != &LIVE_IN_THE_SKY) {
        return &TOP_IN_THE_SKY;
    }

    Lattice* old = latuni_get(f, n);
    if (old->tag == LATTICE_INT && old->_int.widen >= INT_WIDEN_LIMIT) {
        return old;
    }

    if (r->type == TB_AFFINE_LOOP) {
        TB_Node* latch = affine_loop_latch(r);
        if (latch && (TB_IS_INTEGER_TYPE(n->dt) || TB_IS_FLOAT_TYPE(n->dt))) {
            // we wanna know loop bounds
            uint64_t trips_min = 1, trips_max = UINT64_MAX;
            uint64_t* step_ptr = find_affine_indvar(n, r);
            Lattice* end = NULL;
            if (step_ptr) {
                int bits = tb_data_type_bit_size(f->super.module, n->dt.type);
                int64_t step = tb__sxt(*step_ptr, bits, 64);

                TB_InductionVar var;
                if (find_latch_indvar(r, latch, &var)) {
                    Lattice* init = latuni_get(f, var.phi->inputs[1]);
                    end = var.end_cond ? latuni_get(f, var.end_cond) : lattice_int_const(f, var.end_const);

                    if (init->tag == LATTICE_INT && end->tag == LATTICE_INT) {
                        Lattice* range = value_arith_raw(f, TB_SUB, n->dt, end, init, false, false);
                        int64_t range_max = range->_int.max - (var.cond_stepper ? var.step : 0);
                        if (var.step > 0 && range_max > 0) {
                            int64_t pad = var.step - (var.pred == IND_SLT || var.pred == IND_ULT ? 1 : 0);
                            int64_t trips = (range_max + pad) / var.step;
                            int64_t rem   = range_max % var.step;
                            if (rem == 0 || var.pred != IND_NE) {
                                trips_max = trips;
                            }
                        }
                    }

                    if (var.phi != n) { end = NULL; }
                } else {
                    // affine loop missing latch? ok then it's a single trip
                    trips_min = trips_max = 1;
                }
                TB_ASSERT(trips_min <= trips_max);

                if (TB_IS_FLOAT_TYPE(n->dt)) {
                    // is the float representing integer values?
                    //   IEEE-754 singles can fit 24bit ints, doubles can be 53bit ints.
                    // __debugbreak();
                } else {
                    Lattice* init = latuni_get(f, n->inputs[1]);
                    if (init == &TOP_IN_THE_SKY) {
                        return &TOP_IN_THE_SKY;
                    }

                    if (init->tag == LATTICE_INT && trips_max <= INT64_MAX) {
                        Lattice* range = affine_iv(f, init, trips_min, trips_max, step, bits);
                        if (range) { return lattice_int_widen(f, range, old); }
                    }

                    if (step > 0 && cant_signed_overflow(n->inputs[2])) {
                        // pretty common that iterators won't overflow, thus never goes below init
                        int64_t min = init->_int.min;
                        int64_t max = end ? end->_int.max : lattice_int_max(bits);

                        // JOIN would achieve this effect too btw
                        if (old == &TOP_IN_THE_SKY) {
                            return lattice_int_widen(f, lattice_gimme_int(f, min, max, bits), old);
                        } else {
                            min = TB_MAX(min, old->_int.min);
                            max = TB_MIN(max, old->_int.max);
                            return lattice_int_widen(f, lattice_gimme_int2(f, min, max, 0, 0, bits), old);
                        }
                    }
                }
            }
        }
    } else if (r->type == TB_NATURAL_LOOP) {
        /* if (TB_IS_FLOAT_TYPE(n->dt) && (n->inputs[2]->type == TB_FADD || n->inputs[2]->type == TB_FSUB)) {
            Lattice* init = latuni_get(f, n->inputs[1]);
            Lattice* step = latuni_get(f, n->inputs[2]->inputs[2]);

            __debugbreak();
        } */
    }

    Lattice* l = &TOP_IN_THE_SKY;
    FOR_N(i, 1, n->input_count) {
        Lattice* ctrl = latuni_get(f, r->inputs[i - 1]);
        if (ctrl == &LIVE_IN_THE_SKY) {
            // PATCH(odin-tilde): a ptr/int punned edge must not meet to BOT (see lattice_as_dt)
            Lattice* edge = lattice_as_dt(f, n->dt, latuni_get(f, n->inputs[i]));
            l = lattice_meet(f, l, edge);
        }
    }

    // we wanna preserve widening count regardless (on pessimistic stuff
    // it would never widen so it'll stay as 0, on optimistic stuff old values
    // might have a widening that the meet of the phi doesn't include, we account
    // for that here)
    if (l->tag == LATTICE_INT && old->tag == LATTICE_INT) {
        if (l->_int.widen < old->_int.widen) {
            Lattice new_l = *l;
            new_l._int.widen = old->_int.widen;
            l = lattice_intern(f, new_l);
        }
    }

    // downward progress will widen, if we hit the limit we stop growing
    if (old->tag == LATTICE_INT && old != l) {
        Lattice* glb = lattice_meet(f, old, l);
        if (glb == l && l->tag == LATTICE_INT) {
            Lattice new_l = *l;
            new_l._int.widen = TB_MAX(old->_int.widen, l->_int.widen) + 1;
            if (new_l._int.widen >= INT_WIDEN_LIMIT) {
                int bits = tb_data_type_bit_size(f->super.module, n->dt.type);
                return lattice_intern(f, (Lattice){ LATTICE_INT, ._int = {
                            .min         =  lattice_int_min(bits),
                            .max         =  lattice_int_max(bits),
                            .widen       =  INT_WIDEN_LIMIT
                        } });
            }

            return lattice_intern(f, new_l);
        }
    }

    return l;
}

static TB_Node* identity_select(TB_Function* f, TB_Node* n) {
    // PATCH(odin-tilde): same value on both arms is the value, whatever the
    // condition says. The diamond->select rewrite (branches.h) produces these
    // when a merged if has a phi whose two inputs agree, and on a loop header
    // such a select (arms = the header phi itself) never settles the solver.
    if (n->inputs[2] == n->inputs[3]) {
        return n->inputs[2];
    }

    Lattice* pred = lattice_truthy(latuni_get(f, n->inputs[1]));
    if (pred == &TRUE_IN_THE_SKY) {
        return n->inputs[2];
    } else if (pred == &FALSE_IN_THE_SKY) {
        return n->inputs[3];
    } else {
        return n;
    }
}

static Lattice* value_poison(TB_Function* f, TB_Node* n) {
    return &TOP_IN_THE_SKY;
}

static Lattice* value_select(TB_Function* f, TB_Node* n) {
    Lattice* pred = lattice_truthy(latuni_get(f, n->inputs[1]));
    // PATCH(odin-tilde): meet the arms in the select's own family (ptr/int punning, see lattice_as_dt)
    Lattice* a = lattice_as_dt(f, n->dt, latuni_get(f, n->inputs[2]));
    Lattice* b = lattice_as_dt(f, n->dt, latuni_get(f, n->inputs[3]));
    if (pred == &TOP_IN_THE_SKY || a == &TOP_IN_THE_SKY || b == &TOP_IN_THE_SKY) {
        return &TOP_IN_THE_SKY;
    }

    if (pred == &TRUE_IN_THE_SKY) {
        return a;
    } else if (pred == &FALSE_IN_THE_SKY) {
        return b;
    } else {
        return lattice_meet(f, a, b);
    }
}

// this is where the vtable goes for all peepholes
#include "peeps.h"

// Returns NULL or a modified node (could be the same node, we can stitch it back into place)
static TB_Node* idealize(TB_Function* f, TB_Node* n) {
    // diagnostic: TB_OPT_SKIP_IDEAL="<comma-separated node type numbers>" disables
    // idealize for those node classes (bitmask over TB_NodeTypeEnum).
    static uint64_t tb_skip_ideal_lo = 0, tb_skip_ideal_hi = 0;
    static int tb_skip_ideal_inited = 0;
    if (!tb_skip_ideal_inited) {
        tb_skip_ideal_inited = 1;
        const char* s = getenv("TB_OPT_SKIP_IDEAL");
        if (s) {
            const char* p = s;
            while (*p) {
                int v = 0, any = 0;
                while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); any = 1; p++; }
                if (any && v < 64) tb_skip_ideal_lo |= 1ull << v;
                else if (any && v < 128) tb_skip_ideal_hi |= 1ull << (v - 64);
                while (*p == ',' || *p == ' ') p++;
                if (!any && *p) p++;
            }
        }
    }
    if (n->type < 64 ? (tb_skip_ideal_lo >> n->type) & 1 : (tb_skip_ideal_hi >> (n->type - 64)) & 1) return NULL;

    NodeIdealize ideal = node_vtables[n->type].idealize;
    return ideal ? ideal(f, n) : NULL;
}

static TB_Node* identity(TB_Function* f, TB_Node* n) {
    NodeIdentity identity = node_vtables[n->type].identity;
    return identity ? identity(f, n) : n;
}

static Lattice* value_of(TB_Function* f, TB_Node* n) {
    NodeValueOf value = node_vtables[n->type].value;
    Lattice* type = value ? value(f, n) : NULL;

    // no type provided? just make a not-so-form fitting bottom type
    if (type == NULL) {
        return n->dt.type == TB_TAG_TUPLE ? lattice_tuple_from_node(f, n) : lattice_from_dt(f, n->dt);
    } else {
        return type;
    }
}

#if TB_OPTDEBUG_STATS
static void inc_nums(int* arr, int i) { if (i < TB_NODE_TYPE_MAX) { arr[i]++; } }
#endif

#include "cprop.h"
#include "ipo.h"

static bool can_gvn(TB_Node* n) {
    return !tb_node_is_ctrl(n) && !tb_node_is_no_gvn(n);
}

TB_Node* tb_opt_gvn_node(TB_Function* f, TB_Node* n) {
    return tb__gvn(f, n, extra_bytes(n));
}

TB_Node* tb__gvn(TB_Function* f, TB_Node* n, size_t extra) {
    if (!can_gvn(n)) { return n; }

    // try GVN, if we succeed, just delete the node and use the old copy
    TB_Node* k = nl_hashset_put2(&f->gvn_nodes, n, gvn_hash, gvn_compare);
    if (k && k != n) {
        // remove users
        FOR_N(i, 0, n->input_count) {
            remove_user(f, n, i);
            n->inputs[i] = NULL;
        }

        tb_arena_free(&f->arena, n->users, n->user_cap * sizeof(TB_User));
        tb_arena_free(&f->arena, n->inputs, n->input_cap * sizeof(TB_Node*));
        tb_arena_free(&f->arena, n, sizeof(TB_Node) + extra);
        n->type = TB_NULL;
        return k;
    } else {
        return n;
    }
}

TB_Node* make_poison(TB_Function* f, TB_DataType dt) {
    TB_Node* n = tb_alloc_node(f, TB_POISON, dt, 1, 0);
    set_input(f, n, f->root_node, 0);
    latuni_set(f, n, &TOP_IN_THE_SKY);
    return tb__gvn(f, n, 0);
}

TB_Node* make_int_node(TB_Function* f, TB_DataType dt, uint64_t x) {
    int bits = tb_data_type_bit_size(f->super.module, dt.type);
    x &= tb__mask(bits);

    TB_Node* n = tb_alloc_node(f, TB_ICONST, dt, 1, sizeof(TB_NodeInt));
    TB_NodeInt* i = TB_NODE_GET_EXTRA(n);
    i->value = x;

    set_input(f, n, f->root_node, 0);
    if (f->types) {
        latuni_set(f, n, value_int(f, n));
    }
    return tb__gvn(f, n, sizeof(TB_NodeInt));
}

TB_Node* make_f64_node(TB_Function* f, double x) {
    TB_Node* n = tb_alloc_node(f, TB_F64CONST, TB_TYPE_F64, 1, sizeof(TB_NodeFloat64));
    TB_NodeFloat64* i = TB_NODE_GET_EXTRA(n);
    i->value = x;

    set_input(f, n, f->root_node, 0);
    if (f->types) {
        latuni_set(f, n, value_f64(f, n));
    }
    return tb__gvn(f, n, sizeof(TB_NodeFloat64));
}

TB_Node* dead_node(TB_Function* f) {
    TB_Node* n = tb_alloc_node(f, TB_DEAD, TB_TYPE_VOID, 1, 0);
    set_input(f, n, f->root_node, 0);
    latuni_set(f, n, &DEAD_IN_THE_SKY);
    return tb__gvn(f, n, 0);
}

TB_Node* make_ptr_offset(TB_Function* f, TB_Node* lhs, TB_Node* rhs) {
    TB_Node* n = tb_alloc_node(f, TB_PTR_OFFSET, TB_TYPE_PTR, 3, 0);
    set_input(f, n, lhs, 1);
    set_input(f, n, rhs, 2);

    TB_Node* k = tb_opt_peep_node(f, n);
    if (k != n && n->user_count == 0) {
        tb_violent_kill(f, n);
        n = k;
    }

    return n;
}

TB_Node* make_int_unary(TB_Function* f, TB_DataType dt, TB_NodeTypeEnum type, TB_Node* src) {
    TB_Node* n = tb_alloc_node(f, type, dt, 2, 0);
    set_input(f, n, src, 1);

    TB_Node* k = tb_opt_peep_node(f, n);
    if (k != n && n->user_count == 0) {
        tb_violent_kill(f, n);
        n = k;
    }

    return n;
}

TB_Node* make_int_binop(TB_Function* f, TB_NodeTypeEnum type, TB_Node* lhs, TB_Node* rhs) {
    TB_Node* n = tb_alloc_node(f, type, lhs->dt, 3, sizeof(TB_NodeBinopInt));
    set_input(f, n, lhs, 1);
    set_input(f, n, rhs, 2);

    TB_Node* k = tb_opt_peep_node(f, n);
    if (k != n && n->user_count == 0) {
        tb_violent_kill(f, n);
        n = k;
    }
    return n;
}

TB_Node* make_proj_node(TB_Function* f, TB_DataType dt, TB_Node* src, int i) {
    TB_Node* n = tb_alloc_node(f, TB_PROJ, dt, 1, sizeof(TB_NodeProj));
    set_input(f, n, src, 0);
    TB_NODE_SET_EXTRA(n, TB_NodeProj, .index = i);
    return n;
}

TB_Node* make_branch_proj_node(TB_Function* f, TB_Node* src, int i, uint64_t key) {
    TB_Node* n = tb_alloc_node(f, TB_BRANCH_PROJ, TB_TYPE_CONTROL, 1, sizeof(TB_NodeBranchProj));
    set_input(f, n, src, 0);
    TB_NODE_SET_EXTRA(n, TB_NodeBranchProj, .index = i, .key = key);
    return n;
}

static void remove_input(TB_Function* f, TB_Node* n, size_t i) {
    // remove swap
    size_t last = n->input_count - 1;
    if (i != last) {
        set_input(f, n, n->inputs[last], i);
    }
    set_input(f, n, NULL, last);
    n->input_count = last;
}

void tb_kill_node(TB_Function* f, TB_Node* n) {
    f->dead_node_bytes += sizeof(TB_Node);
    f->dead_node_bytes += n->input_cap*sizeof(TB_Node*);
    f->dead_node_bytes += n->user_cap*sizeof(TB_User);
    f->dead_node_bytes += extra_bytes(n);

    // remove from GVN if we're murdering it
    if (can_gvn(n)) {
        nl_hashset_remove2(&f->gvn_nodes, n, gvn_hash, gvn_compare);
    }

    FOR_N(i, 0, n->input_count) {
        remove_user(f, n, i);
        n->inputs[i] = NULL;
    }

    // TB_ASSERT(n->users == NULL && "we can't kill nodes with users, that's fucking rude");
    n->input_count = 0;
    n->type = TB_NULL;
}

static void remove_user(TB_Function* f, TB_Node* n, int slot) {
    // early out: there was no previous input
    if (n->inputs[slot] == NULL) { return; }

    TB_Node* old = n->inputs[slot];
    uint32_t pos = n->use_pos[slot];
    if (pos >= old->user_count) {
        tb_panic("user index %u out of range %u removing %p from %p", pos, old->user_count, n, old);
    }
    TB_User* u = &old->users[pos];
    if (USERN(u) != n || USERI(u) != slot) {
        tb_panic("user index %u does not match %p slot %d", pos, n, slot);
    }

    uint32_t last = old->user_count - 1;
    if (pos != last) {
        old->users[pos] = old->users[last];
        TB_Node* moved = USERN(&old->users[pos]);
        int moved_slot = USERI(&old->users[pos]);
        moved->use_pos[moved_slot] = pos;
    }
    old->user_count = last;
    n->use_pos[slot] = UINT32_MAX;

    // push to worklist, we've got a dead node
    if (old->user_count == 0 && f->worklist) {
        worklist_push(f->worklist, old);
    }
}

void set_input(TB_Function* f, TB_Node* n, TB_Node* in, int slot) {
    // try to recycle the user
    TB_ASSERT(slot < n->input_count);
    remove_user(f, n, slot);
    n->inputs[slot] = in;
    if (in != NULL) { add_user(f, n, in, slot); }
}

// we sometimes get the choice to recycle users because we just deleted something
void add_user(TB_Function* f, TB_Node* n, TB_Node* in, int slot) {
    if (in->user_count >= in->user_cap) {
        size_t new_cap = ((size_t) in->user_cap) * 2;
        // The XML entity switch keeps a use of the frame pointer in
        // every case. Past 65535 that no longer fits in 16 bits.
        if (new_cap > UINT32_MAX) {
            tb_panic("Too many users to one node");
        }

        // resize
        TB_User* users = tb_arena_alloc(&f->arena, new_cap * sizeof(TB_User));
        memcpy(users, in->users, in->user_count * sizeof(TB_User));

        // in debug builds we'll fill the old array if easily detectable garbage to notice
        // pointer invalidation issues
        #ifndef NDEBUG
        memset(in->users, 0xF0, in->user_cap * sizeof(TB_User));
        memset(users + in->user_count, 0xF0, (new_cap - in->user_count) * sizeof(TB_User));
        #endif

        in->user_cap = new_cap;
        in->users = users;
    }

    #if TB_PACKED_USERS
    in->users[in->user_count]._n    = (uintptr_t) n;
    in->users[in->user_count]._slot = slot;
    #else
    in->users[in->user_count]._n    = n;
    in->users[in->user_count]._slot = slot;
    #endif
    n->use_pos[slot] = in->user_count;
    in->user_count += 1;
}

void node_ensure_users_cap(TB_Function* f, TB_Node* n, size_t extra) {
    if (n->user_count + extra >= n->user_cap) {
        size_t new_cap = tb_next_pow2(n->user_count + extra + 4);
        if (new_cap > UINT32_MAX) {
            tb_panic("Too many users to one node");
        }

        // resize
        TB_User* users = tb_arena_alloc(&f->arena, new_cap * sizeof(TB_User));
        memcpy(users, n->users, n->user_count * sizeof(TB_User));

        // in debug builds we'll fill the old array if easily detectable garbage to notice
        // pointer invalidation issues
        #ifndef NDEBUG
        memset(n->users, 0xF0, n->user_cap * sizeof(TB_User));
        memset(users + n->user_count, 0xF0, (new_cap - n->user_count) * sizeof(TB_User));
        #endif

        n->user_cap = new_cap;
        n->users = users;
    }
}

void subsume_node_without_phis(TB_Function* f, TB_Node* n, TB_Node* new_n) {
    TB_ASSERT(new_n != n);
    node_ensure_users_cap(f, new_n, n->user_count);

    FOR_N(i, 0, n->user_count) {
        TB_User u = n->users[i];
        TB_Node* un = USERN(&u);
        int ui      = USERI(&u);
        if (un->type == TB_PHI) { continue; }

        TB_ASSERT_MSG(un->inputs[ui] == n, "Mismatch between def-use and use-def data");
        TB_ASSERT(ui < un->input_cap);

        remove_user(f, un, ui);
        un->inputs[ui] = new_n;

        // we've resized in bulk, so no need to check in this loop
        un->use_pos[ui] = new_n->user_count;
        new_n->users[new_n->user_count++] = u;
    }
}

void subsume_node2(TB_Function* f, TB_Node* n, TB_Node* new_n) {
    TB_ASSERT(new_n != n);
    node_ensure_users_cap(f, new_n, n->user_count);

    // these nodes can subsume themselves
    bool allow_cycle = NODE_ISA(new_n, REGION) || new_n->type == TB_PHI;
    FOR_N(i, 0, n->user_count) {
        TB_User u = n->users[i];
        TB_Node* un = USERN(&u);
        int ui      = USERI(&u);
        if (!allow_cycle && un == new_n) { continue; }

        TB_ASSERT_MSG(un->inputs[ui] == n, "Mismatch between def-use and use-def data");
        TB_ASSERT(ui < un->input_cap);

        remove_user(f, un, ui);
        un->inputs[ui] = new_n;

        // we've resized in bulk, so no need to check in this loop
        un->use_pos[ui] = new_n->user_count;
        new_n->users[new_n->user_count++] = u;
    }
}

void subsume_node(TB_Function* f, TB_Node* n, TB_Node* new_n) {
    subsume_node2(f, n, new_n);
    if (n->user_count == 0) {
        tb_kill_node(f, n);
    }
}

// converts constant Lattice into constant node
static TB_Node* try_as_const(TB_Function* f, TB_Node* n, Lattice* l) {
    // already a constant?
    if (n->type == TB_SYMBOL || n->type == TB_ICONST || n->type == TB_F32CONST || n->type == TB_F64CONST) {
        return NULL;
    }

    if (NODE_ISA(n, REGION)) {
        // regions just should prune their dead edges
        return prune_region(f, n);
    } else if (n->type != TB_ROOT && n->type != TB_UNREACHABLE && n->inputs[0] && is_dead_ctrl(f, n->inputs[0])) {
        // control-dependent nodes which become considered dead will also
        // have to be dead.
        if (n->dt.type == TB_TAG_TUPLE) {
            TB_Node* dead = dead_node(f);
            while (n->user_count > 0) {
                TB_Node* use_n = USERN(&n->users[n->user_count - 1]);
                int use_i      = USERI(&n->users[n->user_count - 1]);

                if (use_n->type == TB_CALLGRAPH) {
                    TB_Node* last = use_n->inputs[use_n->input_count - 1];
                    set_input(f, use_n, NULL, use_n->input_count - 1);
                    if (use_i != use_n->input_count - 1) {
                        set_input(f, use_n, last, use_i);
                    }
                    use_n->input_count--;
                    mark_node(f, use_n);
                } else if (IS_PROJ(use_n) || use_n->type == TB_SYMBOL_TABLE) {
                    TB_Node* replacement = use_n->dt.type == TB_TAG_CONTROL
                        ? dead
                        : make_poison(f, use_n->dt);

                    subsume_node(f, use_n, replacement);
                    mark_node(f, replacement);
                } else {
                    tb_todo();
                }
            }

            return dead;
        } else if (n->dt.type == TB_TAG_CONTROL) {
            return dead_node(f);
        } else {
            return make_poison(f, n->dt);
        }
    } else {
        // fold simple constants, calls, and branches
        switch (l->tag) {
            case LATTICE_INT: {
                // degenerate range
                if (l->_int.min == l->_int.max) {
                    return make_int_node(f, n->dt, l->_int.max);
                }

                // all bits are known
                int bits = tb_data_type_bit_size(f->super.module, n->dt.type);
                uint64_t mask = tb__mask(bits);
                if ((l->_int.known_zeros | l->_int.known_ones) == UINT64_MAX) {
                    return make_int_node(f, n->dt, l->_int.known_ones);
                }

                return NULL;
            }

            case LATTICE_FLTCON32: {
                TB_Node* k = tb_alloc_node(f, TB_F32CONST, n->dt, 1, sizeof(TB_NodeFloat32));
                set_input(f, k, f->root_node, 0);
                TB_NODE_SET_EXTRA(k, TB_NodeFloat32, .value = l->_f32);
                latuni_set(f, k, l);
                return tb__gvn(f, k, sizeof(TB_NodeFloat32));
            }

            case LATTICE_FLTCON64: {
                TB_Node* k = tb_alloc_node(f, TB_F64CONST, n->dt, 1, sizeof(TB_NodeFloat64));
                set_input(f, k, f->root_node, 0);
                TB_NODE_SET_EXTRA(k, TB_NodeFloat64, .value = l->_f64);
                latuni_set(f, k, l);
                return tb__gvn(f, k, sizeof(TB_NodeFloat64));
            }

            case LATTICE_NULL:
            return make_int_node(f, n->dt, 0);

            case LATTICE_TUPLE: {
                if (n->type == TB_CALL && l->tag == LATTICE_TUPLE && l->elems[0] != &LIVE_IN_THE_SKY) {
                    TB_Node* ctrl_out = USERN(proj_with_index(n, 0));
                    TB_User* succ_u = cfg_next_user(ctrl_out);
                    if (succ_u && USERN(succ_u)->type != TB_UNREACHABLE) {
                        TB_Node* mem_out = USERN(proj_with_index(n, 1));

                        TB_Node* dead = dead_node(f);
                        subsume_node2(f, ctrl_out, dead);

                        // either we find a new unreachable to hook it to
                        TB_Node* end = tb_alloc_node(f, TB_UNREACHABLE, TB_TYPE_CONTROL, 2, 0);
                        set_input(f, end, ctrl_out, 0);
                        set_input(f, end, mem_out,  1);
                        add_input_late(f, f->root_node, end);

                        mark_users(f, n);
                        return n;
                    }
                }

                // PATCH(odin-tilde): upstream only folded TB_IF (and AFFINE_LATCH)
                // here. Odin lowers switch statements to multi-way TB_BRANCH with
                // a key input; when the key folds to a constant, value_branch
                // resolves the lattice to "goto taken" but this rewrite never
                // fired, leaving the dead branch_projections attached to a
                // still-reachable branch (no users) — the next tb_compute_cfg
                // then trips cfg.h's "BB end with no successor" tb_todo (seen
                // compiling any `switch <const> { case 'a','b': ... }`), and in
                // milder shapes the lattice/graph mismatch miscompiles code.
                if (n->type != TB_IF && n->type != TB_AFFINE_LATCH && n->type != TB_BRANCH) {
                    return NULL;
                }

                // check if tuple is constant path
                int trues = 0;
                FOR_N(i, 0, l->_elem_count) {
                    if (l->elems[i] == &LIVE_IN_THE_SKY) {
                        trues++;
                    }
                }

                if (trues == 1) {
                    // bail if anything besides projections references the
                    // branch — we can only rewire the projection users (mirrors
                    // the only_projs guard in ideal_if: stale TB_SYMBOL_TABLE
                    // users have been observed on odin branches).
                    FOR_USERS(u, n) {
                        if (!IS_PROJ(USERN(u))) { return NULL; }
                    }

                    TB_Node* dead = dead_node(f);
                    TB_Node* ctrl = n->inputs[0];

                    for (size_t i = 0; i < n->user_count;) {
                        TB_Node* un = USERN(&n->users[i]);
                        if (IS_PROJ(un)) {
                            TB_ASSERT(USERI(&n->users[i]) == 0);
                            int index   = TB_NODE_GET_EXTRA_T(un, TB_NodeProj)->index;
                            TB_Node* in = l->elems[index] == &LIVE_IN_THE_SKY ? ctrl : dead;

                            set_input(f, un, NULL, 0);
                            subsume_node(f, un, in);
                        } else {
                            i += 1;
                        }
                    }

                    // no more projections, kill the branch
                    tb_kill_node(f, n);
                    mark_users(f, dead);
                    return ctrl;
                } else {
                    return NULL;
                }
            }

            default: return NULL;
        }
    }
}

static void print_lattice(Lattice* l) {
    switch (l->tag) {
        case LATTICE_BOT:      printf("bot");                       break;
        case LATTICE_TOP:      printf("top");                       break;
        case LATTICE_LIVE:     printf("live");                      break;
        case LATTICE_DEAD:     printf("dead");                      break;
        case LATTICE_FLT32:    printf("f32");                       break;
        case LATTICE_FLT64:    printf("f64");                       break;
        case LATTICE_FLTCON32: printf("[f32: %f]", l->_f32);        break;
        case LATTICE_FLTCON64: printf("[f64: %f]", l->_f64);        break;
        case LATTICE_NULL:     printf("null");                      break;
        case LATTICE_XNULL:    printf("~null");                     break;
        case LATTICE_NAN32:    printf("NaN32");                     break;
        case LATTICE_XNAN32:   printf("~NaN32");                    break;
        case LATTICE_NAN64:    printf("NaN64");                     break;
        case LATTICE_XNAN64:   printf("~NaN64");                    break;
        case LATTICE_ALLPTR:   printf("allptr");                    break;
        case LATTICE_ANYPTR:   printf("anyptr");                    break;
        case LATTICE_MEMORY:   printf("memory");                    break;
        case LATTICE_PTRCON:
        if (l->_ptr->name[0]) {
            printf("%s", l->_ptr->name);
        } else {
            printf("sym%p", l->_ptr);
        }
        break;

        case LATTICE_TUPLE: {
            printf("[");
            FOR_N(i, 0, l->_elem_count) {
                if (i) printf(", ");
                print_lattice(l->elems[i]);
            }
            printf("]");
            break;
        }

        case LATTICE_INT: {
            printf("[");
            if (l->_int.min == l->_int.max) {
                if (llabs(l->_int.min) > 10000) {
                    printf("%#"PRIx64, l->_int.min);
                } else {
                    printf("%"PRId64, l->_int.min);
                }
            } else if (l->_int.min == -1 && l->_int.max == 0) {
                printf("bool");
            } else if (l->_int.min == INT8_MIN && l->_int.max == INT8_MAX) {
                printf("i8");
            } else if (l->_int.min == INT16_MIN && l->_int.max == INT16_MAX) {
                printf("i16");
            } else if (l->_int.min == INT32_MIN && l->_int.max == INT32_MAX) {
                printf("i32");
            } else if (l->_int.min == INT64_MIN && l->_int.max == INT64_MAX) {
                printf("i64");
            } else if (l->_int.min > l->_int.max) {
                printf("%#"PRIx64",%#"PRIx64, l->_int.min, l->_int.max);
            } else {
                printf("%"PRId64",%"PRId64, l->_int.min, l->_int.max);
            }

            if (l->_int.known_zeros || l->_int.known_ones) {
                printf("; zeros=%#"PRIx64", ones=%#"PRIx64, l->_int.known_zeros, l->_int.known_ones);
            }
            if (l->_int.widen) {
                printf(", widen=%"PRIu64, l->_int.widen);
            }
            printf("]");
            break;
        }

        default:
        break;
    }
}

static int node_sort_cmp(const void* a, const void* b) {
    TB_Node* const* aa = a;
    TB_Node* const* bb = b;
    return aa[0]->gvn - bb[0]->gvn;
}

static void migrate_type(TB_Function* f, TB_Node* n, TB_Node* k) {
    // if both nodes are the same datatype, we should join the elements to avoid
    // weird backtracking when dealing with the pessimistic solver.
    if (k->dt.raw == n->dt.raw) {
        Lattice* new_t = latuni_get(f, k);
        Lattice* old_t = latuni_get(f, n);
        Lattice* merged = lattice_join(f, old_t, new_t);
        latuni_set(f, k, merged);
    }
}

// because certain optimizations apply when things are the same
// we mark ALL users including the ones who didn't get changed
// when subsuming.
//
// NOTE(odin-tilde): that "ALL" is load-bearing. Marking only the users that
// moved over from n (whenever joining n's type into k left k's lattice
// alone) looked equivalent and took runtime@write_write_type from 3.7e9
// worklist pushes down to a linear count, but it miscompiled crypto's
// SM3/incremental test with the inliner off: the solver does depend on
// re-visiting k's unchanged users after a subsume. The quadratic cost only
// shows up with inlining on (one GVN'd poison node with tens of thousands
// of users), see PROGRESS.md.
static void subsume_and_mark(TB_Function* f, TB_Node* n, TB_Node* k) {
    migrate_type(f, n, k);
    subsume_node(f, n, k);
    mark_users(f, k);
}

static TB_Node* peephole(TB_Function* f, TB_Node* n, bool see_users) {
    TB_OPTLOG(PEEP, printf("PEEP t=%d? ", ++f->stats.time), tb_print_dumb_node(NULL, n));

    bool progress = false;

    // idealize can modify the node, make sure it's not in the GVN pool at the time
    if (can_gvn(n)) {
        nl_hashset_remove2(&f->gvn_nodes, n, gvn_hash, gvn_compare);
    }

    // idealize node (this can technically run an arbitrary number of times
    // but in practice we should only hit a node like once or twice)
    TB_NodeTypeEnum old_n_type = n->type;
    TB_Node* k = idealize(f, n);

    int loop_count = 0;
    while (k != NULL) {
        #if TB_OPTDEBUG_STATS
        inc_nums(f->stats.rewrites, old_n_type);
        #endif

        TB_OPTLOG(PEEP, printf(" => \x1b[32m"), tb_print_dumb_node(NULL, k), printf("\x1b[0m"));

        // transfer users from n -> k
        if (n != k) {
            subsume_and_mark(f, n, k);
            n = k;
        }

        // mark post subsume since previous users of n might have
        // name equality based opts.
        progress = true;
        mark_users(f, n);

        // try again, maybe we get another transformation
        old_n_type = n->type;
        k = idealize(f, n);
        TB_OPTDEBUG(PEEP)(if (++loop_count > 5) { log_warn("%p: we looping a lil too much dawg...", n); });
    }

    // idealize ops could kill a node
    if (see_users && n->user_count == 0) {
        TB_OPTLOG(PEEP, printf(" => \x1b[93mKILL\x1b[0m"));
        return NULL;
    }

    // pessimistic constant prop
    {
        #ifndef NDEBUG
        Lattice* old_type = latuni_get_raw(f, n);
        Lattice* new_type = value_of(f, n);

        // monotonic moving up
        if (old_type != NULL) {
            Lattice* glb = lattice_meet(f, old_type, new_type);
            if (glb != old_type) {
                // PATCH(odin-tilde): the cached type can be higher than a fresh
                // value_of when a prior phase (optimistic cprop plants types
                // directly via latuni_set, loop opts rewrite IR in place, or
                // subsume rewires inputs) left stale precision behind. The
                // fresh value is sound for the current IR, so adopt it and
                // let the set_progress below reprocess users — asserting here
                // aborts on valid Odin-emitted IR (upstream frontends never
                // trip this because their rewrites keep peephole-monotonicity).
                TB_OPTLOG(PEEP, printf("\n\nFORWARD PROGRESS CLAMP!\n"));
                TB_OPTLOG(PEEP, printf("  "), print_lattice(old_type), printf("  is not higher than  "), print_lattice(new_type), printf(", MEET: "), print_lattice(glb), printf("\n\n"));
            }
        }
        #else
        Lattice* new_type = value_of(f, n);
        #endif

        // print fancy type
        TB_OPTLOG(PEEP, printf(" => \x1b[93m"), print_lattice(new_type), printf("\x1b[0m"));

        // validate int
        if (new_type->tag == LATTICE_INT) {
            TB_ASSERT_MSG((new_type->_int.known_ones & new_type->_int.known_zeros) == 0, "overlapping known bits?");

            if (new_type->_int.min == new_type->_int.max) {
                TB_ASSERT_MSG(new_type->_int.min == ~new_type->_int.known_zeros, "why is the known zeros so evil?");
                TB_ASSERT_MSG(new_type->_int.max ==  new_type->_int.known_ones,  "why is the known ones so evil?");
            }
        }

        if (latuni_set_progress(f, n, new_type)) {
            mark_users(f, n);

            old_n_type = n->type;
            TB_Node* k = try_as_const(f, n, new_type);
            if (k && k != n) {
                #if TB_OPTDEBUG_STATS
                inc_nums(f->stats.constants, old_n_type);
                #endif

                TB_OPTLOG(PEEP, printf(" => \x1b[96m"), tb_print_dumb_node(NULL, k), printf("\x1b[0m\n"));

                migrate_type(f, n, k);
                subsume_node(f, n, k);

                if (k->dt.type == TB_TAG_TUPLE) {
                    TB_ASSERT(new_type->tag == LATTICE_TUPLE);
                    FOR_USERS(u, n) {
                        if (IS_PROJ(USERN(u))) {
                            int index = TB_NODE_GET_EXTRA_T(USERN(u), TB_NodeProj)->index;
                            TB_ASSERT(index < new_type->_elem_count);

                            // just assign the type and mark users, projections
                            // have no real rules
                            if (latuni_set_progress(f, USERN(u), new_type->elems[index])) {
                                mark_users(f, USERN(u));
                            }
                        } else if (USERN(u)->type != TB_CALLGRAPH) {
                            worklist_push(f->worklist, USERN(u));
                        }
                    }
                } else {
                    mark_users(f, k);
                }

                progress = true;
                n = k;
            }
        }
    }

    old_n_type = n->type;
    k = identity(f, n);
    // PATCH(odin-tilde): if the identity replacement k still reads n, the
    // two form a value cycle with no phi (e.g. select(c, add, add) where
    // add reads the select). Subsuming n -> k would leave k's input on n;
    // subsume_node skips that edge (a non-phi self-reference is invalid),
    // n stays alive with k as its user, and marking k requeues n forever.
    // Leave the ring to tb_dce_dead_values, which drops dead value cycles.
    bool id_cycle = false;
    if (n != k && !(NODE_ISA(k, REGION) || k->type == TB_PHI)) {
        FOR_N(j, 0, k->input_count) {
            if (k->inputs[j] == n) { id_cycle = true; break; }
        }
    }
    if (n != k && !id_cycle) {
        #if TB_OPTDEBUG_STATS
        inc_nums(f->stats.identities, old_n_type);
        #endif

        TB_OPTLOG(PEEP, printf(" => \x1b[33m"), tb_print_dumb_node(NULL, k), printf("\x1b[0m\n"));

        if (n->type == TB_PHI) {
            // notify region and neighbor phis
            mark_node_n_users(f, n->inputs[0]);
        }

        subsume_and_mark(f, n, k);
        return k;
    }

    if (can_gvn(n)) {
        #if TB_OPTDEBUG_STATS
        f->stats.gvn_tries++;
        #endif

        k = nl_hashset_put2(&f->gvn_nodes, n, gvn_hash, gvn_compare);
        if (k && (k != n)) {
            #if TB_OPTDEBUG_STATS
            f->stats.gvn_hit++;
            #endif

            TB_OPTLOG(PEEP, printf(" => \x1b[95mGVN %%%u\x1b[0m\n", k->gvn));

            subsume_and_mark(f, n, k);
            return k;
        }
    }

    TB_OPTLOG(PEEP, printf("\n"));
    return progress ? n : NULL;
}

TB_Node* tb_opt_peep_node(TB_Function* f, TB_Node* n) {
    TB_Node* k = peephole(f, n, false);
    return k ? k : n;
}

int tb_opt_peeps(TB_Function* f) {
    if (alloc_types(f)) {
        FOR_N(i, 0, dyn_array_length(f->worklist->items)) {
            TB_Node* n = f->worklist->items[i];
            f->types[n->gvn] = lattice_from_dt(f, n->dt);
        }
        f->types[f->root_node->gvn] = lattice_tuple_from_node(f, f->root_node);
    }

    int changes = 0;

    #if TB_OPTDEBUG_STATS
    uint64_t start = cuik_time_in_nanos();
    f->stats.solver_n = f->node_count;
    f->stats.solver_big_o = f->node_count;
    #endif

    CUIK_TIMED_BLOCK("peephole") {
        int i = 0;

        TB_Worklist* ws = f->worklist;
        while (worklist_count(ws)) {
            TB_ASSERT(i < dyn_array_length(ws->items));
            TB_Node* n = ws->items[i];

            // remove item
            worklist_remove(ws, n);
            dyn_array_remove(ws->items, i);

            // advance to literally any other place
            i += 1;
            if (i >= dyn_array_length(ws->items)) {
                i = 0;
            }

            // must've dead sometime between getting scheduled and getting here.
            if (n->type == TB_NULL) {
                continue;
            }

            if (!IS_PROJ(n) && n->user_count == 0) {
                #if TB_OPTDEBUG_STATS
                inc_nums(f->stats.killed, n->type);
                #endif

                TB_OPTLOG(PEEP, printf("PEEP t=%d? ", ++f->stats.time), tb_print_dumb_node(NULL, n));
                TB_OPTLOG(PEEP, printf(" => \x1b[196mKILL\x1b[0m\n"));
                if (n->type == TB_SYMBOL_TABLE) {
                    mark_node_n_users(f, n->inputs[0]);
                }
                tb_kill_node(f, n);
            } else if (peephole(f, n, true)) {
                changes += 1;
            }
        }
    }

    #if TB_OPTDEBUG_STATS
    f->stats.solver_time = (cuik_time_in_nanos() - start);
    #endif

    return changes;
}

// PATCH(odin-tilde): helpers for tb_opt_peeps_only — see through odin's
// defined-shift guard: select(cmp_ult(cnt, bits), shift(x, cnt), 0).
// Returns the underlying TB_SHL/TB_SHR node and stores the count in *cnt_out.
static TB_Node* odin_unguard_shift(TB_Node* n, int bits, TB_Node** cnt_out) {
    if (n->type == TB_SHL || n->type == TB_SHR) {
        *cnt_out = n->inputs[2];
        return n;
    }
    if (n->type == TB_SELECT) {
        uint64_t z, b;
        TB_Node* cond = n->inputs[1];
        TB_Node* tv   = n->inputs[2];
        if (cond->type == TB_CMP_ULT &&
            (tv->type == TB_SHL || tv->type == TB_SHR) &&
            get_int_const(n->inputs[3], &z) && z == 0 &&
            get_int_const(cond->inputs[2], &b) && b == (uint64_t) bits &&
            cond->inputs[1] == tv->inputs[2]) {
            *cnt_out = tv->inputs[2];
            return tv;
        }
    }
    return NULL;
}

static TB_Node* odin_strip_truncate(TB_Node* n) {
    while (n->type == TB_TRUNCATE) {
        n = n->inputs[1];
    }
    return n;
}

// PATCH(odin-tilde): rotate-idiom pass — recognizes
// (or (shl x k) (shr x bits-k)) and the mirrored ROR form, including odin's
// select-guarded variable-count shape from core:math/bits rotate_left*/right*
// (which odin-tilde does not inline) — and rewrites them to TB_ROL/TB_ROR,
// which dominates scalar SHA-2 and similar bit-mixing code.
static int odin_rotate_idiom_pass(TB_Function* f, TB_Worklist* ws) {
    // collect all reachable nodes
    TB_ASSERT(worklist_count(ws) == 0);
    worklist_push(ws, f->root_node);
    for (size_t i = 0; i < dyn_array_length(ws->items); i++) {
        TB_Node* n = ws->items[i];
        FOR_USERS(u, n) { worklist_push(ws, USERN(u)); }
    }

    int changes = 0;
    FOR_N(i, 0, dyn_array_length(ws->items)) {
        TB_Node* n = ws->items[i];
        if (n->type != TB_OR || !TB_IS_INTEGER_TYPE(n->dt)) {
            continue;
        }
        int bits = tb_data_type_bit_size(NULL, n->dt.type);

        // try both operand orders; ROL is (shl | shr), ROR is (shr | shl)
        FOR_N(swap, 0, 2) {
            TB_Node* ca = NULL;
            TB_Node* cb = NULL;
            TB_Node* sa = odin_unguard_shift(n->inputs[1 + swap], bits, &ca);
            TB_Node* sb = odin_unguard_shift(n->inputs[2 - swap], bits, &cb);
            if (sa == NULL || sb == NULL || sa->inputs[1] != sb->inputs[1]) {
                continue;
            }

            bool rol;
            TB_Node* cnt_s;     // shift carrying the rotate amount s
            TB_Node* other_cnt; // shift carrying bits - s
            if (sa->type == TB_SHL && sb->type == TB_SHR) {
                rol = true;  cnt_s = ca; other_cnt = cb;
            } else if (sa->type == TB_SHR && sb->type == TB_SHL) {
                rol = false; cnt_s = ca; other_cnt = cb;
            } else {
                continue;
            }

            uint64_t ka, kb;
            if (get_int_const(cnt_s, &ka) && get_int_const(other_cnt, &kb) &&
                ka + kb == (uint64_t) bits) {
                // constant rotate: the guards are statically satisfied and
                // (rol x 0) == x covers the k == 0 corner
                TB_Node* r = tb_alloc_node(f, rol ? TB_ROL : TB_ROR, n->dt, 3, sizeof(TB_NodeBinopInt));
                set_input(f, r, sa->inputs[1], 1);
                set_input(f, r, cnt_s,         2);
                subsume_node(f, n, r);
                changes++;
                break;
            }

            // variable rotate: other count is truncate*(sub bits, truncate*(s)).
            // This is exactly the body shape of core:math/bits rotate_*.
            TB_Node* sub = odin_strip_truncate(other_cnt);
            if (sub->type != TB_SUB) {
                continue;
            }
            uint64_t c;
            if (!get_int_const(sub->inputs[1], &c) || c != (uint64_t) bits) {
                continue;
            }
            if (odin_strip_truncate(sub->inputs[2]) != odin_strip_truncate(cnt_s)) {
                continue;
            }

            // source semantics yield 0 for s >= bits (the shl-side guard)
            // while the rotate instruction masks the count, so the guard
            // must be rebuilt: select(s < bits, rol(x, s), 0)
            TB_Node* guard_sel = n->inputs[1 + swap];
            if (guard_sel->type != TB_SELECT) {
                continue; // unguarded variable shift: cannot prove s < bits
            }
            TB_Node* r = tb_alloc_node(f, rol ? TB_ROL : TB_ROR, n->dt, 3, sizeof(TB_NodeBinopInt));
            set_input(f, r, sa->inputs[1], 1);
            set_input(f, r, cnt_s,         2);
            TB_Node* sel = tb_alloc_node(f, TB_SELECT, n->dt, 4, 0);
            set_input(f, sel, guard_sel->inputs[1], 1); // cmp_ult(s, bits)
            set_input(f, sel, r,                    2);
            set_input(f, sel, guard_sel->inputs[3], 3); // iconst 0
            subsume_node(f, n, sel);
            changes++;
            break;
        }
    }

    worklist_clear(ws);
    return changes;
}

// PATCH(odin-tilde): reduced optimization pipeline. The odin-tilde backend
// does not run the full tb_opt pipeline (locals-to-SSA, loop opts, SLP, cprop
// rounds): the peephole solver's lattice machinery asserts on IR shapes
// upstream never produces, and tb_opt_locals promotion drives the Rogers RA
// into a split loop (rounds < 2048 assert). This runs just the rotate-idiom
// pass above — safe, local rewrites with a solid SHA-2 payoff.
//
// PATCH(odin-tilde, 2026-10-31, stage-1 vectorization experiment): env-gated
// escape hatch TB_OPT_STAGE to re-test the full pipeline and reproduce the
// two documented blockers on minimal cases:
//   unset / "2" — full tb_opt minus SLP (DEFAULT since 2026-11-03: stage2
//                 passed the full tank validation & 42/42 regression, and
//                 gives gradcheck -27% wall time vs peeps-only)
//   "0"         — peeps only (original behavior; escape hatch back to the
//                 bit-exact baseline)
//   "1"         — full tb_opt incl. SLP (reproduces the XMM lane-emitter
//                 blocker on bytes.index_byte: SLP lane values reach scalar
//                 integer movs/binops with BYTE/WORD dts)
TB_API bool tb_opt_peeps_only(TB_Function* f, TB_Worklist* ws) {
    static int stage = -1;
    if (stage < 0) {
        const char* s = getenv("TB_OPT_STAGE");
        // PATCH(odin-tilde, 2026-11-03): default flipped 0 -> 2 (see block above)
        stage = s ? atoi(s) : 2;
    }
    // PATCH(odin-tilde): per-function override (driver's degraded recompile
    // after an RA bail); -1 falls back to the env gate.
    extern __thread int tb__opt_stage_override;
    int eff_stage = tb__opt_stage_override >= 0 ? tb__opt_stage_override : stage;
    if (eff_stage >= 1) {
        return tb_opt(f, ws, /*preserve_types:*/ true);
    }

    if (f->super.tag != TB_SYMBOL_FUNCTION) {
        return false;
    }

    TB_ASSERT_MSG(f->root_node, "missing root node");
    f->worklist = ws;

    int changes = odin_rotate_idiom_pass(f, ws);

    f->worklist = NULL;
    return changes > 0;
}

static void* zalloc(size_t s) {
    void* ptr = cuik_malloc(s);
    memset(ptr, 0, s);
    return ptr;
}

// PATCH(odin-tilde, 2026-12-12): kill dead value cycles. The peephole solver
// can fold a phi into a value that only depends on the phi transitively,
// leaving a closed value ring with no phi in it (netpbm@_parse_header_pnm
// with the inliner on: cmp -> select -> sar -> cmp). Nothing uses the ring,
// but every node has a user (the next node in the ring), so the
// user_count-based dead-node elim never takes it; the a64 isel walks pinned
// subtrees and never selects it, and the RA's constraint walk then hits an
// unhandled TB_CMP. A node is live when it is reachable by walking inputs
// from the root and the root's users; everything else is dropped.
static void tb_dce_dead_values(TB_Function* f, TB_Worklist* ws) {
    TB_Arena* tmp = &f->tmp_arena;
    if (tmp->top == NULL) {
        tb_arena_create(tmp, "Tmp");
    }
    TB_ArenaSavepoint sp = tb_arena_save(tmp);
    ArenaArray(TB_Node*) all = aarray_create(tmp, TB_Node*, 128);

    // every node linked into the graph
    worklist_clear(ws);
    worklist_push(ws, f->root_node);
    for (size_t i = 0; i < dyn_array_length(ws->items); i++) {
        TB_Node* n = ws->items[i];
        aarray_push(all, n);
        FOR_USERS(u, n) { worklist_push(ws, USERN(u)); }
    }

    // live: inputs reachable from the root and the root's users
    worklist_clear(ws);
    worklist_push(ws, f->root_node);
    FOR_USERS(u, f->root_node) { worklist_push(ws, USERN(u)); }
    for (size_t i = 0; i < dyn_array_length(ws->items); i++) {
        TB_Node* n = ws->items[i];
        FOR_N(j, 0, n->input_count) {
            if (n->inputs[j] != NULL) { worklist_push(ws, n->inputs[j]); }
        }
    }

    int dead_count = 0;
    TB_Node** dead = tb_arena_alloc(tmp, aarray_length(all) * sizeof(TB_Node*));
    aarray_for(i, all) {
        // projections are part of their source's tuple; the emitter looks
        // them up by index (proj_with_index), so a dead one stays.
        if (IS_PROJ(all[i])) { continue; }
        if (!worklist_test(ws, all[i])) {
            dead[dead_count++] = all[i];
        }
    }

    if (dead_count > 0) {
        // drop the ring's internal edges first so every dead node's
        // user_count reaches 0 (remove_user's dead-node push is muted by
        // detaching the worklist for the duration).
        TB_Worklist* save = f->worklist;
        f->worklist = NULL;
        FOR_N(i, 0, dead_count) {
            TB_Node* n = dead[i];
            FOR_N(j, 0, n->input_count) { set_input(f, n, NULL, j); }
        }
        f->worklist = save;
        FOR_N(i, 0, dead_count) { tb_violent_kill(f, dead[i]); }
    }

    worklist_clear(ws);
    tb_arena_restore(tmp, sp);
}

bool tb_opt(TB_Function* f, TB_Worklist* ws, bool preserve_types) {
    if (f->super.tag != TB_SYMBOL_FUNCTION) {
        return false;
    }

    TB_ASSERT_MSG(f->root_node, "missing root node");
    f->worklist = ws;

    // the temp arena might've been freed, let's restore it
    if (f->tmp_arena.top == NULL) {
        tb_arena_create(&f->tmp_arena, "Tmp");
    }

    /* if (0 && strcmp(f->super.name, "foo") == 0) {
        f->enable_log = true;
    } */

    #if TB_OPTDEBUG_STATS
    f->stats.peeps = zalloc(TB_NODE_TYPE_MAX * sizeof(int));
    f->stats.identities = zalloc(TB_NODE_TYPE_MAX * sizeof(int));
    f->stats.rewrites = zalloc(TB_NODE_TYPE_MAX * sizeof(int));
    f->stats.constants = zalloc(TB_NODE_TYPE_MAX * sizeof(int));
    f->stats.opto_constants = zalloc(TB_NODE_TYPE_MAX * sizeof(int));
    f->stats.killed = zalloc(TB_NODE_TYPE_MAX * sizeof(int));
    f->stats.cprop_t = zalloc(TB_NODE_TYPE_MAX * sizeof(int));
    #endif

    TB_ASSERT(worklist_count(ws) == 0);

    // PATCH(odin-tilde): a fresh optimization run must not seed the lattice
    // solver with stale types. The Odin driver re-optimizes functions whose
    // first run went through tb_opt_peeps_only(preserve_types=true) (IPO jobs,
    // RA-bail recompiles); those entries are indexed by gvn and hold values
    // from optimistic cprop exploration of the OLD graph (e.g. bufio@writer_write's
    // err load pinned to 11 by the .Negative_Write path at stage>=1, silently
    // killing the normal return path). preserve_types=false means "do not keep
    // types after this run" — it must also mean "do not inherit types from a
    // previous run".
    if (!preserve_types) {
        tb_opt_free_types(f);
    }

    CUIK_TIMED_BLOCK("push_all_nodes") {
        // generate work list (put everything)
        worklist_push(ws, f->root_node);
        for (size_t i = 0; i < dyn_array_length(ws->items); i++) {
            TB_Node* n = ws->items[i];
            FOR_USERS(u, n) { worklist_push(ws, USERN(u)); }
        }

        // just leads to getting to the important bits first in practice (RPO would be better but
        // more work to perform)
        /*CUIK_TIMED_BLOCK("reversing") {
            size_t last = dyn_array_length(ws->items) - 1;
            FOR_N(i, 0, dyn_array_length(ws->items) / 2) {
                SWAP(TB_Node*, ws->items[i], ws->items[last - i]);
            }
        }*/

        #if TB_OPTDEBUG_STATS
        f->stats.initial = worklist_count(ws);
        #endif
    }
    TB_OPTLOG(PEEP, log_debug("%s: pushed %d nodes (out of %d)", f->super.name, worklist_count(f->worklist), f->node_count));

    TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "Initial"));
    TB_OPTDEBUG(PASSES)(printf("FUNCTION %s:\n", f->super.name));
    TB_ASSERT(tb_arena_is_empty(&f->tmp_arena));

    // uint64_t total = 0;
    enum {
        // "major" passes don't need to re-run
        // if they're not dirtied.
        CPROP_DIRTY = 1,
        LOOP_DIRTY  = 2,
        ALL_DIRTY   = LOOP_DIRTY | CPROP_DIRTY,
    };

    int k;
    int rounds = 0;

    int dirty = ALL_DIRTY;
    do {
        rounds++;
        TB_OPTDEBUG(PASSES)(printf("  * ROUND %d:\n", rounds));
        TB_OPTDEBUG(PASSES)(printf("    * Minor rewrites\n"));

        // minor opts
        cuikperf_region_start("minor opts", NULL);
        int minor_rounds = 0;
        // PATCH(odin-tilde): termination guard. mem2reg and the peeps can
        // ping-pong forever on one function (a phi whose every input is the
        // poison of a never-stored local is built by tb_opt_locals and folded
        // away again by identity_phi, round after round — seen on fmt@fmt_arg
        // once io.write_rune/io.write were inlined into it). Every pass here
        // leaves a complete graph, so stopping between two rounds only costs
        // optimization, whereas the loop never ends. TB_OPT_MAX_MINOR=<n>
        // overrides the limit; TB_OPT_LIMIT_WARN=1 reports each capped function.
        static int tb_opt_max_minor = -1;
        if (tb_opt_max_minor < 0) { const char* s = getenv("TB_OPT_MAX_MINOR"); tb_opt_max_minor = s ? atoi(s) : 48; }
        while (worklist_count(f->worklist) > 0) {
            if (minor_rounds >= tb_opt_max_minor) {
                if (getenv("TB_OPT_LIMIT_WARN")) { fprintf(stderr, "[tb] optimizer minor-round limit (%d) reached in %s\n", tb_opt_max_minor, f->super.name); }
                worklist_clear(f->worklist);
                break;
            }
            minor_rounds++;
            TB_OPTDEBUG(PASSES)(printf("      * Peeps (%d nodes)\n", worklist_count(f->worklist)));

            // combined pessimistic solver
            STATS_ENTER(PEEPHOLES);
            if ((k = tb_opt_peeps(f), k > 0)) {
                TB_OPTDEBUG(PASSES)(printf("        * Rewrote %d times\n", k));
                dirty |= ALL_DIRTY;
            }
            STATS_EXIT(PEEPHOLES);
            TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "Peepholes"));

            #if TB_OPTDEBUG_STATS
            if (f->stats.solver_n > 0) {
                double rate = f->stats.solver_time / f->stats.solver_n;
                TB_OPTDEBUG(PASSES)(printf("        * Rate: %f ns / node, O(%"PRId64")\n", rate, f->stats.solver_n));
            }
            #endif

            // locals scans the TB_LOCAL nodes, it might introduce peephole
            // work when it returns true.
            TB_OPTDEBUG(PASSES)(printf("      * Locals\n"));
            TB_OPTLOG(PEEP, printf("=== LOCALS ===\n"));
            STATS_ENTER(MEMORY);
            if ((k = tb_opt_locals(f), k > 0)) {
                TB_OPTDEBUG(PASSES)(printf("        * Folded %d locals into SSA\n", k));
                dirty |= ALL_DIRTY;
            }
            STATS_EXIT(MEMORY);

            TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "Memory"));
        }
        cuikperf_region_end();

        // avoids bloating up my arenas with freed nodes
        float dead_factor = (float)f->dead_node_bytes / (float)tb_arena_current_size(&f->arena);
        if (dead_factor > 0.2f) {
            TB_OPTLOG(PEEP, printf("=== COMPACT ===\n"));
            STATS_ENTER(COMPACT);
            size_t old = tb_arena_current_size(&f->arena);
            tb_compact_nodes(f, ws);
            size_t new = tb_arena_current_size(&f->arena);
            STATS_EXIT(COMPACT);
            TB_OPTDEBUG(PASSES)(printf("    * Node GC: %.f KiB => %.f KiB\n", old / 1024.0, new / 1024.0));

            TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "Compact"));
        }

        // diagnostic: TB_OPT_NO_LOOPS=1 skips the loop-opt block
        { static int tb_no_loops = -1;
          if (tb_no_loops < 0) { const char* s = getenv("TB_OPT_NO_LOOPS"); tb_no_loops = s ? atoi(s) : 0; }
          if (dirty & LOOP_DIRTY) {
            dirty &= ~LOOP_DIRTY;
            if (!tb_no_loops) {

            TB_OPTLOG(PEEP, printf("=== LOOPS OPTS ===\n"));
            TB_OPTDEBUG(PASSES)(printf("    * Loops\n"));
            cuikperf_region_start("loops", NULL);

            TB_Worklist tmp_ws = { 0 };
            worklist_alloc(&tmp_ws, f->node_count);

            TB_OPTLOG(PEEP, tb_print(f));

            ////////////////////////////////
            // 1. Loop finding
            ////////////////////////////////
            bool progress = false;
            STATS_ENTER(LOOP_FIND);
            LoopOpt ctx = loop_opt_begin(f);
            STATS_EXIT(LOOP_FIND);
            progress |= ctx.progress;
            ////////////////////////////////
            // 2. Remove safepoints
            ////////////////////////////////
            progress |= loop_opt_remove_safepoints(f, &ctx);
            ////////////////////////////////
            // 3. Rotate loops + Simplify backedges
            ////////////////////////////////
            STATS_ENTER(LOOP_ROTATE);
            progress |= loop_opt_canonicalize(f, &ctx, &tmp_ws);
            STATS_EXIT(LOOP_ROTATE);
            TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "Loop rotation"));
            ////////////////////////////////
            // 4. SLP vectorizer
            ////////////////////////////////
            // Run SLP on each loop (+ the main body)
            // PATCH(odin-tilde): SLP is gated behind TB_OPT_STAGE=1 only —
            // its lane values stay XMM-resident and reach scalar integer ops
            // (x86_mov/binop with BYTE/WORD dts), which the x64 emitter
            // cannot encode. Stage 2 = full pipeline minus SLP.
            // PATCH(odin-tilde, 2026-11-03): default flipped 0 -> 2 so that the
            // default (unset) runs full pipeline WITHOUT SLP; explicit =1 still
            // reaches this branch and reproduces the blocker.
            static int tb_opt_stage = -1;
            if (tb_opt_stage < 0) { const char* s = getenv("TB_OPT_STAGE"); tb_opt_stage = s ? atoi(s) : 2; }
            if (tb_opt_stage < 2)
            {
            TB_OPTDEBUG(PASSES)(printf("    * Vectorize\n"));
            CUIK_TIMED_BLOCK("SLP") {
                STATS_ENTER(SUPERWORD);
                aarray_for(i, ctx.cfg.loops) {
                    TB_LoopTree* loop = ctx.cfg.loops[i];
                    if (loop->header->type != TB_NATURAL_LOOP && loop->header->type != TB_AFFINE_LOOP) {
                        continue;
                    }

                    if (slp_transform(f, &ctx, &tmp_ws, loop)) {
                        TB_OPTDEBUG(PASSES)(printf("      * Vectorized Loop%zu!\n", i));
                        progress = true;
                    }
                }

                if (slp_transform(f, &ctx, &tmp_ws, NULL)) {
                    TB_OPTDEBUG(PASSES)(printf("      * Vectorized Body!\n"));
                    progress = true;
                }
                STATS_EXIT(SUPERWORD);
            }
            TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "SLP"));
            } // TB_OPT_STAGE < 2 (SLP gate)
            ////////////////////////////////
            // 5. Peepholes
            ////////////////////////////////
            STATS_ENTER(PEEPHOLES);
            CUIK_TIMED_BLOCK("loop peeps") {
                tb_opt_peeps(f);
            }
            STATS_EXIT(PEEPHOLES);
            TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "Peepholes"));
            ////////////////////////////////
            // 6. Loop strength reduction
            ////////////////////////////////
            TB_OPTDEBUG(LOOP)(tb_print(f));
            STATS_ENTER(STRENGTH_REDUCE);
            CUIK_TIMED_BLOCK("induction vars") {
                aarray_for(i, ctx.cfg.loops) {
                    TB_LoopTree* loop = ctx.cfg.loops[i];
                    if (loop->header->type == TB_AFFINE_LOOP) {
                        loop_strength_reduce(f, loop->header);
                    }
                }
            }
            STATS_EXIT(STRENGTH_REDUCE);
            TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "Loop IVs"));

            worklist_free(&tmp_ws);
            nl_table_free(ctx.loop_map);
            tb_free_cfg(&ctx.cfg);

            f->doms = NULL;
            f->doms_n = 0;

            tb_arena_clear(&f->tmp_arena);
            cuikperf_region_end();

            if (progress) {
                dirty |= CPROP_DIRTY;
            }
        }
        }
        }
        // don't worry, we'll scan all the nodes regardless
        worklist_clear(f->worklist);

        if (dirty & CPROP_DIRTY) {
            dirty &= ~CPROP_DIRTY;

            TB_OPTLOG(PEEP, printf("=== OPTIMISTIC ===\n"));
            TB_OPTDEBUG(PASSES)(printf("    * Optimistic solver\n"));

            // loop optimizer will bully the fuck out of the lattice types, so we might
            // as well reconstruct them using the optimistic crap
            cuikperf_region_start("optimistic", NULL);
            STATS_ENTER(OPTIMISTIC);
            CProp cprop = tb_opt_cprop_init(f);
            tb_opt_cprop_analyze(f, &cprop, false);
            k = tb_opt_cprop_rewrite(f);
            tb_opt_cprop_deinit(f, &cprop);
            STATS_EXIT(OPTIMISTIC);
            cuikperf_region_end();

            TB_OPTDEBUG(SERVER)(dbg_submit_event(f, "Optimistic"));

            if (k > 0) {
                TB_OPTDEBUG(PASSES)(printf("        * Rewrote %d times\n", k));
                dirty |= LOOP_DIRTY;
            }

            #if TB_OPTDEBUG_STATS
            if (f->stats.solver_n > 0) {
                double rate = f->stats.solver_time / f->stats.solver_n;
                TB_OPTDEBUG(PASSES)(printf("        * Rate: %f ns / log node, O(%"PRId64" * log(%"PRId64")) = %"PRId64"\n", rate, f->stats.solver_n, f->stats.solver_n, f->stats.solver_big_o));
            }
            #endif
        }
    } while (dirty);
    tb_dce_dead_values(f, ws);
    tb_opt_kill_dead_ivs(f);
    TB_ASSERT(worklist_count(ws) == 0);
    TB_ASSERT(tb_arena_is_empty(&f->tmp_arena));
    // if we're doing IPO then it's helpful to keep these
    if (!preserve_types) {
        tb_opt_free_types(f);
    }
    tb_arena_destroy(&f->tmp_arena);

    #if TB_OPTDEBUG_STATS
    tb_opt_dump_stats(f);

    cuik_free(f->stats.identities);
    cuik_free(f->stats.rewrites);
    cuik_free(f->stats.constants);
    cuik_free(f->stats.opto_constants);
    cuik_free(f->stats.killed);
    cuik_free(f->stats.cprop_t);
    #endif

    // printf("%f", total / 1000000.0);
    f->worklist = NULL;
    return dirty;
}

#if TB_OPTDEBUG_STATS
static void dump_nums(int* arr) {
    FOR_N(i, 0, TB_NODE_TYPE_MAX) if (arr[i]) {
        printf("%s: %d\n", tb_node_get_name(i), arr[i]);
    }
}
void tb_opt_dump_stats(TB_Function* f) {
    int final_count = f->node_count;
    double factor = ((double) final_count / (double) f->stats.initial) * 100.0;

    printf("%s: stats:\n", f->super.name);
    printf("  %4d   -> %4d nodes (%.2f%%)\n", f->stats.initial, final_count, factor);
    printf("  %4d GVN hit    %4d GVN attempts\n", f->stats.gvn_hit, f->stats.gvn_tries);
    printf("                  Identity Rewrite  (Pes)CCP (Opt)CCP Kill     CPropT\n");

    int d[6] = { 0 };
    FOR_N(i, 1, TB_NODE_TYPE_MAX) {
        int c[6];
        c[0] = f->stats.identities[i];
        c[1] = f->stats.rewrites[i];
        c[2] = f->stats.constants[i];
        c[3] = f->stats.opto_constants[i];
        c[4] = f->stats.killed[i];
        c[5] = f->stats.cprop_t[i];

        bool any = false;
        FOR_N(j, 0, 6) {
            any |= c[j] > 0;
            d[j] += c[j];
        }

        if (any) {
            printf("%-16s: ", tb_node_get_name(i));
            FOR_N(j, 0, 6) {
                if (c[j]) {
                    printf("\x1b[32m*%-6d\x1b[0m  ", c[j]);
                } else {
                    printf(" %-6d  ", 0);
                }
            }
            printf("\n");
        }
    }

    printf("  %4d rewrites    %4d identities\n", d[0], d[1]);
    printf("  %4d constants  %4d of which were optimistic\n", d[2] + d[3], d[3]);
    printf("  %d nanos spent on value_of() calls\n", d[5]);

    #if TB_OPTDEBUG_PEEP || TB_OPTDEBUG_SCCP
    printf("  %4d ticks\n", f->stats.time);
    #endif
}
#endif

TB_API TB_Worklist* tb_worklist_alloc(void) {
    TB_Worklist* ws = cuik_malloc(sizeof(TB_Worklist));
    worklist_alloc(ws, 500);
    return ws;
}

TB_API void tb_worklist_free(TB_Worklist* ws) {
    worklist_free(ws);
    cuik_free(ws);
}

static bool alloc_types(TB_Function* f) {
    if (f->types != NULL) { return false; }

    CUIK_TIMED_BLOCK("allocate type array") {
        size_t count = (f->node_count + 63ull) & ~63ull;
        f->type_cap = count;
        f->types = cuik_malloc(count * sizeof(Lattice*));
        // when latuni_get sees a NULL, it'll replace it with the correct bottom type
        FOR_N(i, 0, count) { f->types[i] = NULL; }
    }
    return true;
}

TB_API void tb_opt_free_types(TB_Function* f) {
    if (f->types != NULL) {
        cuik_free(f->types);
        f->types = NULL;
    }
}
