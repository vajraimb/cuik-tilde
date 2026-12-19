// Scheduling: "Global Code Motion Global Value Numbering", Cliff Click 1995
// https://courses.cs.washington.edu/courses/cse501/06wi/reading/click-pldi95.pdf
typedef struct Elem {
    struct Elem* parent;
    TB_Node* n;
    int i;
} Elem;

// any blocks in the dom tree between and including early and late are valid schedules.
static TB_BasicBlock* sched_into_good_block(TB_Function* f, TB_GetLatency get_lat, TB_Node* n, TB_BasicBlock* early, TB_BasicBlock* late) {
    TB_ASSERT(early != late);
    if (n->type == TB_LOCAL || n->type == TB_MACH_SYMBOL) {
        return early;
    }

    if (get_lat == NULL || n->type == TB_MACH_TEMP) {
        return late;
    }

    // ideally we don't place things into the backedge of a rotated loop
    if (IS_PROJ(late->start) && late->start == late->end) {
        TB_Node* next = cfg_next_control(late->end);
        if (NODE_ISA(next, NATURAL_LOOP)) {
            // if the dominator heads a different (inner) loop, this latch is
            // that loop's exit and hoisting would run n on every inner iteration
            TB_BasicBlock* up = late->dom;
            if (NODE_ISA(up->start, NATURAL_LOOP) && up->start != next) {
                return late;
            }
            // The value that feeds the loop phi (i = i + 1, and the same
            // shape for the accumulator) has to stay in the latch. Hoisting
            // it into the header keeps the old value live across the body,
            // so the add cannot reuse that register and the backedge is a
            // copy (a64: orr Rd, Rn, xzr).
            if (n->type != TB_PHI && n->dt.type != TB_TAG_MEMORY &&
                n->dt.type != TB_TAG_CONTROL && n->dt.type != TB_TAG_TUPLE) {
                FOR_N(i, 1, n->input_count) {
                    TB_Node* in = n->inputs[i];
                    if (in && in->type == TB_PHI && in->inputs[0] == next &&
                        in->input_count == 3 && in->inputs[2] == n) {
                        return late;
                    }
                }
            }
            // The latch runs every iteration. Keep walking so an invariant
            // (row base p + j*stride) can land in a colder dominator instead
            // of the inner header.
            late = up;
        }
    }

    // cheap ops used to always go late, which on a64 (latency table is all 1s)
    // sank loop-invariant address math into the inner loop (odin-tank
    // forward_cached: `p + j*1024 + off` recomputed per MAC). Only constants
    // stay late, hoisting those just trades a mov for register pressure.
    if (get_lat(f, n, 0) <= 3 && (n->type == TB_ICONST || n->type == TB_F32CONST || n->type == TB_F64CONST)) {
        return late;
    }

    TB_BasicBlock* best = late;
    TB_BasicBlock* orig = late;
    // PATCH(odin-tilde): the walk up the dominator chain only ends at
    // `early`; when the early block is not on that chain (the inputs were
    // placed in a block that does not dominate the use block) it never
    // does — the root's dominator is itself — and the compiler spun here
    // forever (image/jpeg's load_from_context with its helpers inlined).
    // Such a node simply stays where the late pass put it.
    bool reached = false;
    for (;;) {
        if (late->freq < best->freq) {
            best = late;
        }
        if (late == early) { reached = true; break; }
        if (late->dom == late) { break; }
        late = late->dom;
    }
    return reached ? best : orig;
}

// schedule nodes such that they appear the least common
// ancestor to all their users
static bool bb_dominates(TB_BasicBlock* dom, TB_BasicBlock* bb) {
    while (bb != dom) {
        if (bb->dom == bb) { return false; }
        bb = bb->dom;
    }
    return true;
}

static TB_BasicBlock* find_lca(TB_BasicBlock* a, TB_BasicBlock* b) {
    if (a == NULL) return b;

    // line both up
    while (a->dom_depth > b->dom_depth) a = a->dom;
    while (b->dom_depth > a->dom_depth) b = b->dom;

    while (a != b) {
        b = b->dom;
        a = a->dom;
    }

    return a;
}

static TB_BasicBlock* find_use_block(TB_Function* f, TB_CFG* cfg, TB_Node* n, TB_Node* actual_n, TB_User* use) {
    TB_Node* y = USERN(use);
    TB_ASSERT(!IS_PROJ(y));

    // extra deps not counted
    if (USERI(use) >= y->input_count) { return NULL; }

    TB_BasicBlock* use_block = f->scheduled[y->gvn];
    if (use_block == NULL) { return NULL; } // dead

    if (y->type == TB_PHI) {
        TB_Node* use_node = y->inputs[0];
        TB_ASSERT(NODE_ISA(use_node, REGION));
        TB_ASSERT_MSG(y->input_count == use_node->input_count + 1, "phi has parent with mismatched predecessors");

        ptrdiff_t j = USERI(use);
        TB_ASSERT(y->inputs[j] == actual_n);

        TB_BasicBlock* bb = f->scheduled[use_node->inputs[j - 1]->gvn];
        if (bb) { use_block = bb; }
    }

    TB_OPTDEBUG(GCM)(printf("  user v%u @ bb%zu\n", y->gvn, use_block - cfg->blocks));
    return use_block;
}

void tb_clear_anti_deps(TB_Function* f, TB_Worklist* ws) {
    worklist_clear(ws);
    worklist_push(ws, f->root_node);
    for (size_t i = 0; i < dyn_array_length(ws->items); i++) {
        TB_Node* n = ws->items[i];

        if (tb_node_is_memory_out(n) || n->dt.type == TB_TAG_MEMORY) {
            // the anti-deps are applied to the tuple node (projs can't have extra inputs anyways)
            TB_Node* k = IS_PROJ(n) ? n->inputs[0] : n;
            if (k->type != TB_ROOT) {
                tb_node_clear_extras(f, k);
            }
        }

        FOR_USERS(u, n) { worklist_push(ws, USERN(u)); }
    }
}

// PATCH(odin-tilde): true-dependency 可达性（只走 inputs[0..input_count)，
// 不走 extra 反依赖边）。用于 add_anti_deps 的成环防护。
//
// The anti-dependency passes ask this about every memory writer against the
// same load, and a load's input cone does not change while they run (they
// add extra inputs, which this walk does not follow). So the reachable set
// is walked once per load, into a stamp array that is never cleared: the
// walk used to allocate and zero a node_count bitmap per query, which was a
// fifth of the compile of core/encoding/entity's 100k-node function.
// node_true_dep_begin starts the set for `from`; node_true_dep_reaches
// builds it lazily and restarts it when asked about another node, while
// add_anti_deps only invalidates the cached set before its queries.
static _Thread_local uint32_t* dep_stamp;
static _Thread_local TB_Node** dep_stack;
static _Thread_local size_t dep_cap;
static _Thread_local uint32_t dep_cur;
static _Thread_local TB_Node* dep_from;

static void node_true_dep_begin(TB_Function* f, TB_Node* from) {
    if (f->node_count + 16 > dep_cap) {
        size_t new_cap = tb_next_pow2(f->node_count + 16);
        dep_stamp = (uint32_t*)realloc(dep_stamp, new_cap * sizeof(uint32_t));
        dep_stack = (TB_Node**)realloc(dep_stack, new_cap * sizeof(TB_Node*));
        memset(dep_stamp + dep_cap, 0, (new_cap - dep_cap) * sizeof(uint32_t));
        dep_cap = new_cap;
    }
    dep_cur++;
    if (dep_cur == 0) {
        memset(dep_stamp, 0, dep_cap * sizeof(uint32_t));
        dep_cur = 1;
    }
    dep_from = from;

    size_t top = 0;
    dep_stamp[from->gvn] = dep_cur;
    dep_stack[top++] = from;
    while (top > 0) {
        TB_Node* n = dep_stack[--top];
        // phi/region inputs come from earlier iterations or predecessor blocks.
        // root and the callgraph list every call, and constants are anchored
        // on the root, so walking either makes every constant user "depend"
        // on every store in the function. The pos load in asn1 then sinks
        // past read_any and the slice length is zero.
        if (n->type == TB_PHI || NODE_ISA(n, REGION) || n->type == TB_ROOT
            || n->type == TB_CALLGRAPH || n->type == TB_ICONST
            || n->type == TB_F32CONST || n->type == TB_F64CONST) {
            continue;
        }
        FOR_N(i, 0, n->input_count) {
            TB_Node* in = n->inputs[i];
            if (in == NULL || in->gvn >= dep_cap || dep_stamp[in->gvn] == dep_cur) { continue; }
            dep_stamp[in->gvn] = dep_cur;
            dep_stack[top++] = in;
        }
    }
}

static bool node_true_dep_reaches(TB_Function* f, TB_Node* from, TB_Node* to) {
    if (from == to) { return true; }
    if (from != dep_from) { node_true_dep_begin(f, from); }
    return to->gvn < dep_cap && dep_stamp[to->gvn] == dep_cur;
}

static void anti_dep_walk_mem_out(TB_Function* f, TB_CFG* cfg, TB_Node* ld, TB_Node* un, int depth);

static void add_anti_deps_rec(TB_Function* f, TB_CFG* cfg, TB_Node* ld, TB_Node* mem, int depth) {
    if (mem->type == TB_SPLITMEM) {
        return;
    }

    FOR_USERS(u, mem) {
        TB_Node* un = USERN(u);
        if (USERI(u) <= un->input_count) {
            // phis don't actually write to memory so we can move around them
            if (un->type != TB_PHI && tb_node_is_memory_out(un)) {
                // PATCH(odin-tilde): ld 已经真依赖 un（地址/数据来自它）时，
                // 加"store 排在 load 后"的 anti-dep 会成环（odin-tank a64
                // 实撞：store → load(过 mem 链) → 用 load 值算地址 → 再
                // load(挂在 store 之前的 mem 上)）。mem SSA 走到这一步
                // 已默认二者无别名，排序边既多余又有害。
                // ld is stuck after un, but it still has to beat whoever
                // writes memory after un (sha3 rho-pi: ld's ctrl is past a
                // call, the aliasing store hangs off the call's mem out)
                if (node_true_dep_reaches(f, ld, un)) {
                    // Same address: the load reads the pre-store value.
                    // node_true_dep_reaches is a false positive here (the
                    // load does not use the store) and skipping the anti-dep
                    // reloads after the store. internal_int_swap then writes
                    // b.used back from the value it just stored into a.used.
                    // a64 isel folds the pointer into ld_idx/st_idx before
                    // this schedule, so the address node is gone. base+index
                    // is the address (slice.swap: both slots get array[b]).
                    bool same_addr = false;
                    if (ld->type == TB_LOAD && un->type == TB_STORE
                        && ld->input_count >= 3 && un->input_count >= 3
                        && ld->inputs[ld->input_count - 1] == un->inputs[2]) {
                        same_addr = true;
                    } else if (ld->type == TB_a64_ld_idx && un->type == TB_a64_st_idx
                        && ld->input_count >= 4 && un->input_count >= 4
                        && ld->inputs[2] == un->inputs[2]
                        && ld->inputs[3] == un->inputs[3]) {
                        same_addr = true;
                    }
                    if (!same_addr) {
                        anti_dep_walk_mem_out(f, cfg, ld, un, depth);
                        continue;
                    }
                }
                tb_node_add_extra(f, un, ld);
            }
        }
    }
}

static void anti_dep_walk_mem_out(TB_Function* f, TB_CFG* cfg, TB_Node* ld, TB_Node* un, int depth) {
    if (depth >= 8) { return; }
    if (un->dt.type == TB_TAG_MEMORY) {
        add_anti_deps_rec(f, cfg, ld, un, depth + 1);
        return;
    }
    FOR_USERS(u, un) {
        TB_Node* p = USERN(u);
        if (IS_PROJ(p) && p->dt.type == TB_TAG_MEMORY) {
            add_anti_deps_rec(f, cfg, ld, p, depth + 1);
        }
    }
}

static void add_anti_deps(TB_Function* f, TB_CFG* cfg, TB_Node* ld, TB_Node* mem, TB_BasicBlock* early) {
    // ld's true dependencies do not change while the anti-deps are added.
    // Invalidate the cached set; node_true_dep_reaches builds it lazily on the
    // first query, so a load with no memory writers to test pays nothing.
    dep_from = NULL;
    add_anti_deps_rec(f, cfg, ld, mem, 0);
}

// A load of `mem` sees that state. A memory phi that consumes `mem` is a
// loop or a join; the body can store through the same address. Sinking the
// load into the phi block (or anywhere the phi dominates) reloads the
// post-store value. scan_identifier captured t.offset before the rune loop
// and then reloaded it after advance_rune, so the slice length was 0 and
// `package` stayed an identifier.
static bool sinks_past_mem_phi(TB_Function* f, TB_Node* mem, TB_BasicBlock* dest) {
    if (mem == NULL || dest == NULL) { return false; }
    FOR_USERS(u, mem) {
        TB_Node* un = USERN(u);
        if (un->type != TB_PHI || un->dt.type != TB_TAG_MEMORY) { continue; }
        TB_BasicBlock* phi_bb = f->scheduled[un->gvn];
        if (phi_bb != NULL && bb_dominates(phi_bb, dest)) { return true; }
    }
    return false;
}

// A store to a global has no data dependence on a loop that reads a different
// global, so late sched sinks it to the loop exit. name_test stores
// main_wait = false and then spins on child_wait; the other thread does the
// opposite. Moving the store below the spin leaves both threads waiting.
// Locals still sink. A store whose memory input is the loop's own memory is
// already scheduled after the loop by early sched, so this does not pull it
// back out.
static bool addr_is_global(TB_Node* addr) {
    while (addr && addr->type == TB_PTR_OFFSET) { addr = addr->inputs[1]; }
    return addr && addr->type == TB_SYMBOL;
}

static bool sinks_global_store_past_loop(TB_CFG* cfg, TB_Node* n, TB_BasicBlock* curr, TB_BasicBlock* dest) {
    if (n->type != TB_STORE || n->input_count < 3 || curr == NULL || dest == NULL) { return false; }
    if (!addr_is_global(n->inputs[2])) { return false; }
    size_t count = aarray_length(cfg->blocks);
    for (size_t i = 0; i < count; i++) {
        TB_BasicBlock* h = &cfg->blocks[i];
        if (h->start == NULL) { continue; }
        if (h->start->type != TB_NATURAL_LOOP && h->start->type != TB_AFFINE_LOOP) { continue; }
        if (bb_dominates(h, dest) && !bb_dominates(h, curr)) { return true; }
    }
    return false;
}

// the anti-dep edges only order things within a block, a load also can't sink
// into a block past the memory writers of its mem state (the LCA may then land
// above the early block, the caller keeps the early block in that case)
static TB_BasicBlock* anti_dep_lca(TB_Function* f, TB_BasicBlock* lca, TB_Node* ld, TB_Node* mem, int depth) {
    if (mem->type == TB_SPLITMEM || depth >= 8) {
        return lca;
    }

    FOR_USERS(u, mem) {
        TB_Node* un = USERN(u);
        if (un != ld && USERI(u) <= un->input_count && un->type != TB_PHI && tb_node_is_memory_out(un)) {
            TB_BasicBlock* bb = f->scheduled[un->gvn];
            if (bb == NULL) { continue; }
            if (!node_true_dep_reaches(f, ld, un)) {
                lca = find_lca(lca, bb);
            } else if (un->dt.type == TB_TAG_MEMORY) {
                lca = anti_dep_lca(f, lca, ld, un, depth + 1);
            } else {
                FOR_USERS(u2, un) {
                    TB_Node* p = USERN(u2);
                    if (IS_PROJ(p) && p->dt.type == TB_TAG_MEMORY) {
                        lca = anti_dep_lca(f, lca, ld, p, depth + 1);
                    }
                }
            }
        }
    }
    return lca;
}

TB_BasicBlock* tb_late_sched(TB_Function* f, TB_CFG* cfg, TB_BasicBlock* lca, TB_Node* n) {
    FOR_USERS(use, n) {
        // to avoid projections stopping the sinking of nodes, we walk past
        // them whenever decision making here
        if (IS_PROJ(USERN(use))) {
            FOR_USERS(use2, USERN(use)) {
                TB_BasicBlock* use_block = find_use_block(f, cfg, n, USERN(use), use2);
                if (use_block) { lca = find_lca(lca, use_block); }
            }
        } else {
            TB_BasicBlock* use_block = find_use_block(f, cfg, n, n, use);
            if (use_block) { lca = find_lca(lca, use_block); }
        }
    }

    return lca;
}

void tb_global_schedule(TB_Function* f, TB_Worklist* ws, TB_CFG cfg, bool early_only, TB_GetLatency get_lat) {
    TB_ASSERT_MSG(f->scheduled == NULL, "make sure when you're done with the schedule, you throw away the old one");

    CUIK_TIMED_BLOCK("schedule") {
        size_t node_count = f->node_count;

        // arraychads stay up
        f->scheduled_n = node_count + 32;
        f->scheduled = tb_arena_alloc(&f->tmp_arena, f->scheduled_n * sizeof(TB_BasicBlock*));
        memset(f->scheduled, 0, f->scheduled_n * sizeof(TB_Node*));

        TB_BasicBlock* bb0 = &cfg.blocks[0];
        ArenaArray(TB_Node*) pins = aarray_create(&f->tmp_arena, TB_Node*, (f->node_count / 32) + 16);
        CUIK_TIMED_BLOCK("pinned schedule") {
            TB_ASSERT_MSG(f->root_node->gvn == 0, "TB_ROOT can't move from VN 0");

            aarray_for(i, cfg.blocks) {
                TB_BasicBlock* bb = &cfg.blocks[i];
                TB_ASSERT(bb->start->type != TB_NULL);

                f->scheduled[bb->start->gvn] = bb;
                bb->items = aarray_create(&f->tmp_arena, TB_Node*, 16);
                aarray_push(bb->items, bb->start);

                if (i == 0) {
                    // pin the ROOT's projections to the entry block
                    FOR_USERS(u, f->root_node) {
                        if (IS_PROJ(USERN(u))) {
                            f->scheduled[USERN(u)->gvn] = bb0;
                            if (USERN(u) != bb->start) {
                                aarray_push(bb0->items, USERN(u));
                            }
                        }
                    }
                }

                if (NODE_ISA(bb->start, REGION)) {
                    FOR_USERS(u, bb->start) if (USERN(u)->type == TB_PHI) {
                        f->scheduled[USERN(u)->gvn] = bb;
                        aarray_push(bb->items, USERN(u));
                    }
                }
            }

            worklist_push(ws, f->root_node);
            for (size_t i = 0; i < dyn_array_length(ws->items); i++) {
                TB_Node* n = ws->items[i];
                if (tb_node_is_pinned(n) && n->type != TB_ROOT) {
                    TB_BasicBlock* bb = f->scheduled[n->gvn];
                    if (n->type == TB_MACH_FRAME_PTR) {
                        TB_ASSERT(n->gvn < f->scheduled_n);
                        f->scheduled[n->gvn] = bb0;
                        aarray_push(bb0->items, n);
                        aarray_push(pins, n);
                    } else if (IS_PROJ(n) && !tb_node_is_pinned(n->inputs[0])) {
                        // projections are always pinned but they might refer to nodes which
                        // aren't (x86 division), we can skip these here as they're technically
                        // unpinned.
                    } else if (n->type != TB_DEAD) {
                        // PATCH(odin-tilde, 2026-12-11): a loop header that lost
                        // its entry edge can leave a pinned node's control chain
                        // cyclic (no scheduled block, no region on the walk).
                        // Upstream spun here forever on math_big@internal_int_shr
                        // once identity_phi stopped folding the loop phi into its
                        // back edge. Cap the walk; an unresolved chain is an
                        // unreachable loop and its pins are not emitted.
                        TB_Node* curr = n;
                        int steps = 0;
                        while (bb == NULL) {
                            bb = f->scheduled[curr->gvn];
                            if (curr->type == TB_DEAD || NODE_ISA(curr, REGION)) { // dead block? odd
                                break;
                            }
                            if (++steps > 4096) {
                                break;
                            }
                            curr = curr->inputs[0];
                        }

                        if (bb == NULL || curr->type == TB_DEAD) {
                            continue;
                        }

                        TB_OPTDEBUG(GCM)(printf("%s: %%%u\n  PIN .bb%zu\n", f->super.name, n->gvn, bb - cfg.blocks));

                        TB_ASSERT(n->gvn < f->scheduled_n);
                        aarray_push(pins, n);

                        if (f->scheduled[n->gvn] == NULL) {
                            f->scheduled[n->gvn] = bb;
                            aarray_push(bb->items, n);
                        }
                    }
                }

                FOR_USERS(u, n) { worklist_push(ws, USERN(u)); }
            }
        }

        // we don't care about anti-deps here, they'll be inserted during late scheduling
        CUIK_TIMED_BLOCK("early schedule") {
            worklist_clear(ws);

            aarray_for(i, pins) {
                TB_Node* pin_n = pins[i];

                Elem* top = tb_arena_alloc(&f->tmp_arena, sizeof(Elem));
                top->parent = NULL;
                top->n = pin_n;
                top->i = pin_n->input_count;
                TB_ASSERT(pin_n->type != TB_NULL);

                // DFS nodes by inputs
                while (top) {
                    TB_Node* n = top->n;

                    if (top->i > 0) {
                        // push next unvisited in
                        TB_Node* in = n->inputs[--top->i];
                        if (in) {
                            // projections don't get scheduled, their tuple nodes do
                            if (IS_PROJ(in)) { in = in->inputs[0]; }

                            // pinned nodes can't be rescheduled
                            if (!tb_node_is_pinned(in) && !worklist_test_n_set(ws, in)) {
                                TB_ASSERT(in->type != TB_NULL);

                                /*#if TB_OPTDEBUG_GCM
                                for (Elem* e = top; e; e = e->parent) {
                                    printf("  ");
                                }
                                printf("PUSH %%%u\n", in->gvn);
                                #endif*/

                                Elem* new_top = tb_arena_alloc(&f->tmp_arena, sizeof(Elem));
                                new_top->parent = top;
                                new_top->n = in;
                                new_top->i = in->input_count;
                                top = new_top;
                            }
                        }
                        continue;
                    }

                    // only pinned node in this walk
                    if (n != pin_n) {
                        TB_OPTDEBUG(GCM)(printf("%s: %%%u\n", f->super.name, n->gvn));

                        // start at the entry point
                        int best_depth = 0;
                        TB_BasicBlock* best = &cfg.blocks[0];

                        // choose deepest block
                        FOR_N(i, 0, n->input_cap) if (n->inputs[i]) {
                            TB_Node* in = n->inputs[i];
                            TB_ASSERT(in->gvn < f->scheduled_n);

                            TB_BasicBlock* bb = f->scheduled[in->gvn];
                            if (bb == NULL) {
                                // input has no scheduling... weird?
                                TB_OPTDEBUG(GCM)(printf("  IN %%%u @ dead\n", n->inputs[i]->gvn));
                                continue;
                            }

                            TB_OPTDEBUG(GCM)(printf("  IN %%%u @ bb%zu\n", n->inputs[i]->gvn, bb - cfg.blocks));
                            if (best_depth < bb->dom_depth) {
                                best_depth = bb->dom_depth;
                                best = bb;
                            }
                        }

                        TB_OPTDEBUG(GCM)(printf("  INTO .bb%zu\n", best - cfg.blocks));
                        TB_ASSERT(n->gvn < f->scheduled_n);
                        f->scheduled[n->gvn] = best;

                        // unpinned nodes getting moved means their users need to move too
                        FOR_USERS(u, n) if (IS_PROJ(USERN(u))) {
                            TB_ASSERT(USERN(u)->type != TB_NULL);
                            f->scheduled[USERN(u)->gvn] = best;
                        }
                    }
                    dyn_array_put(ws->items, n);

                    Elem* parent = top->parent;
                    tb_arena_free(&f->tmp_arena, top, sizeof(Elem));
                    top = parent;
                }
            }
        }

        if (early_only) {
            f->latency = NULL;

            // only resolve anti-deps
            CUIK_TIMED_BLOCK("anti-dep schedule") {
                FOR_REV_N(i, 0, dyn_array_length(ws->items)) {
                    TB_Node* n = ws->items[i];
                    TB_ASSERT(n->type != TB_NULL);
                    TB_ASSERT(!tb_node_is_pinned(n));
                    TB_ASSERT(n->gvn < f->scheduled_n);

                    TB_BasicBlock* curr = f->scheduled[n->gvn];

                    // insert anti-deps
                    if (!tb_node_is_memory_out(n)) {
                        TB_Node* mem = tb_node_mem_in(n);
                        if (mem != NULL) {
                            add_anti_deps(f, &cfg, n, mem, curr);
                        }
                    }

                    // final schedule for a node is decided by this point so we place it into the correct bucket
                    FOR_USERS(u, n) {
                        TB_Node* un = USERN(u);
                        if (IS_PROJ(un) && USERI(u) == 0) {
                            aarray_push(curr->items, un);
                        }
                    }
                    aarray_push(curr->items, n);
                }
            }
        } else {
            f->latency = tb_arena_alloc(&f->tmp_arena, f->scheduled_n * sizeof(int));
            memset(f->latency, 0, f->scheduled_n * sizeof(int));

            // move nodes closer to their usage site
            CUIK_TIMED_BLOCK("late schedule") {
                FOR_REV_N(i, 0, dyn_array_length(ws->items)) {
                    TB_Node* n = ws->items[i];
                    TB_ASSERT(n->type != TB_NULL);

                    TB_BasicBlock* lca = NULL;
                    TB_BasicBlock* curr = f->scheduled[n->gvn];

                    bool pinned = tb_node_is_pinned(n);
                    if (!pinned) {
                        TB_OPTDEBUG(GCM)(printf("%s: TRY LATE %%%u (BB%zu)\n", f->super.name, n->gvn, curr - cfg.blocks));

                        // insert anti-deps
                        TB_Node* anti_mem = NULL;
                        if (!tb_node_is_memory_out(n)) {
                            anti_mem = tb_node_mem_in(n);
                            if (anti_mem != NULL) {
                                add_anti_deps(f, &cfg, n, anti_mem, curr);
                            }
                        }

                        lca = tb_late_sched(f, &cfg, lca, n);
                        if (lca != NULL && anti_mem != NULL) {
                            // add_anti_deps above invalidated the true-dep set;
                            // anti_dep_lca's node_true_dep_reaches rebuilds it on
                            // first use for n (same load as add_anti_deps).
                            lca = anti_dep_lca(f, lca, n, anti_mem, 0);
                        }

                        if (lca != NULL) {
                            TB_ASSERT_MSG(curr, "we made it to late sched without an early sched?");

                            // Early placement can already be below a writer of this
                            // memory state (the use block of r.pos is after read_any).
                            // Late sched only walks downward, so the load stays there
                            // and both slices of the cursor see the post-call value.
                            // Hoist back to the anti-dep LCA when every input is ready.
                            if (curr != lca && lca->dom_depth < curr->dom_depth && bb_dominates(lca, curr)) {
                                bool inputs_ready = true;
                                FOR_N(i, 0, n->input_count) {
                                    TB_Node* in = n->inputs[i];
                                    if (in == NULL) { continue; }
                                    TB_BasicBlock* ib = f->scheduled[in->gvn];
                                    if (ib != NULL && !bb_dominates(ib, lca)) {
                                        inputs_ready = false;
                                        break;
                                    }
                                }
                                if (inputs_ready) {
                                    f->scheduled[n->gvn] = lca;
                                    FOR_USERS(u, n) {
                                        TB_Node* un = USERN(u);
                                        if (IS_PROJ(un) && USERI(u) == 0) {
                                            f->scheduled[un->gvn] = lca;
                                        }
                                    }
                                    curr = lca;
                                }
                            }

                            // replace old BB entry, also if old is a natural loop we might
                            // be better off hoisting the values if possible.
                            if (curr != lca && lca->dom_depth > curr->dom_depth) {
                                TB_BasicBlock* better = sched_into_good_block(f, get_lat, n, curr, lca);
                                if (anti_mem != NULL && sinks_past_mem_phi(f, anti_mem, better)) {
                                    better = curr;
                                }
                                if (sinks_global_store_past_loop(&cfg, n, curr, better)) {
                                    better = curr;
                                }
                                if (curr != better) {
                                    TB_OPTDEBUG(GCM)(
                                        printf("  LATE  %%%u into .bb%zu: ", n->gvn, better - cfg.blocks),
                                        tb_print_dumb_node(NULL, n),
                                        printf("\n")
                                    );

                                    f->scheduled[n->gvn] = better;

                                    // unpinned nodes getting moved means their users need to move too
                                    FOR_USERS(u, n) {
                                        TB_Node* un = USERN(u);
                                        if (IS_PROJ(un) && USERI(u) == 0) {
                                            f->scheduled[un->gvn] = better;
                                        }
                                    }
                                    curr = better;
                                }
                            }
                        }
                    }

                    if (get_lat && n->type != TB_PHI && !NODE_ISA(n, REGION)) {
                        int latency = 0;
                        FOR_USERS(u, n) {
                            TB_Node* un = USERN(u);
                            int ui      = USERI(u);
                            if (f->scheduled[un->gvn] == curr) {
                                int use_latency  = f->latency[un->gvn];
                                int edge_latency = get_lat(f, un, ui);
                                int curr_latency = edge_latency + use_latency;
                                if (latency < curr_latency) {
                                    latency = curr_latency;
                                }
                            }
                        }
                        f->latency[n->gvn] = latency;
                    }

                    if (!pinned) {
                        // final schedule for a node is decided by this point so we place it into the correct bucket
                        FOR_USERS(u, n) {
                            TB_Node* un = USERN(u);
                            if (IS_PROJ(un) && USERI(u) == 0) {
                                aarray_push(curr->items, un);
                            }
                        }
                        aarray_push(curr->items, n);
                    }
                }
            }
        }

        worklist_clear(ws);
    }
}

////////////////////////////////
// Liveness analysis
////////////////////////////////
// we don't require local scheduling (only global) to run this since SSA implies the necessary info
void tb_dataflow(TB_Function* f, TB_Arena* arena, TB_CFG cfg) {
    size_t bb_count = aarray_length(cfg.blocks);
    size_t node_count = f->node_count;

    TB_ArenaSavepoint sp = tb_arena_save(arena);

    TB_Worklist* ws = f->worklist;
    worklist_clear_visited(ws);

    size_t old = dyn_array_length(ws->items);
    CUIK_TIMED_BLOCK("dataflow") {
        aarray_for(i, cfg.blocks) {
            TB_BasicBlock* bb = &cfg.blocks[i];
            bb->gen  = set_create_in_arena(arena, node_count);
            bb->kill = set_create_in_arena(arena, node_count);
        }

        CUIK_TIMED_BLOCK("local") {
            // we're doing dataflow analysis without the local schedule :)
            aarray_for(i, cfg.blocks) {
                TB_BasicBlock* bb = &cfg.blocks[i];
                aarray_for(j, bb->items) {
                    TB_Node* n = bb->items[j];
                    TB_ASSERT(n->gvn < node_count);

                    if (n->dt.type != TB_TAG_CONTROL && n->dt.type != TB_TAG_MEMORY) {
                        set_remove(&bb->gen, n->gvn);
                        set_put(&bb->kill, n->gvn);
                    }

                    if (n->type == TB_PHI) {
                        TB_Node* region = n->inputs[0];
                        FOR_N(k, 1, n->input_count) {
                            TB_Node* pred = cfg_get_pred(&cfg, region, k - 1);
                            TB_BasicBlock* pred_bb = f->scheduled[pred->gvn];

                            TB_Node* in = n->inputs[k];
                            if (!set_get(&pred_bb->kill, in->gvn)) {
                                TB_ASSERT(in->gvn < node_count);

                                // asked for from the previous block, but it should be "killed" in the PHI's block
                                // to avoid propagating it further
                                set_put(&pred_bb->gen, in->gvn);
                            }
                        }
                    } else {
                        FOR_N(k, 1, n->input_count) {
                            TB_Node* in = n->inputs[k];
                            if (in && !set_get(&bb->kill, in->gvn)) {
                                TB_ASSERT(in->gvn < node_count);
                                set_put(&bb->gen, in->gvn);
                            }
                        }
                    }
                }
            }
        }

        // generate global live sets
        CUIK_TIMED_BLOCK("global") {
            // all BB go into the worklist
            aarray_for(i, cfg.blocks) {
                TB_BasicBlock* bb = &cfg.blocks[i];

                // in(bb) = use(bb)
                set_copy(&bb->live_in, &bb->gen);
                worklist_push(ws, bb->start);
            }

            Set visited = set_create_in_arena(arena, bb_count);
            while (dyn_array_length(ws->items) > old) CUIK_TIMED_BLOCK("iter")
            {
                TB_Node* bb_node = worklist_pop(ws);
                TB_BasicBlock* bb = f->scheduled[bb_node->gvn];

                Set* live_out = &bb->live_out;
                set_clear(live_out);

                // walk all successors
                TB_Node* end = bb->end;
                if (tb_node_is_fork_ctrl(end)) {
                    FOR_USERS(u, end) {
                        if (cfg_is_cproj(USERN(u))) {
                            // union with successor's lives
                            TB_Node* succ = cfg_next_bb_after_cproj(USERN(u));
                            TB_BasicBlock* succ_bb = f->scheduled[succ->gvn];
                            set_union(live_out, &succ_bb->live_in);
                        }
                    }
                } else if (!tb_node_is_end(end)) {
                    // union with successor's lives
                    TB_Node* succ = cfg_next_control(end);
                    TB_BasicBlock* succ_bb = f->scheduled[succ->gvn];
                    set_union(live_out, &succ_bb->live_in);
                }

                Set* restrict live_in = &bb->live_in;
                Set* restrict kill = &bb->kill;
                Set* restrict gen = &bb->gen;

                // live_in = (live_out - live_kill) U live_gen
                bool changes = false;
                FOR_N(i, 0, (node_count + 63) / 64) {
                    uint64_t new_in = (live_out->data[i] & ~kill->data[i]) | gen->data[i];

                    changes |= (live_in->data[i] != new_in);
                    live_in->data[i] = new_in;
                }

                // if we have changes, mark the predeccesors
                if (changes && !(bb_node->type == TB_PROJ && bb_node->inputs[0]->type == TB_ROOT)) {
                    FOR_N(i, 0, bb_node->input_count) {
                        TB_Node* pred = cfg_get_pred(&cfg, bb_node, i);
                        if (pred->input_count > 0 && pred->type != TB_DEAD) {
                            worklist_push(ws, pred);
                        }
                    }
                }
            }

            aarray_for(i, cfg.blocks) {
                TB_BasicBlock* bb = &cfg.blocks[i];
                TB_Node* start = bb->start;
                if (NODE_ISA(start, REGION)) {
                    FOR_USERS(u, start) {
                        TB_Node* n = USERN(u);
                        if (n->type == TB_PHI && n->dt.type != TB_TAG_MEMORY) {
                            TB_ASSERT(USERI(u) == 0);
                            FOR_N(k, 1, n->input_count) {
                                TB_Node* pred = cfg_get_pred(&cfg, start, k - 1);
                                TB_BasicBlock* pred_bb = f->scheduled[pred->gvn];

                                TB_ASSERT(n->inputs[k]->gvn < node_count);
                                set_put(&pred_bb->live_out, n->inputs[k]->gvn);
                            }
                        }
                    }
                }
            }
        }

        IF_OPT(DATAFLOW) {
            // log live ins and outs
            aarray_for(i, cfg.blocks) {
                TB_BasicBlock* bb = &cfg.blocks[i];

                printf("BB%zu:\n  live-ins:", i);
                FOR_N(j, 0, node_count) if (set_get(&bb->live_in, j)) {
                    printf(" %%%zu", j);
                }
                printf("\n  live-outs:");
                FOR_N(j, 0, node_count) if (set_get(&bb->live_out, j)) {
                    printf(" %%%zu", j);
                }
                printf("\n  gen:");
                FOR_N(j, 0, node_count) if (set_get(&bb->gen, j)) {
                    printf(" %%%zu", j);
                }
                printf("\n  kill:");
                FOR_N(j, 0, node_count) if (set_get(&bb->kill, j)) {
                    printf(" %%%zu", j);
                }
                printf("\n");
            }
        }
    }
    tb_arena_restore(arena, sp);
}

