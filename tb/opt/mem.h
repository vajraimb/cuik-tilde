// Memory Pass, like every good pass this is a combined solver:
//
// * Load elimination.
//
// * Store elimination.
//
// * SSA construction from locals, if it's not possible to lower into phis we'll split the
//   locals' memory effects if it never escapes.
typedef enum {
    // we had some escape so we can't rewrite
    RENAME_NONE,

    // the value has no escapes but requires pointer
    // arithmetic, we can at least make equivalence
    // classes for them & split edges.
    RENAME_MEMORY,

    // best stuff, simple names + phis
    RENAME_VALUE,
} RenameMode;

typedef struct {
    TB_Node* addr;
    TB_DataType dt;
    bool is_mem;
    bool is_alive;
} Rename;

typedef struct {
    TB_Node* mem;
    TB_Node* index;
    int64_t offset;
    int64_t size;
} SimpleMemRef;

// tracks a set of stores with a shared base which aren't aliasing
typedef struct {
    // not speculative, we can use for load and store elim
    bool ready;

    TB_Node* base;
    uint32_t cnt, cap;
    SimpleMemRef* stores;
} MemorySet;

typedef struct MemoryState {
    int refs;

    int order;
    TB_Node* start;
    struct MemoryState* loop_head;

    bool walked_once;
    bool sealed;
    bool is_loop;
    bool is_dead;
    TB_Node** phis;

    NL_Table non_aliasing;
    TB_Node* latest[];
} MemoryState;

typedef struct {
    int local_count;
    Rename* renames;

    bool insert_merge;

    TB_Worklist* dead_worklist;

    size_t postorder_len;
    MemoryState** postorder_states;

    // PATCH(odin-tilde): the local that owns an address, by the address's gvn
    // (1 + index, 0 = none) — see find_local_idx
    int32_t* addr_idx;
    size_t addr_idx_cap;

    // PATCH(odin-tilde): the local phis that are still stubs (see PhiStub)
    ArenaArray(TB_Node*) stub_phis;
} LocalSplitter;

static int bits_in_data_type(int pointer_size, TB_DataType dt);

static bool good_mem_op(TB_Function* f, TB_Node* n) { // ld, st, memcpy, memset
    if (n->type == TB_LOAD) {
        return true;
    } else if (n->type == TB_STORE) { // && n->type <= TB_MEMSET) {
        TB_Node* base = n;
        while (base->type == TB_PTR_OFFSET) {
            base = base->inputs[1];
        }

        return base->type != TB_LOCAL || !TB_NODE_GET_EXTRA_T(base, TB_NodeLocal)->has_split;
    } else {
        return false;
    }
}

static void kill_offset_stores(TB_Worklist* ws, TB_Node* ptr) {
    FOR_USERS(u, ptr) {
        if (USERN(u)->type == TB_PTR_OFFSET && USERI(u) == 1) {
            kill_offset_stores(ws, USERN(u));
        } else if (USERN(u)->type == TB_STORE && USERI(u) == 2) {
            worklist_push(ws, USERN(u));
        }
    }
}

// PATCH(odin-tilde, 2026-12-11): is this local still read anywhere reachable
// through its address chain? The kill-nodes pass must not free the local
// while a load (or any other non-store use) still points into it, or the
// surviving PTR_OFFSET keeps a TB_NULL base. Walks nested offsets exactly
// like addr_value_escapes does, but treats a LOAD as "unread" instead of as
// an address use.
static bool addr_chain_unread(TB_Node* p) {
    FOR_USERS(u, p) {
        TB_Node* un = USERN(u);
        int ui = USERI(u);
        if (un->type == TB_PTR_OFFSET && ui == 1) {
            if (addr_chain_unread(un)) return true;
        } else if (un->type != TB_STORE && un->type != TB_DEAD_STORE &&
                   un->type != TB_MEMSET && un->type != TB_MEMCPY) {
            return true;
        }
    }
    return false;
}

// The pointer's bits are used as a value (a field address stored into an any,
// a call argument), not only as the address of a load or store. Killing the
// local then leaves PTR_OFFSET with a null base and bundle_emit faults.
static bool addr_value_escapes(TB_Node* p) {
    FOR_USERS(u, p) {
        TB_Node* un = USERN(u);
        int ui = USERI(u);
        if (un->type == TB_PTR_OFFSET && ui == 1) {
            if (addr_value_escapes(un)) return true;
        } else if ((un->type == TB_LOAD || un->type == TB_STORE || un->type == TB_DEAD_STORE) && ui == 2) {
            continue;
        } else {
            return true;
        }
    }
    return false;
}

static int find_local_idx(LocalSplitter* restrict ctx, TB_Node* n) {
    // PATCH(odin-tilde): offsets nest (off(off(local, i), CON)); a missed level puts
    // the access on the wrong memory chain once the local got its own alias class
    while (n->type == TB_PTR_OFFSET) {
        n = n->inputs[1];
    }

    // PATCH(odin-tilde): looked up by gvn. The scan below ran over every
    // local for every load and store of the function — on
    // named_xml_entity_to_rune, 7224 locals x 31k memory operations.
    if (ctx->addr_idx != NULL) {
        uint32_t g = n->gvn;
        return g < ctx->addr_idx_cap ? ctx->addr_idx[g] : 0;
    }

    FOR_N(i, 0, ctx->local_count) {
        if (ctx->renames[i].addr == n) {
            return 1 + i;
        }
    }

    return 0;
}

enum {
    MEM_FORK, MEM_JOIN, MEM_END, MEM_USE
};

static TB_Node* node_or_poison(TB_Function* f, TB_Node* n, TB_DataType dt) {
    return n ? n : make_poison(f, dt);
}

// PATCH(odin-tilde): a local phi starts as a stub. The pass used to build
// every local's phi at every merge in full: input arrays for each
// predecessor, a poison node for every path that never defined the local
// (GVN discarded nearly all of them, but each was still allocated, linked
// into the root and hashed), and one set_input per (path x local). Whether
// the phi is wanted at all is only known once the merge's successors have
// been walked — a load of the local there is what gives it a user.
// named_xml_entity_to_rune: 7224 locals x 2408 paths, 17.4M poison edges,
// and not one of the phis was ever read.
//
// A stub has no input arrays (phi->inputs == NULL), holds its real inputs
// in a PhiStub in the tmp arena (through phi->use_pos, which nothing reads
// while there are no inputs) and is not in the worklist. The first time it
// is used as an operand it is built in full — same inputs as before, poison
// where the path never defined the local — and marked; a stub nobody read is
// dropped at the end of the walk.
typedef struct {
    TB_Node* region;
    int pred_count;
    int cnt, cap;
    int* slots;
    TB_Node** vals;
} PhiStub;

static inline bool phi_is_stub(TB_Node* n) {
    return n != NULL && n->type == TB_PHI && n->inputs == NULL;
}

static void phi_stub_record(TB_Function* f, TB_Node* phi, int slot, TB_Node* val) {
    PhiStub* s = (PhiStub*) phi->use_pos;
    // a later fill of a slot replaces the earlier one, as set_input would on
    // a built phi; an empty value clears it (poison, once materialized)
    int w = 0;
    FOR_N(k, 0, s->cnt) {
        if (s->slots[k] != slot) {
            s->slots[w] = s->slots[k];
            s->vals[w] = s->vals[k];
            w++;
        }
    }
    s->cnt = w;
    if (val == NULL) { return; }

    if (s->cnt == s->cap) {
        int new_cap = s->cap ? s->cap * 2 : 2;
        int* slots = tb_arena_alloc(&f->tmp_arena, new_cap * sizeof(int));
        TB_Node** vals = tb_arena_alloc(&f->tmp_arena, new_cap * sizeof(TB_Node*));
        memcpy(slots, s->slots, s->cnt * sizeof(int));
        memcpy(vals, s->vals, s->cnt * sizeof(TB_Node*));
        s->slots = slots, s->vals = vals, s->cap = new_cap;
    }
    s->slots[s->cnt] = slot;
    s->vals[s->cnt] = val;
    s->cnt++;
}

static void phi_stub_materialize(TB_Function* f, TB_Node* phi) {
    PhiStub* s = (PhiStub*) phi->use_pos;
    int n = s->pred_count;

    phi->input_cap = n;
    phi->input_count = n;
    phi->inputs = tb_arena_alloc(&f->arena, n * sizeof(TB_Node*));
    phi->use_pos = tb_arena_alloc(&f->arena, n * sizeof(uint32_t));
    FOR_N(i, 0, n) {
        phi->inputs[i] = NULL;
        phi->use_pos[i] = UINT32_MAX;
    }
    set_input(f, phi, s->region, 0);
    FOR_N(k, 0, s->cnt) {
        TB_Node* in = s->vals[k];
        if (phi_is_stub(in)) { phi_stub_materialize(f, in); }
        if (in != NULL) { set_input(f, phi, in, s->slots[k]); }
    }
    // the paths that never defined the local read poison
    TB_Node* poison = NULL;
    FOR_N(j, 1, n) if (phi->inputs[j] == NULL) {
        poison = poison ? poison : make_poison(f, phi->dt);
        set_input(f, phi, poison, j);
    }
    mark_node(f, phi);
}

static SimpleMemRef find_simple_mem_ref(TB_Function* f, LocalSplitter* ctx, TB_Node* mem, TB_Node** out_base) {
    TB_Node* base = mem->inputs[2];
    TB_Node* index = NULL;

    int64_t offset = 0;
    // Peel every constant displacement. One level used to leave
    // off(off(local, 4), 8) looking like a variable-indexed address.
    while (base->type == TB_PTR_OFFSET && base->inputs[2]->type == TB_ICONST) {
        offset += TB_NODE_GET_EXTRA_T(base->inputs[2], TB_NodeInt)->value;
        base = base->inputs[1];
    }

    int64_t size;
    if (mem->type == TB_LOAD) {
        size = tb_data_type_byte_size(f->super.module, mem->dt.type);
    } else {
        size = tb_data_type_byte_size(f->super.module, mem->inputs[3]->dt.type);
    }

    *out_base = base;
    return (SimpleMemRef){ mem, index, offset, size };
}

static int find_aliasing_store(LocalSplitter* restrict ctx, MemorySet* set, int64_t offset) {
    size_t left = 0, right = set->cnt;
    while (left != right) {
        size_t i = (left + right) / 2;
        if (set->stores[i].offset >= offset) { right = i; }
        else { left = i + 1; }
    }
    return left;
}

static MemorySet* memory_set_find_or_create(TB_Function* f, NL_Table* non_aliasing, TB_Node* base) {
    MemorySet* set = nl_table_get(non_aliasing, base);
    if (set == NULL) {
        set = tb_arena_alloc(&f->tmp_arena, sizeof(MemorySet));
        set->ready = true;
        set->base = base;
        set->cap = 4;
        set->cnt = 0;
        set->stores = cuik_malloc(4*sizeof(SimpleMemRef));
        nl_table_put(non_aliasing, base, set);
    }
    return set;
}

static void memory_set_insert(TB_Function* f, NL_Table* non_aliasing, MemorySet* set, int i, SimpleMemRef v) {
    if (set->cnt == set->cap) {
        size_t new_cap = set->cap*2;
        if (new_cap < 4) { new_cap = 4; }

        set->cap = new_cap;
        set->stores = cuik_realloc(set->stores, sizeof(MemorySet) + new_cap*sizeof(SimpleMemRef));
    }

    TB_ASSERT((i + 1) + (set->cnt - i) <= set->cap);
    memmove(&set->stores[i + 1], &set->stores[i], (set->cnt - i) * sizeof(SimpleMemRef));
    set->stores[i] = v;
    set->cnt += 1;
}

static void memory_set_clear_except(NL_Table* non_aliasing, MemorySet* ignore) {
    nl_table_for(e, non_aliasing) {
        if (e->v != ignore) {
            nl_table_remove(non_aliasing, e->k);
        }
    }
}

static NL_Table memory_set_clone(TB_Function* f, NL_Table* non_aliasing, bool speculative) {
    NL_Table clone = nl_table_alloc(non_aliasing->count);
    nl_table_for(e, non_aliasing) {
        nl_table_put(&clone, e->k, e->v);
        if (speculative) {
            ((MemorySet*) e->v)->ready = false;
        }
    }
    return clone;
}

static void print_memory_state(NL_Table* non_aliasing) {
    nl_table_for(e, non_aliasing) {
        MemorySet* set = e->v;
        FOR_N(i, 0, set->cnt) {
            printf("%%%u", set->base->gvn);
            if (set->stores[i].index) {
                printf("+%%%u", set->stores[i].index->gvn);
            }
            printf("+%"PRId64"=%%%u ", set->stores[i].offset, set->stores[i].mem->gvn);
        }
    }
}

static void print_var_state(LocalSplitter* restrict ctx, MemoryState* state) {
    printf("  [");
    FOR_N(i, 0, 1 + ctx->local_count) {
        if (i == 0) {
            printf("ROOT:");
        } else {
            printf("%%%u:", ctx->renames[i - 1].addr->gvn);
        }

        if (state->latest[i]) {
            printf("%%%u ", state->latest[i]->gvn);
        } else {
            printf("___ ");
        }
    }
    printf("]\n");
}

static void merge_memory(TB_Function* f, NL_Table* non_aliasing, NL_Table* other) {
    /* printf("  ");
    print_memory_state(non_aliasing);
    printf("\n+ ");
    print_memory_state(other);
    printf("\n==================\n");*/

    // since all the aliasing info we're working with is global, any two memory sets
    // with different bases regardless of the table, will not alias.
    nl_table_for(e, non_aliasing) {
        MemorySet* this = e->v;
        MemorySet* that = nl_table_get(other, e->k);

        if (that == NULL) {
            continue;
        }

        TB_ASSERT(this->base == that->base);
        MemorySet* set = tb_arena_alloc(&f->tmp_arena, sizeof(MemorySet));
        set->ready = true;
        set->base = this->base;
        set->cap = this->cnt + that->cnt;
        set->cnt = 0;
        set->stores = cuik_malloc((this->cnt + that->cnt)*sizeof(SimpleMemRef));

        // two sorted lists, we can walk each head
        int x = 0, y = 0;
        while (x < this->cnt && y < that->cnt) {
            // either this[x] and that[x] overlap (in which case neither are placed),
            // or they're well ordered and thus placed as such.
            int l1 = this->stores[x].offset;
            int r1 = that->stores[y].offset;
            int l2 = this->stores[x].offset + this->stores[x].size;
            int r2 = that->stores[y].offset + that->stores[y].size;
            if (r1 < l2 || r2 < l1) {
                x++, y++;
                continue;
            }
            if (this->stores[x].offset < that->stores[y].offset) {
                set->stores[set->cnt++] = this->stores[x++];
                set->stores[set->cnt++] = that->stores[y++];
            } else {
                set->stores[set->cnt++] = that->stores[y++];
                set->stores[set->cnt++] = this->stores[x++];
            }
        }

        // leftover this
        while (x < this->cnt) { set->stores[set->cnt++] = this->stores[x++]; }
        // leftover that
        while (y < that->cnt) { set->stores[set->cnt++] = that->stores[y++]; }

        TB_ASSERT(set->cnt <= set->cap);
        e->v = set;
    }

    nl_table_for(e, other) {
        MemorySet* this = e->v;
        MemorySet* that = nl_table_get(non_aliasing, e->k);
        if (that == NULL) {
            // clone it
            MemorySet* set = tb_arena_alloc(&f->tmp_arena, sizeof(MemorySet));
            set->ready = true;
            set->base = this->base;
            set->cap = this->cnt;
            set->cnt = this->cnt;
            set->stores = cuik_malloc(this->cnt * sizeof(SimpleMemRef));
            memcpy(set->stores, this->stores, this->cnt * sizeof(SimpleMemRef));

            TB_ASSERT(e->k == set->base);
            nl_table_put(non_aliasing, e->k, set);
        }
    }

    /*printf("  ");
    print_memory_state(non_aliasing);
    printf("\n");*/
}

static TB_Node* next_of_memory_sese(TB_Node* curr) {
    // the next memory output, NULL if there's multiple
    TB_Node* next = NULL;
    FOR_USERS(u, curr) {
        TB_Node* use_n = USERN(u);
        int use_i = USERI(u);

        // not a real memory use
        if (curr->type == TB_SPLITMEM && use_n->type == TB_MERGEMEM && use_i == 1) {
            continue;
        }

        // memory end points
        if (use_n->type == TB_PHI || is_mem_end_op(use_n) || use_n->type == TB_MERGEMEM) {
            return NULL;
        }

        if (cfg_is_mproj(use_n) || (use_i == 1 && tb_node_is_memory_out(use_n))) {
            if (next == NULL) { next = use_n; }
            else { return NULL; }
        }
    }
    return next;
}

static TB_Node* end_of_memory_sese(TB_Function* f, TB_Node* curr) {
    for (;;) {
        // the next memory output, NULL if there's multiple
        TB_Node* next = next_of_memory_sese(curr);
        if (next == NULL) {
            return curr;
        }
        curr = next;
    }
}

static MemoryState* start_of_memory_sese(NL_Table* sese2set, TB_Node* n) {
    // PATCH(odin-tilde, 2026-12-11): the memory chain is normally a DAG that
    // reaches a state in the table, but a loop header that lost its entry can
    // leave a cyclic chain behind (math_big test_permutations_and_combinations
    // with the inliner on spun here forever). Cap the walk; NULL means the
    // chain has no state and the caller must treat the edge as unreachable.
    int steps = 0;
    for (;;) {
        MemoryState* state = nl_table_get(sese2set, n);
        if (state != NULL) {
            return state;
        }

        // can't walk past phis, that means
        // we missed a "block"
        TB_ASSERT(n->type != TB_PHI);

        int mem_slot = 1;
        if (IS_PROJ(n)) { mem_slot = 0; }
        else if (n->type == TB_MERGEMEM) { mem_slot = 2; }

        if (n->input_count <= mem_slot) {
            return NULL;
        }
        n = n->inputs[mem_slot];
        if (n == NULL || ++steps > 100000) {
            return NULL;
        }
    }
}

// Perform renaming until we reach a fork
static TB_Node* process_sese(TB_Function* f, NL_Table* sese2set, LocalSplitter* restrict ctx, TB_Node* curr, MemoryState* state, NL_Table* non_aliasing) {
    TB_Node** latest = state->walked_once ? NULL : state->latest;
    TB_OPTLOG(MEMORY, printf("\nSESE %d\n", state->order));

    // current aliasing set is a meet over all preds
    nl_table_clear(non_aliasing);
    if (curr->type == TB_PHI) {
        // first time we walk, we associate the latest array members with phis
        if (!state->walked_once) {
            latest[0] = curr;

            MemoryState* dom_pred = NULL;
            if (state->is_loop && curr->input_count == 3) {
                FOR_N(j, 1, curr->input_count) {
                    MemoryState* pred = start_of_memory_sese(sese2set, curr->inputs[j]);
                    if (pred != NULL && pred->walked_once) {
                        dom_pred = pred;
                        break;
                    }
                }
            }

            TB_Node** phis = tb_arena_alloc(&f->tmp_arena, ctx->local_count * sizeof(TB_Node*));
            TB_Node* region = curr->inputs[0];
            FOR_N(i, 0, ctx->local_count) {
                // only values which are live-in can be alive "around", so
                // if we know what those are we're good.
                /*if (dom_pred && dom_pred->latest[1 + i] == NULL) {
                    phis[i] = latest[1 + i] = NULL;
                    continue;
                }*/

                TB_Node* new_phi;
                if (ctx->renames[i].is_mem) {
                    new_phi = tb_alloc_node(f, TB_PHI, ctx->renames[i].dt, curr->input_count, 0);
                    set_input(f, new_phi, region, 0);
                    mark_node(f, new_phi);

                    // they're all part of the same set
                    state->refs += 1;
                    nl_table_put(sese2set, new_phi, state);
                } else {
                    // PATCH(odin-tilde): a stub until something reads the local past this merge (see PhiStub)
                    new_phi = tb_alloc_node_dyn(f, TB_PHI, ctx->renames[i].dt, 0, 0, 0);
                    PhiStub* stub = tb_arena_alloc(&f->tmp_arena, sizeof(PhiStub));
                    *stub = (PhiStub){ .region = region, .pred_count = curr->input_count };
                    new_phi->use_pos = (uint32_t*) stub;
                    aarray_push(ctx->stub_phis, new_phi);
                }

                phis[i] = latest[1 + i] = new_phi;
                TB_OPTLOG(MEMORY, printf("  PHI %%%u\n", new_phi->gvn));
            }

            state->phis = phis;
        }

        bool ready = true;
        FOR_N(j, 1, curr->input_count) {
            if (curr->inputs[j] == NULL) {
                ready = false;
                break;
            }

            MemoryState* pred = start_of_memory_sese(sese2set, curr->inputs[j]);
            if (pred == NULL || !pred->walked_once) {
                ready = false;
                break;
            }
        }

        // fill in the phis
        if (ready) {
            FOR_N(j, 1, curr->input_count) {
                MemoryState* pred = start_of_memory_sese(sese2set, curr->inputs[j]);
                FOR_N(i, 0, ctx->local_count) {
                    TB_Node* phi = state->phis[i];
                    if (phi == NULL) { continue; }

                    TB_Node* val = pred->latest[1 + i];
                    // a predecessor's value may itself be a stub from an earlier merge
                    if (phi_is_stub(val)) { phi_stub_materialize(f, val); }
                    if (phi_is_stub(phi)) {
                        // PATCH(odin-tilde): recorded, not linked — poison stays implicit until the phi is materialized
                        // NOTE(odin-tilde): the predecessor's stub is materialized
                        // eagerly (upstream order). Recording it lazily instead
                        // miscompiled text/regex's optimizer with the inliner off.
                        phi_stub_record(f, phi, j, val);
                    } else {
                        if (val == NULL) {
                            val = make_poison(f, phi->dt);
                            pred->latest[1 + i] = val;
                        }
                        set_input(f, phi, val, j);
                    }
                }

                if (curr->inputs[j] != pred->latest[0]) {
                    set_input(f, curr, pred->latest[0], j);
                    mark_node_n_users(f, curr);
                }
            }

            FOR_REV_N(i, 0, ctx->local_count) {
                TB_Node* n = state->phis[i];
                if (n == NULL) {
                    continue;
                }

                    if (n->dt.type == TB_TAG_VOID && n->user_count == 0) {
                        TB_OPTLOG(MEMORY, printf("  KILL %%%u\n", n->gvn));

                        tb_violent_kill(f, state->phis[i]);
                    state->phis[i] = NULL;
                    if (latest) {
                        latest[1 + i] = NULL;
                    }
                    continue;
                }
                TB_OPTLOG(MEMORY, printf("  SEALED %%%u\n", n->gvn));
            }

            CUIK_TIMED_BLOCK("merge states") {
                // first time around a loop we process it without the preds since they're incomplete
                FOR_N(j, 1, curr->input_count) {
                    MemoryState* pred = start_of_memory_sese(sese2set, curr->inputs[j]);
                    if (pred != NULL) {
                        merge_memory(f, non_aliasing, &pred->non_aliasing);
                    }
                }
            }

            state->sealed = true;
        } else if (!state->is_loop) {
            // PATCH(odin-tilde, 2026-12-11): a predecessor whose memory chain
            // has no state is unreachable (or cyclic). Upstream asserted here
            // ("failed to write a postorder walk") — math_big
            // test_permutations_and_combinations with the inliner on reached
            // it. Fill from the preds we do have and poison the missing
            // edges, then seal the state.
            // NOTE(odin-tilde): this is only sound when the missing edge is
            // truly unreachable. A loop back edge whose chain lost its header
            // is reachable, and poisoning it miscompiles (test_permutations_
            // and_combinations at TILDE_INLINE_MAX_NODES=600: the allocator
            // becomes {0x11,1} and mem_free jumps to garbage). The real fix is
            // to repair the loop header's memory chain, not to poison it.
            FOR_N(j, 1, curr->input_count) {
                MemoryState* pred = start_of_memory_sese(sese2set, curr->inputs[j]);
                FOR_N(i, 0, ctx->local_count) {
                    TB_Node* phi = state->phis[i];
                    if (phi == NULL) { continue; }

                    TB_Node* val = pred != NULL ? pred->latest[1 + i] : NULL;
                    if (phi_is_stub(phi)) {
                        phi_stub_record(f, phi, j, val);
                    } else {
                        if (phi_is_stub(val)) { phi_stub_materialize(f, val); }
                        if (val == NULL) { val = make_poison(f, phi->dt); }
                        set_input(f, phi, val, j);
                    }
                }
            }
            state->sealed = true;
        }
    } else {
        nl_table_for(e, &state->non_aliasing) {
            nl_table_put(non_aliasing, e->k, e->v);
        }

        if (latest && (curr->type != TB_PROJ || curr->inputs[0]->type != TB_ROOT)) {
            TB_Node* old_mem = curr->inputs[curr->type == TB_MERGEMEM ? 2 : 1];
            MemoryState* pred = start_of_memory_sese(sese2set, old_mem);
            if (pred != NULL) {
                memcpy(latest, pred->latest, (1 + ctx->local_count) * sizeof(TB_Node*));
            }
        }
        state->sealed = true;
    }

    #if TB_OPTDEBUG_MEMORY
    if (f->enable_log) {
        printf("  INIT   [ ");
        print_memory_state(non_aliasing);
        printf("]\n");
        print_var_state(ctx, state);
    }
    #endif

    for (;;) {
        int load_count = 0;
        TB_Node** loads = tb_arena_alloc(&f->tmp_arena, curr->user_count * sizeof(TB_Node*));

        // the next memory output, NULL if there's multiple
        TB_Node* next = NULL;
        FOR_USERS(u, curr) {
            TB_Node* use_n = USERN(u);
            int use_i = USERI(u);
            if (use_n->type == TB_LOAD && use_i == 1) {
                loads[load_count++] = use_n;
            }
        }

        FOR_USERS(u, curr) {
            TB_Node* use_n = USERN(u);
            int use_i = USERI(u);

            // not a real memory use
            if (curr->type == TB_SPLITMEM && use_n->type == TB_MERGEMEM && use_i == 1) {
                continue;
            }

            if (use_n->type == TB_PHI || is_mem_end_op(use_n) || use_n->type == TB_MERGEMEM) {
                next = NULL;
                break;
            } else if (cfg_is_mproj(use_n) || (use_i == 1 && tb_node_is_memory_out(use_n))) {
                if (next == NULL) { next = use_n; }
                else { next = NULL; break; }
            }
        }

        #if TB_OPTDEBUG_MEM2REG
        printf("  WALK %%%u [ ", curr->gvn);
        print_memory_state(non_aliasing);
        printf("]\n");
        #endif

        // TODO(NeGate): classify the effect
        int cat = 0;
        if (curr->type == TB_STORE) {
            cat = find_local_idx(ctx, curr->inputs[2]);
            if (cat == 0) {
                // normal store
                TB_Node* base;
                SimpleMemRef ref = find_simple_mem_ref(f, ctx, curr, &base);

                // An index still in the base is not one slot. off(off(r, i*16), 8)
                // and off(r, i*16+8) are the same element and must not be
                // forwarded from whichever spelling was recorded first
                // (polyz_unpack kept only the first byte of coeffs 2 and 3,
                // so ML-DSA's z never passed the norm check).
                if (base->type == TB_PTR_OFFSET) {
                    TB_Node* root = base;
                    while (root->type == TB_PTR_OFFSET) root = root->inputs[1];
                    // PATCH(odin-tilde): this went through every entry of the
                    // table to drop the ones with this root — on
                    // named_xml_entity_to_rune, thousands of entries for each
                    // store through an offset. Entries are only ever made in
                    // the else below, for a base that is not an offset, so an
                    // entry's root is its own key: there is at most one to drop.
                    nl_table_remove(non_aliasing, root);
                } else {
                MemorySet* set = memory_set_find_or_create(f, non_aliasing, base);
                if (set->cnt == 0) {
                    TB_OPTLOG(MEMORY, printf("  INVALIDATE ALL!\n"));

                    // first time constructing this set, previous writes to different bases
                    // might alias so they should be cleared.
                    //
                    // if we know the "object" that the pointer is referring to then we can strictly
                    // talk about aliasing.
                    memory_set_clear_except(non_aliasing, set);
                    memory_set_insert(f, non_aliasing, set, 0, ref);
                } else {
                    // check if we clobbered any stores
                    int idx = find_aliasing_store(ctx, set, ref.offset);
                    // Only the overwriting store may be the previous store's
                    // user. A load of the value (xxhash process_1's
                    // rotl*PRIME32_1) or an earlier field store that a later
                    // load still observes (XXH3_len_9to16_128b's low half of
                    // the widening multiply, hung off the high-half store)
                    // is not dead: identity_dead_store would hand that load
                    // the previous memory, the memset zero.
                    bool sole_user_is_overwrite = false;
                    if (idx >= 0 && idx < set->cnt && set->stores[idx].mem->user_count == 1) {
                        TB_User only = set->stores[idx].mem->users[0];
                        sole_user_is_overwrite = USERN(&only) == curr && USERI(&only) == 1;
                    }
                    TB_Node* covered = NULL;
                    if (
                        idx >= 0 && idx < set->cnt &&
                        !state->walked_once &&
                        sole_user_is_overwrite &&
                        ref.index == set->stores[idx].index &&
                        ref.offset >= set->stores[idx].offset &&
                        set->stores[idx].offset + set->stores[idx].size <= ref.offset + ref.size
                    ) {
                        covered = set->stores[idx].mem;
                    }
                    // PATCH(odin-tilde): a full overwrite only kills the previous
                    // store when that store dominates this one. The alias set at
                    // a merge is the union of every predecessor, so a later store
                    // (the named-result copy-back) was deleting a store from one
                    // arm. The load in the merge cannot be forwarded — that store
                    // does not dominate it — and then read the zeroing memset.
                    // mem_tlsf@block_locate_free lost the block pointer and every
                    // TLSF allocation failed.
                    TB_Node* covered_ctrl = covered ? covered->inputs[0] : NULL;
                    if (covered && covered_ctrl != NULL && curr->inputs[0] != NULL && fast_dommy(covered_ctrl, curr->inputs[0])) {
                        TB_Node* st_mem = covered;

                        // the entire previous write is eaten up by this write
                        TB_OPTLOG(MEMORY, printf("    DEAD-STORE %%%u\n", st_mem->gvn));
                        st_mem->type = TB_DEAD_STORE;
                        worklist_push(ctx->dead_worklist, st_mem);

                        // PATCH(odin-tilde): the dead entry stays in the set with
                        // mem->type == TB_DEAD_STORE which trips the TB_STORE assert
                        // in the load-elim path (and would forward the stale value).
                        // Replace it with the new store, which keeps the ordering
                        // intact (idx is the first entry with offset >= ref.offset).
                        set->stores[idx] = ref;
                    } else {
                        bool clobber = false;
                        if (idx > 0 && set->stores[idx - 1].offset + set->stores[idx - 1].size > ref.offset) {
                            // lower address store overlaps
                            clobber = true;
                        }

                        if (idx < set->cnt && ref.offset + ref.size > set->stores[idx].offset) {
                            // higher address store overlaps
                            clobber = true;
                        }

                        // PATCH(odin-tilde): the set is sorted by offset and
                        // searched with a binary search, so an overlapping
                        // write has to take the entries it overlaps out before
                        // the new one goes in at its sorted place. The old
                        // clobber branch just inserted at index 0: the array
                        // was unsorted from then on and later lookups could
                        // land on a stale entry — a load of ctx.v3 was
                        // forwarded the value from before two later stores
                        // (siphash's _compress once it was inlined into its
                        // caller's loop: every hash wrong).
                        int first = idx, last = idx;
                        bool partial = false;
                        while (first > 0 && set->stores[first - 1].offset + set->stores[first - 1].size > ref.offset) {
                            first--;
                        }
                        while (last < set->cnt && set->stores[last].offset < ref.offset + ref.size) {
                            last++;
                        }
                        FOR_N(q, first, last) {
                            if (set->stores[q].offset != ref.offset || set->stores[q].size != ref.size) {
                                partial = true;
                            }
                        }

                        // clobber all stores if there's any overlapping write
                        // TODO(NeGate): allow for some partial clobbering.
                        // (As before the fix: the other bases' sets go too —
                        // two base nodes can still be the same object at
                        // runtime; text/regex's optimizer relies on it.)
                        if (clobber || partial) {
                            TB_OPTLOG(MEMORY, printf("    CLOBBER\n"));
                            memory_set_clear_except(non_aliasing, set);
                        }
                        if (last > first) {
                            memmove(&set->stores[first], &set->stores[last], (set->cnt - last) * sizeof(SimpleMemRef));
                            set->cnt -= (last - first);
                        }
                        memory_set_insert(f, non_aliasing, set, first, ref);
                    }
                }
                }
            }

            if (latest) {
                TB_Node* old_mem = curr->inputs[1];
                if (cat == 0 || ctx->renames[cat - 1].is_mem) {
                    // rewrite memory edge
                    TB_ASSERT(latest[cat]);
                    if (old_mem != latest[cat]) {
                        set_input(f, curr, latest[cat], 1);

                        // invalidate old memory type
                        mark_node_n_users(f, curr);
                        latuni_set(f, curr, NULL);
                    }
                    latest[cat] = curr;
                } else {
                    // get rid of the store, we don't need it
                    latest[cat] = curr->inputs[3];

                    #if TB_OPTDEBUG_MEM2REG
                    printf("      STORE [cat=%d] = %%%u (KILLED %%%u)\n", cat, latest[cat]->gvn, curr->gvn);
                    #endif

                    curr->type = TB_DEAD_STORE;
                    set_input(f, curr, NULL, 2);
                    set_input(f, curr, NULL, 3);
                    worklist_push(ctx->dead_worklist, curr);
                }
            }
        } else if (curr->type != TB_PROJ && curr->type != TB_PHI && tb_node_is_memory_out(curr)) {
            // unknown memory access, clobber everything
            nl_table_clear(non_aliasing);

            if (latest) {
                int mem = curr->type == TB_MERGEMEM ? 2 : 1;
                if (curr != latest[0] && curr->inputs[mem] != latest[0]) {
                    TB_ASSERT(curr->inputs[mem] != curr);
                    set_input(f, curr, latest[0], mem);
                    mark_node_n_users(f, curr);
                }

                if (curr->type == TB_MERGEMEM && ctx->insert_merge) {
                    FOR_N(i, 1, f->root_node->input_count) {
                        TB_Node* end = f->root_node->inputs[i];
                        if (end->type != TB_RETURN && end->type != TB_TRAP && end->type != TB_UNREACHABLE) {
                            continue;
                        }

                        if (end->inputs[1] == curr) {
                            size_t j = 3;
                            FOR_N(i, 0, ctx->local_count) if (ctx->renames[i].is_mem) {
                                TB_ASSERT(latest[1 + i] != NULL && "TODO we should place a poison?");
                                set_input(f, curr, latest[1 + i], j++);
                            }
                            break;
                        }
                    }
                }
                latest[0] = curr;
            }
        }

        // TODO(NeGate): renaming loads
        if (curr->dt.type == TB_TAG_TUPLE) {
            // skip to mproj
            TB_ASSERT(curr->type != TB_SPLITMEM);
            curr = next_mem_user(curr);
            if (latest) {
                latest[0] = curr;
            }
        }

        // fixup any connected loads
        FOR_N(i, 0, load_count) {
            TB_Node* use_n = loads[i];
            int cat = find_local_idx(ctx, use_n->inputs[2]);

            TB_OPTLOG(MEMORY, printf("    LOAD %%%u (cat=%d)\n", use_n->gvn, cat));

            TB_Node* val = NULL;
            if (cat == 0) {
                // normal load, try to elim
                TB_Node* base;
                SimpleMemRef ref = find_simple_mem_ref(f, ctx, use_n, &base);
                TB_OPTLOG(MEMORY, printf("      REF [%%%u + %"PRId64"]\n", base->gvn, ref.offset));

                MemorySet* set = nl_table_get(non_aliasing, base);
                // Same gate as the store: a variable index is not a slot we
                // can forward. The recorded store may be an earlier spelling
                // of this address, or a different element entirely.
                if (set && base->type != TB_PTR_OFFSET) {
                    int idx = find_aliasing_store(ctx, set, ref.offset);
                    if (idx < set->cnt && set->stores[idx].index == ref.index && set->stores[idx].offset == ref.offset && set->stores[idx].size == ref.size) {
                        TB_Node* st = set->stores[idx].mem;
                        // PATCH(odin-tilde): after region merges the set is a union
                        // of per-path stores, the matched store may come from a
                        // sibling branch that never reaches this load. Forwarding
                        // it unconditionally miscompiled bufio@writer_write's err
                        // load at stage2 (unconditional .Negative_Write=11, no
                        // output). Require the store to dominate the load.
                        TB_Node* st_ctrl = st->inputs[0];
                        TB_Node* ld_ctrl = use_n->inputs[0];
                        if (st_ctrl != NULL && ld_ctrl != NULL && fast_dommy(st_ctrl, ld_ctrl)) {
                            TB_ASSERT(st->type == TB_STORE);
                            val = st->inputs[3];
                        }
                    }
                }
                { static const char* dbg = (const char*)-1;
                  if (dbg == (const char*)-1) { dbg = getenv("TB_DBG_MEMFIX"); }
                  if (dbg && f->super.name && strstr(f->super.name, dbg)) {
                      printf("MEMFIX %s LOAD %%%u cat=0 base=%%%u off=%"PRId64" size=%"PRId64" val=%s\n", f->super.name, use_n->gvn, base->gvn, ref.offset, ref.size, val ? "SET" : "null");
                  } }
            } else if (latest == NULL) {
                // PATCH(odin-tilde): restored from upstream (TODO(NeGate):
                // "this seems wrong"): a SESE walked a second time (loop
                // re-evaluation) has no latest[] to forward from. A load of a
                // local that only became one after the first walk (its
                // address was an identity phi of the local's pointer until
                // the peeps folded it) dereferenced NULL here —
                // regex_optimizer@optimize_subtree segfaulted. Keep the local
                // in memory so that load has something to read.
                ctx->renames[cat - 1].is_alive = true;
            } else if (!ctx->renames[cat - 1].is_mem) {
                TB_ASSERT(use_n->type == TB_LOAD);
                val = node_or_poison(f, latest[cat], use_n->dt);
                { static const char* dbg = (const char*)-1;
                  if (dbg == (const char*)-1) { dbg = getenv("TB_DBG_MEMFIX"); }
                  if (dbg && f->super.name && strstr(f->super.name, dbg)) {
                      printf("MEMFIX %s LOAD %%%u cat=%d latest=%%%u latestdt=%d lddt=%d\n", f->super.name, use_n->gvn, cat, latest[cat] ? latest[cat]->gvn : 0, latest[cat] ? (int)latest[cat]->dt.type : -1, (int)use_n->dt.type);
                  } }
            }

            if (val != NULL) {
                if (latest) {
                    TB_OPTLOG(MEMORY, printf("      ELIM %%%u => %%%u\n", use_n->gvn, val->gvn));

                    // PATCH(odin-tilde): the first read of the local past its merge is what the stub was waiting for
                    if (phi_is_stub(val)) { phi_stub_materialize(f, val); }

                    if (use_n->dt.raw != val->dt.raw) {
                        // it's one of the half constructed phis we've got laying around
                        if (val->type == TB_PHI && val->dt.type == TB_TAG_VOID) {
                            val->dt = use_n->dt;
                        } else {
                        // insert bitcast
                        TB_Node* cast = tb_alloc_node(f, TB_BITCAST, use_n->dt, 2, 0);
                        set_input(f, cast, val, 1);
                        val = cast;
                    }
                }

                int old = val->user_count;
                subsume_node(f, use_n, val);
                    if (val->user_count != old) {
                        CUIK_TIMED_BLOCK("mark") {
                            mark_node_n_users(f, val);
                        }
                    }
                }
            } else {
                if (cat > 0) {
                    ctx->renames[cat - 1].is_alive = true;
                }

                // rewrite memory edge
                if (latest && use_n->inputs[1] != latest[cat]) {
                    set_input(f, use_n, latest[cat], 1);
                    mark_node_n_users(f, use_n);
                }
            }
        }
        tb_arena_free(&f->tmp_arena, loads, curr->user_count * sizeof(TB_Node*));

        // advance memory node
        if (next == NULL) {
            break;
        }
        curr = next;
    }
    state->walked_once = true;

    IF_OPT(MEMORY) {
        printf("  FINAL  [ ");
        print_memory_state(non_aliasing);
        printf("]\n");
        print_var_state(ctx, state);
    }

    // Copy out the memory state
    nl_table_clear(&state->non_aliasing);
    nl_table_for(e, non_aliasing) {
        nl_table_put(&state->non_aliasing, e->k, e->v);
    }
    return curr;
}

static void postorder_memory(TB_Function* f, NL_Table* sese2set, TB_Worklist* sese_worklist, TB_Node* start, int local_count) {
    if (worklist_test_n_set(sese_worklist, start)) {
        return;
    }

    // walk successors first
    TB_Node* end = end_of_memory_sese(f, start);
    FOR_USERS(u, end) {
        TB_Node* use_n = USERN(u);
        int use_i = USERI(u);

        if (use_n->type == TB_MERGEMEM && use_i == 1) {
            // not a real memory use
        } else if (is_mem_end_op(use_n)) {
            // don't traverse past it
        } else if (use_n->type == TB_MERGEMEM || use_n->type == TB_PHI || cfg_is_mproj(use_n) || (use_i == 1 && tb_node_is_memory_out(use_n))) {
            postorder_memory(f, sese2set, sese_worklist, use_n, local_count);
        }
    }

    {
        TB_Node* curr = start;
        TB_OPTLOG(MEMORY, printf("SESE %zu:\n", dyn_array_length(sese_worklist->items)));
        for (;;) {
            TB_OPTLOG(MEMORY, printf("  WALK %%%u\n", curr->gvn));

            // the next memory output, NULL if there's multiple
            TB_Node* next = next_of_memory_sese(curr);
            if (next == NULL) {
                break;
            }
            curr = next;
        }
    }

    MemoryState* state = tb_arena_alloc(&f->tmp_arena, sizeof(MemoryState) + ((1 + local_count) * sizeof(TB_Node*)));
    *state = (MemoryState){ .refs = 1, .order = dyn_array_length(sese_worklist->items), .start = start };
    state->non_aliasing = nl_table_alloc(4);
    FOR_N(i, 0, 1 + local_count) {
        state->latest[i] = NULL;
    }
    nl_table_put(sese2set, start, state);

    if (start != end) {
        state->refs += 1;
        nl_table_put(sese2set, end, state);
    }

    // printf("SESE %d, %%%u -- %%%u\n", state->order, start->gvn, end->gvn);
    dyn_array_put(sese_worklist->items, start);
}

static TB_Node* node_uf_find(TB_Node** uf, TB_Node* n) {
    // find UF leader
    TB_Node* leader = n;
    while (uf[leader->gvn]) {
        leader = uf[leader->gvn];
    }

    // path compaction
    while (uf[n->gvn]) {
        TB_Node* next = uf[n->gvn];
        uf[n->gvn] = leader, n = next;
    }

    return leader;
}

int tb_opt_locals(TB_Function* f) {
    cuikperf_region_start("locals", NULL);
    TB_ASSERT(dyn_array_length(f->worklist->items) == 0);

    bool needs_to_rewrite = false;
    CUIK_TIMED_BLOCK("sroa") {
        // PATCH(odin-tilde): index-based iteration — tb_opt_sroa can split a
        // local, appending fresh TB_LOCALs (new root users) and realloc'ing
        // the users array, which leaves FOR_USERS' cached pointer iterator
        // dangling (__udivmodti4's 128-bit temporaries at stage>=1).
        size_t snapshot = f->node_count;
        size_t root_users = f->root_node->user_count;
        for (size_t ui = 0; ui < root_users && ui < f->root_node->user_count; ui++) {
            TB_Node* un = USERN(&f->root_node->users[ui]);
            if (un->type == TB_LOCAL && un->gvn < snapshot) {
                if (tb_opt_sroa(f, un) > 1) {
                    needs_to_rewrite = true;
                }
            }
        }
    }

    // find all locals
    LocalSplitter ctx = { 0 };
    TB_ArenaSavepoint sp = tb_arena_save(&f->tmp_arena);
    // PATCH(odin-tilde): the stubs live in the same savepoint
    ctx.stub_phis = aarray_create(&f->tmp_arena, TB_Node*, 64);
    ArenaArray(TB_Node*) locals = aarray_create(&f->tmp_arena, TB_Node*, 32);

    FOR_USERS(u, f->root_node) {
        if (USERN(u)->type == TB_LOCAL && !TB_NODE_GET_EXTRA_T(USERN(u), TB_NodeLocal)->has_split) {
            aarray_push(locals, USERN(u));
            ctx.local_count++;
        }
    }

    // find reasons for renaming
    ctx.renames = tb_arena_alloc(&f->tmp_arena, ctx.local_count * sizeof(Rename));
    int splits_needed = 1;

    size_t j = 0;
    aarray_for(i, locals) {
        TB_Node* addr = locals[i];
        RenameMode mode = RENAME_VALUE;
        TB_DataType dt = TB_TYPE_VOID;

        bool blackhole = false;
        FOR_USERS(mem, addr) {
            if (USERN(mem)->type == TB_BLACKHOLE) {
                blackhole = true;
            } else if (USERI(mem) == 1 && USERN(mem)->type == TB_PTR_OFFSET) {
                // pointer arith are also fair game, since they'd stay in bounds (given no UB)
                mode = RENAME_MEMORY;
                dt = TB_TYPE_MEMORY;
            } else if (USERI(mem) != 2 || !good_mem_op(f, USERN(mem))) {
                mode = RENAME_NONE;
                break;
            } else if (mode != RENAME_MEMORY) {
                if (USERN(mem)->type == TB_LOAD) {
                    dt = USERN(mem)->dt;
                } else if (USERN(mem)->type == TB_STORE) {
                    dt = USERN(mem)->inputs[3]->dt;
                }
            }
        }

        // PATCH(odin-tilde): a field address stored into an any is a value use
        // of the pointer. Splitting that local onto its own memory chain lets
        // fmt.println run before the store and read an uninitialized slot
        // (len(s) compared as 16, but the printed number changes every run).
        // Leave the local on the main chain.
        if (mode != RENAME_NONE && addr_value_escapes(addr)) {
            mode = RENAME_NONE;
        }

        done:
        if (mode != RENAME_NONE && dt.type != TB_TAG_VOID) {
            // allocate new alias index
            if (mode == RENAME_MEMORY) {
                TB_NodeLocal* local = TB_NODE_GET_EXTRA(addr);
                local->has_split = true;
                splits_needed += 1;
                needs_to_rewrite = true;
            } else if (mode == RENAME_VALUE) {
                needs_to_rewrite = true;
            }

            ctx.renames[j].is_mem = mode == RENAME_MEMORY;
            ctx.renames[j].is_alive = blackhole;
            ctx.renames[j].addr = addr;
            ctx.renames[j].dt = dt;
            j += 1;
        }
    }

    ctx.local_count = j;

    // PATCH(odin-tilde): find_local_idx's table. Filled from the top so that
    // the lowest index wins, as the scan it replaces did.
    ctx.addr_idx_cap = tb_next_pow2(f->node_count + 64);
    ctx.addr_idx = tb_arena_alloc(&f->tmp_arena, ctx.addr_idx_cap * sizeof(int32_t));
    memset(ctx.addr_idx, 0, ctx.addr_idx_cap * sizeof(int32_t));
    FOR_REV_N(i, 0, ctx.local_count) {
        ctx.addr_idx[ctx.renames[i].addr->gvn] = 1 + i;
    }

    // let's rewrite values & memory
    TB_Node* first_mem = next_mem_user(f->params[1]);
    if (first_mem) {
        TB_Node** latest = tb_arena_alloc(&f->tmp_arena, (1 + ctx.local_count) * sizeof(TB_Node*));
        FOR_N(i, 1, 1 + ctx.local_count) { latest[i] = NULL; }

        // if there's already a capable split just use that
        if (first_mem->type == TB_SPLITMEM && f->params[1]->user_count == 1) {
            latest[0] = first_mem;
            FOR_N(i, 0, ctx.local_count) if (ctx.renames[i].is_mem) {
                latest[1 + i] = first_mem;
            }
        } else if (splits_needed > 1) {
            TB_Node* split = tb_alloc_node(f, TB_SPLITMEM, TB_TYPE_MEMORY, 2, 0);

            // move initial effect to split's proj0
            subsume_node2(f, f->params[1], split);

            set_input(f, split, f->params[0], 0);
            set_input(f, split, f->params[1], 1);

            FOR_N(i, 0, ctx.local_count) if (ctx.renames[i].is_mem) {
                latest[1 + i] = split;
                mark_node(f, latest[1 + i]);
            }
            mark_node(f, f->params[1]);
            mark_node(f, split);

            // each terminator has a separate merge, we can have multiple merges
            // per split which is a bit wacky.
            FOR_N(i, 1, f->root_node->input_count) {
                TB_Node* end = f->root_node->inputs[i];
                if (end->type != TB_RETURN && end->type != TB_TRAP && end->type != TB_UNREACHABLE) {
                    continue;
                }

                // merge node
                TB_Node* merge = tb_alloc_node(f, TB_MERGEMEM, TB_TYPE_MEMORY, 2 + splits_needed, 0);
                set_input(f, merge, f->params[0], 0);
                set_input(f, merge, split, 1);

                j = 1;
                FOR_N(i, 0, ctx.local_count) if (ctx.renames[i].is_mem) {
                    set_input(f, merge, latest[1 + i], 2 + j);
                    j += 1;
                }
                set_input(f, merge, end->inputs[1], 2);
                set_input(f, end, merge, 1);

                mark_node(f, merge);
                mark_node(f, end);

                ctx.insert_merge = true;
            }
            latest[0] = split;
        } else {
            latest[0] = f->params[1];
        }

        // tb_print(f);
        TB_OPTLOG(MEMORY, tb_print(f));
        TB_OPTLOG(MEMORY, __debugbreak());
        // __debugbreak();

        TB_Worklist sese_worklist;
        NL_Table sese2set = nl_table_alloc(20);
        worklist_alloc(&sese_worklist, 20);

        CUIK_TIMED_BLOCK("postorder_memory") {
            postorder_memory(f, &sese2set, &sese_worklist, f->params[1], ctx.local_count);
        }

        // printf("\n\n");

        MemoryState* initial_state = nl_table_get(&sese2set, f->params[1]);
        initial_state->non_aliasing = nl_table_alloc(20);
        memcpy(initial_state->latest, latest, (1 + ctx.local_count) * sizeof(TB_Node*));

        // basic loop finding
        ctx.postorder_len = dyn_array_length(sese_worklist.items);
        ctx.postorder_states = tb_arena_alloc(&f->tmp_arena, ctx.postorder_len * sizeof(MemoryState*));
        FOR_N(i, 0, ctx.postorder_len) {
            TB_Node* start = sese_worklist.items[i];
            MemoryState* state = nl_table_get(&sese2set, start);

            MemoryState* loop_tail = NULL;
            if (start->type == TB_PHI) {
                FOR_N(j, 1, start->input_count) {
                    MemoryState* pred = start_of_memory_sese(&sese2set, start->inputs[j]);
                    // a chain with no state is unreachable (or cyclic); it
                    // cannot be a loop tail.
                    if (pred == NULL) { continue; }

                    if (state->order >= pred->order) {
                        TB_OPTLOG(MEMORY, printf("  BACK: SESE %u -> SESE %u\n", state->order, pred->order));
                    } else {
                        TB_OPTLOG(MEMORY, printf("  FWD:  SESE %u -> SESE %u\n", state->order, pred->order));
                    }

                    if (state->order >= pred->order &&
                        // we wanna make sure the loop_tail is the "last" loop pred we see
                        (loop_tail == NULL || pred->order < loop_tail->order)
                    ) {
                        loop_tail = pred;
                    }
                }
            }

            if (loop_tail) {
                TB_OPTLOG(MEMORY, printf("MEMORY LOOP: SESE %u -> SESE %u\n", state->order, loop_tail->order));
                state->is_loop = true;
                loop_tail->loop_head = state;
            }
            ctx.postorder_states[i] = state;
        }

        // we don't need it anymore for the postorder walk, we
        // use it for tracking dead stores now.
        worklist_clear(&sese_worklist);
        ctx.dead_worklist = &sese_worklist;

        // RPO walk, any time we hit a loop tail, we re-eval the
        // loop head and if it made progress we revert back to the
        // loop head for processing.
        NL_Table non_aliasing = nl_table_alloc(16);
        int i = ctx.postorder_len;
        while (i--) {
            MemoryState* state = ctx.postorder_states[i];
            TB_ASSERT(state->order == i);

            if (!state->sealed) {
                cuikperf_region_start("transfer", NULL);
                process_sese(f, &sese2set, &ctx, state->start, state, &non_aliasing);
                cuikperf_region_end();

                if (state->loop_head && !state->loop_head->sealed) {
                    if (state->is_loop) {
                        process_sese(f, &sese2set, &ctx, state->start, state, &non_aliasing);
                    }

                    TB_Node* header = state->loop_head->start;
                    TB_ASSERT(header->type == TB_PHI);

                    bool ready = true;
                    FOR_N(j, 1, header->input_count) {
                        if (header->inputs[j] == NULL) {
                            ready = false;
                            break;
                        }
                    }

                    if (ready) {
                        TB_OPTLOG(MEMORY, printf("  MEMORY LOOP: SESE %u is ready\n", state->loop_head->order));

                        i = state->loop_head->order + 1;
                    } else {
                        TB_OPTLOG(MEMORY, printf("  MEMORY LOOP: SESE %u is not ready\n", state->loop_head->order));
                    }
                }
            }
        }
        tb_arena_free(&f->tmp_arena, ctx.postorder_states, dyn_array_length(sese_worklist.items) * sizeof(MemoryState*));

        // memory teardown
        CUIK_TIMED_BLOCK("teardown") {
            nl_table_for(set, &sese2set) {
                MemoryState* state = set->v;
                if (--state->refs == 0) {
                    nl_table_for(e, &state->non_aliasing) {
                        MemorySet* set = e->v;
                        cuik_free(set->stores);
                    }
                    nl_table_free(state->non_aliasing);
                }
            }
            nl_table_free(non_aliasing);
            nl_table_free(sese2set);
        }

        // PATCH(odin-tilde): local phis nobody read past their merge (see PhiStub)
        CUIK_TIMED_BLOCK("drop stubs") {
            aarray_for(i, ctx.stub_phis) {
                TB_Node* phi = ctx.stub_phis[i];
                if (phi_is_stub(phi)) {
                    // never an operand: no load of the local past its merge
                    TB_ASSERT(phi->user_count == 0);
                    // PATCH(odin-tilde, 2026-12-11): account the dropped stub
                    // as dead. Without this the node_count keeps every stub
                    // ever allocated (426k on runtime@write_write_type, ~20k
                    // real nodes), compaction never reaches its 0.2 dead
                    // ratio, and the RA sizes its tables from the inflated
                    // count (math/big spent its time in allocate_loop).
                    f->dead_node_bytes += sizeof(TB_Node) + extra_bytes(phi);
                    phi->type = TB_NULL;
                }
            }
        }

        CUIK_TIMED_BLOCK("phi identities") {
            // from the newly marked phis, build up a disjoint-set for the
            // equivalence relations, then replace them all at once before
            // advancing to the peeps
            TB_Node** uf = tb_arena_alloc(&f->tmp_arena, f->node_count * sizeof(TB_Node*));
            FOR_N(i, 0, f->node_count) { uf[i] = NULL; }

            TB_Worklist* ws = f->worklist;
            int id = 0;
            for (size_t i = dyn_array_length(ws->items); i--;) {
                TB_Node* n = ws->items[i];
                // if we're not the leader, we've already been processed... somehow?
                if (n->type != TB_PHI || uf[n->gvn]) {
                    continue;
                }

                TB_Node* same = NULL;
                FOR_N(i, 1, n->input_count) {
                    TB_Node* in = node_uf_find(uf, n->inputs[i]);

                    if (in == n) continue;
                    if (same && same != in) { same = n; break; }
                    same = in;
                }

                if (same != n) {
                    TB_ASSERT(same);
                    TB_ASSERT(uf[same->gvn] == NULL);
                    uf[n->gvn] = same;
                    subsume_node(f, n, same);
                    id++;
                }
            }

            /* for (size_t i = 0; i < dyn_array_length(ws->items); i++) {
                TB_Node* n = ws->items[i];
                if (n->type == TB_PHI && uf[n->gvn]) {
                    TB_Node* same = node_uf_find(uf, n);
                    TB_ASSERT(same == uf[n->gvn]);

                    tb_print_dumb_node(NULL, n);
                    printf(" => ");
                    tb_print_dumb_node(NULL, same);
                    printf("\n");

                }
            } */

            /* TB_Node* n;
            while (n = worklist_pop(&sese_worklist), n) {
                if (n->type == TB_PHI || n->type == TB_DEAD_STORE) {
                    subsume_node(f, n, n->inputs[1]);
                } else {
                    tb_kill_node(f, n);
                }
            }
            __debugbreak();*/
        }

        CUIK_TIMED_BLOCK("kill nodes") {
            FOR_N(i, 0, ctx.local_count) if (!ctx.renames[i].is_alive) {
                if (addr_value_escapes(ctx.renames[i].addr)) {
                    continue;
                }
                // PATCH(odin-tilde): a load the walk never reached still reads
                // this local. That happens for code in a block the peeps have
                // since cut off (its memory chain starts at a poison node, so
                // postorder_memory does not visit it). Killing the local left
                // the load with a dead address and tripped compaction's
                // "dangling input" assert (seen on inlined io.write bodies).
                // Such a local is simply not promoted.
                //
                // PATCH(odin-tilde, 2026-12-11): the scan must walk through
                // PTR_OFFSET bases. A load of a field (`off(local, k)` used as
                // the address) is not a direct user of the local, so the old
                // one-level check missed it and killed the base anyway — the
                // offset then held a TB_NULL input and compaction asserted
                // (encoding_cbor@tag_base64_marshal, inline-on).
                bool unread = addr_chain_unread(ctx.renames[i].addr);
                if (unread) {
                    ctx.renames[i].is_alive = true;
                    continue;
                }
                // discover all dead stores and addresses
                worklist_push(&sese_worklist, ctx.renames[i].addr);

                FOR_USERS(u, ctx.renames[i].addr) {
                    if (USERN(u)->type == TB_PTR_OFFSET) {
                        kill_offset_stores(&sese_worklist, USERN(u));
                    } else if (USERN(u)->type == TB_STORE || USERN(u)->type == TB_DEAD_STORE) {
                        worklist_push(&sese_worklist, USERN(u));
                    }
                }
            }

            TB_Node* n;
            while (n = worklist_pop(&sese_worklist), n) {
                if (n->type == TB_STORE || n->type == TB_DEAD_STORE) {
                    subsume_node(f, n, n->inputs[1]);
                } else {
                    tb_kill_node(f, n);
                }
            }
        }

        worklist_free(&sese_worklist);
    }

    tb_arena_restore(&f->tmp_arena, sp);
    cuikperf_region_end();

    return needs_to_rewrite;
}
