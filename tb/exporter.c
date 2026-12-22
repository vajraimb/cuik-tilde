#include "tb_internal.h"

TB_ExportBuffer tb_coff_write_output(TB_Module* restrict m, TB_Arena* dst_arena, const IDebugFormat* dbg);
TB_ExportBuffer tb_macho_write_output(TB_Module* restrict m, TB_Arena* dst_arena, const IDebugFormat* dbg);
TB_ExportBuffer tb_elf64obj_write_output(TB_Module* restrict m, TB_Arena* dst_arena, const IDebugFormat* dbg);
TB_ExportBuffer tb_wasm_write_output(TB_Module* restrict m, TB_Arena* dst_arena, const IDebugFormat* dbg);

static const IDebugFormat* find_debug_format(TB_DebugFormat debug_fmt) {
    // Place all debug formats here
    extern IDebugFormat tb__codeview_debug_format;
    extern IDebugFormat tb__sdg_debug_format;

    switch (debug_fmt) {
        case TB_DEBUGFMT_SDG: return &tb__sdg_debug_format;
        case TB_DEBUGFMT_CODEVIEW: return &tb__codeview_debug_format;
        default: return NULL;
    }
}

typedef struct {
    TB_Symbol** keys;
    size_t cap;
} TB_SymSet;

static size_t tb_symset_hash(TB_Symbol* s) {
    uintptr_t x = (uintptr_t)s;
    x ^= x >> 33;
    x *= (uintptr_t)0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)x;
}

// returns true if `s` was newly inserted
static bool tb_symset_add(TB_SymSet* set, TB_Symbol* s) {
    if (s == NULL) { return false; }
    size_t mask = set->cap - 1;
    size_t i = tb_symset_hash(s) & mask;
    while (set->keys[i] != NULL) {
        if (set->keys[i] == s) { return false; }
        i = (i + 1) & mask;
    }
    set->keys[i] = s;
    return true;
}

static bool tb_symset_has(TB_SymSet* set, TB_Symbol* s) {
    if (s == NULL) { return false; }
    size_t mask = set->cap - 1;
    size_t i = tb_symset_hash(s) & mask;
    while (set->keys[i] != NULL) {
        if (set->keys[i] == s) { return true; }
        i = (i + 1) & mask;
    }
    return false;
}

// Drop private functions/globals that no public symbol can reach. The Odin
// tilde frontend queues every semantically referenced procedure, including
// helpers that the LLVM backend's globaldce removes after inlining; without
// this the Mach-O object keeps hundreds of unreachable functions (sculta
// odin-cli: 556 funcs/~684KB text vs LLVM 159/~122KB).
static void tb_prune_unused_symbols(TB_Module* m) {
    size_t count = 0;
    nbhs_for(entry, &m->symbols) { count++; }
    if (count == 0) { return; }

    TB_SymSet seen;
    seen.cap = tb_next_pow2(count * 2 + 16);
    seen.keys = calloc(seen.cap, sizeof(TB_Symbol*));
    TB_Symbol** queue = malloc((count * 2 + 32) * sizeof(TB_Symbol*));
    size_t head = 0, tail = 0;

    // public functions/globals are externally visible roots
    nbhs_for(entry, &m->symbols) {
        TB_Symbol* s = *entry;
        if (s->tag == TB_SYMBOL_EXTERNAL) { continue; }
        if (s->linkage == TB_LINKAGE_PUBLIC && tb_symset_add(&seen, s)) {
            queue[tail++] = s;
        }
    }
    if (tail == 0) { free(seen.keys); free(queue); return; }

    while (head < tail) {
        TB_Symbol* s = queue[head++];
        if (s->tag == TB_SYMBOL_FUNCTION) {
            TB_Function* f = (TB_Function*)s;
            TB_FunctionOutput* out = f->output;
            if (out != NULL) {
                for (TB_SymbolPatch* p = out->first_patch; p != NULL; p = p->next) {
                    if (p->target != NULL && tb_symset_add(&seen, p->target)) {
                        queue[tail++] = p->target;
                    }
                }
            }
        } else if (s->tag == TB_SYMBOL_GLOBAL) {
            TB_Global* g = (TB_Global*)s;
            for (uint32_t i = 0; i < g->obj_count; i++) {
                if (g->objects[i].type == TB_INIT_OBJ_RELOC && g->objects[i].reloc != NULL) {
                    TB_Symbol* r = g->objects[i].reloc;
                    if (tb_symset_add(&seen, r)) {
                        queue[tail++] = r;
                    }
                }
            }
        }
    }

    nbhs_for(entry, &m->symbols) {
        TB_Symbol* s = *entry;
        if (s->linkage != TB_LINKAGE_PRIVATE) { continue; }
        if (s->tag != TB_SYMBOL_FUNCTION && s->tag != TB_SYMBOL_GLOBAL) { continue; }
        if (!tb_symset_has(&seen, s)) {
            s->tag = TB_SYMBOL_DEAD;
        }
    }
    free(seen.keys);
    free(queue);
}

TB_API TB_ExportBuffer tb_module_object_export(TB_Module* m, TB_Arena* dst_arena, TB_DebugFormat debug_fmt){
    typedef TB_ExportBuffer ExporterFn(TB_Module* restrict m, TB_Arena* dst_arena, const IDebugFormat* dbg);

    // map target systems to exporters (maybe we wanna decouple this later)
    static ExporterFn* const fn[TB_SYSTEM_MAX] = {
        [TB_SYSTEM_WINDOWS] = tb_coff_write_output,
        [TB_SYSTEM_MACOS]   = tb_macho_write_output,
        [TB_SYSTEM_LINUX]   = tb_elf64obj_write_output,
        [TB_SYSTEM_WASM]    = tb_wasm_write_output,
    };

    assert(fn[m->target_system] != NULL && "TODO");
    TB_ExportBuffer e;
    CUIK_TIMED_BLOCK("export") {
        if (getenv("TB_NO_SYMBOL_PRUNE") == NULL) {
            tb_prune_unused_symbols(m);
        }
        e = fn[m->target_system](m, dst_arena, find_debug_format(debug_fmt));
    }
    return e;
}

TB_API bool tb_export_buffer_to_file(TB_ExportBuffer buffer, const char* path) {
    if (buffer.total == 0) {
        fprintf(stderr, "\x1b[31merror\x1b[0m: could not export '%s' (no contents)\n", path);
        return false;
    }

    FILE* file = fopen(path, "wb");
    if (file == NULL) {
        fprintf(stderr, "\x1b[31merror\x1b[0m: could not open file for writing! %s\n", path);
        return false;
    }

    for (TB_ExportChunk* c = buffer.head; c != NULL; c = c->next) {
        if (c->size > 0 && fwrite(c->data, c->size, 1, file) != 1) {
            fprintf(stderr, "\x1b[31merror\x1b[0m: could not write to file! %s (not enough storage?)\n", path);
            return false;
        }
    }

    fclose(file);
    return true;
}

// Deterministic tie-break: symbol names are unique per module (the symbol
// table interns by name and panics on collision), and insertion order into
// that table is not deterministic under parallel codegen, so when ordinals
// compare equal we fall back to the name to keep layout reproducible.
static int compare_symbol_names(const TB_Symbol* sym_a, const TB_Symbol* sym_b) {
    size_t len_a = sym_a->name_length;
    size_t len_b = sym_b->name_length;
    size_t min_len = len_a < len_b ? len_a : len_b;
    int c = min_len ? memcmp(sym_a->name, sym_b->name, min_len) : 0;
    if (c != 0) { return c; }
    return (len_a > len_b) - (len_a < len_b);
}

static int compare_symbols(const void* a, const void* b) {
    const TB_Symbol* sym_a = *(const TB_Symbol**) a;
    const TB_Symbol* sym_b = *(const TB_Symbol**) b;
    if (sym_a->ordinal != sym_b->ordinal) {
        return (sym_a->ordinal > sym_b->ordinal) - (sym_a->ordinal < sym_b->ordinal);
    }
    if (sym_a != sym_b) {
        return compare_symbol_names(sym_a, sym_b);
    }
    return 0;
}

static int compare_functions(const void* a, const void* b) {
    const TB_FunctionOutput* sym_a = *(const TB_FunctionOutput**) a;
    const TB_FunctionOutput* sym_b = *(const TB_FunctionOutput**) b;
    if (sym_a->ordinal != sym_b->ordinal) {
        return (sym_a->ordinal > sym_b->ordinal) - (sym_a->ordinal < sym_b->ordinal);
    }
    if (sym_a != sym_b) {
        return compare_symbol_names((const TB_Symbol*) sym_a->parent, (const TB_Symbol*) sym_b->parent);
    }
    return 0;
}

static void layout_section(TB_ModuleSection* restrict section) {
    CUIK_TIMED_BLOCK_ARGS("layout section", section->name) {
        size_t offset = 0;

        dyn_array_for(i, section->globals) {
            TB_Global* g = section->globals[i];

            offset = align_up(offset, g->align);
            g->pos = offset;
            offset += g->size;
        }
        section->total_size = offset;
    }
}

ExportList tb_module_layout_sections(TB_Module* m) {
    TB_Arena* arena = &tb_thread_info(m)->tmp_arena;

    CUIK_TIMED_BLOCK("resize barrier") {
        symbolhs_resize_barrier(&m->symbols);
    }

    DynArray(TB_External*) externals = NULL;

    // unpack function data into the streams we actually care for.
    nbhs_for(entry, &m->symbols) {
        TB_Symbol* s = *entry;

        if (s->tag == TB_SYMBOL_EXTERNAL) {
            TB_Symbol* resolved = atomic_load_explicit(&((TB_External*) s)->resolved, memory_order_relaxed);
            if (resolved != NULL) { s = resolved; }
        }

        switch (s->tag) {
            case TB_SYMBOL_FUNCTION: {
                TB_Function* f = (TB_Function*) s;
                TB_ModuleSection* sec = &m->sections[f->section];

                // we only care for compiled functions
                TB_FunctionOutput* out_f = f->output;
                if (out_f != NULL) {
                    out_f->ordinal = f->super.ordinal;
                    dyn_array_put(sec->funcs, out_f);
                }
                break;
            }
            case TB_SYMBOL_GLOBAL: {
                TB_Global* g = (TB_Global*) s;
                TB_ModuleSection* sec = &m->sections[g->parent];
                dyn_array_put(sec->globals, g);
                break;
            }
            case TB_SYMBOL_EXTERNAL: {
                TB_External* e = (TB_External*) s;
                dyn_array_put(externals, e);
                break;
            }
            default: break;
        }
    }

    dyn_array_for(i, m->sections) {
        TB_ModuleSection* sec = &m->sections[i];

        CUIK_TIMED_BLOCK_ARGS("sort", sec->name) {
            qsort(sec->funcs, dyn_array_length(sec->funcs), sizeof(TB_FunctionOutput*), compare_functions);
            qsort(sec->globals, dyn_array_length(sec->globals), sizeof(TB_Symbol*), compare_symbols);
        }

        // Same story for the externs: they are collected in symbol-table
        // order, i.e. the order parallel codegen happened to create them in,
        // and every object writer emits the import entries in this order.
        CUIK_TIMED_BLOCK("sort externs") {
            qsort(externals, dyn_array_length(externals), sizeof(TB_External*), compare_symbols);
        }

        // layout
        CUIK_TIMED_BLOCK_ARGS("layout", sec->name) {
            // place functions first
            size_t offset = 0;
            dyn_array_for(i, sec->funcs) {
                sec->funcs[i]->code_pos = offset;
                offset += sec->funcs[i]->code_size;
            }

            // then globals
            dyn_array_for(i, sec->globals) {
                TB_Global* g = sec->globals[i];

                offset = align_up(offset, g->align);
                g->pos = offset;
                offset += g->size;
            }

            sec->total_size = offset;
        }
    }

    // prune any dead sections
    size_t j = 0;
    dyn_array_for(i, m->sections) {
        if (dyn_array_length(m->sections[i].funcs) != 0 || dyn_array_length(m->sections[i].globals) != 0) {
            if (i != j) {
                // remap the section handles
                TB_ModuleSection* sec = &m->sections[i];
                dyn_array_for(i, sec->funcs) {
                    sec->funcs[i]->parent->section = j;
                    sec->funcs[i]->section = j;
                }

                dyn_array_for(i, sec->globals) {
                    sec->globals[i]->parent = j;
                }

                m->sections[j] = m->sections[i];
            }
            j += 1;
        }
    }
    dyn_array_set_length(m->sections, j);

    return (ExportList){ dyn_array_length(externals), externals };
}

size_t tb_helper_write_section(TB_Module* m, size_t write_pos, TB_ModuleSection* section, uint8_t* output, uint32_t pos) {
    assert(write_pos == pos);
    uint8_t* data = &output[pos];

    // the alignment padding between globals (and the gap before the first
    // one) belongs to no init object, and the output buffer is arena memory:
    // whatever an earlier user left there went into the object file, so the
    // same program linked to a different binary now and then (two stray bytes
    // in map_probe's __DATA). Globals themselves are still zeroed below, the
    // single memset here covers everything that is not written afterwards.
    memset(data, 0, section->total_size);

    // place functions
    dyn_array_for(i, section->funcs) {
        TB_FunctionOutput* out_f = section->funcs[i];

        if (out_f != NULL) {
            memcpy(data + out_f->code_pos, out_f->code, out_f->code_size);
        }
    }

    // place globals
    dyn_array_for(i, section->globals) {
        TB_Global* restrict g = section->globals[i];

        memset(&data[g->pos], 0, g->size);
        FOR_N(k, 0, g->obj_count) {
            if (g->objects[k].type == TB_INIT_OBJ_REGION) {
                if (!(g->objects[k].offset + g->objects[k].region.size <= g->size)) {
                    fprintf(stderr, "[cuik] global region overflow: %s offset=%zu region=%zu size=%zu\n",
                            g->super.name ? g->super.name : "?", (size_t)g->objects[k].offset,
                            g->objects[k].region.size, (size_t)g->size);
                }
                assert(g->objects[k].offset + g->objects[k].region.size <= g->size);
                memcpy(&data[g->pos + g->objects[k].offset], g->objects[k].region.ptr, g->objects[k].region.size);
            }
        }
    }

    return write_pos + section->total_size;
}

size_t tb__layout_relocations(TB_Module* m, DynArray(TB_ModuleSection) sections, const ICodeGen* restrict code_gen, size_t output_size, size_t reloc_size) {
    // calculate relocation layout
    dyn_array_for(i, sections) {
        TB_ModuleSection* sec = &sections[i];
        size_t reloc_count = 0;

        dyn_array_for(i, sec->funcs) {
            reloc_count += code_gen->emit_call_patches(m, sec->funcs[i]);
        }

        dyn_array_for(j, sec->globals) {
            TB_Global* restrict g = sec->globals[j];
            FOR_N(k, 0, g->obj_count) {
                reloc_count += (g->objects[k].type == TB_INIT_OBJ_RELOC);
            }
        }

        sec->reloc_count = reloc_count;
        sec->reloc_pos = output_size;
        output_size += reloc_count * reloc_size;
    }

    return output_size;
}

TB_ExportChunk* tb_export_make_chunk(TB_Arena* arena, size_t size) {
    TB_ExportChunk* c = tb_arena_alloc(arena, sizeof(TB_ExportChunk) + size);
    c->next = NULL;
    c->pos  = 0;
    c->size = size;
    return c;
}

void tb_export_append_chunk(TB_ExportBuffer* buffer, TB_ExportChunk* c) {
    if (buffer->head == NULL) {
        buffer->head = buffer->tail = c;
    } else {
        buffer->tail->next = c;
        buffer->tail = c;
    }

    c->pos = buffer->total;
    buffer->total += c->size;
}
