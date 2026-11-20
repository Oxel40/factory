/* Golden dequantization samples for the 13 weight formats of this model.
 *
 * Every value this file writes comes out of ggml. The model's own block bytes are read and
 * handed to `ggml_get_type_traits(type)->to_float` (ggml.h), ggml's dispatch to the
 * `dequantize_row_*` functions of ggml/src/ggml-quants.c; the F16 and BF16 extras go through
 * `ggml_fp16_to_fp32` and `ggml_bf16_to_fp32` (ggml.h). There is no dequantization arithmetic
 * here: the arithmetic is offsets and sizes, and those come from ggml too (`ggml_row_size`,
 * `ggml_blck_size`, `ggml_type_size`). The tensor layout comes from ggml's GGUF reader
 * (ggml/src/gguf.cpp): `gguf_init_from_file` with `no_alloc`, `gguf_get_n_tensors`,
 * `gguf_get_tensor_name`, `gguf_get_tensor_type`, `gguf_get_tensor_ne`,
 * `gguf_get_tensor_offset`, `gguf_get_data_offset`.
 *
 * Usage: dequant OUT_DIR SHARD...
 *
 * Per format, two samples of the model's bytes: the start of the first tensor of that type in
 * tensor-info order (shard order, then tensor-info order inside a shard), and the middle of
 * the largest tensor of that type by element count; plus, for F16 and BF16, a synthetic sample
 * of boundary values. One output file per format, `<stem>.bin`, holding its samples back to
 * back, little-endian, no padding:
 *
 *   u32 type_id          the ggml/GGUF type id of the tensor the bytes came from
 *   u32 element_count    elements in this sample
 *   u64 byte_count       raw block bytes that follow
 *   byte_count bytes     the model's block bytes, copied unchanged
 *   element_count f32    the values ggml dequantized them to
 *
 * A README table (file, sample, tensor name, element offset, ggml call) goes to stdout.
 *
 * The IQ lookup tables of `ggml/src/ggml-common.h` are written next to the samples, in `tables/`,
 * as the raw little-endian elements of each array: an IQ code is an index into one of them, so a
 * Zig copy of one has to be checked against ggml's own array and not only against the values a
 * sample happens to decode.
 */

/* ggml-common.h emits its `GGML_TABLE_BEGIN` arrays for the first translation unit that defines
 * both of these macros, and `ggml.h` does not include this header, so including it later than
 * `ggml.h` would give the declarations of the block structs without the arrays. */
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml.h"
#include "gguf.h"

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The headers are written with fwrite of host integers and the values with fwrite of the float
 * array, so the host has to be little-endian for the output files to be little-endian. */
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "this generator writes little-endian files and this host is not little-endian"
#endif

#define format_count      13u /* the formats of src/gguf/tensor_type.zig */
#define table_count        5u /* the IQ arrays of ggml-common.h the IQ dequantizers read */
#define sample_elements 4096u /* elements per model sample, whole blocks of every format */
#define special_count      7u /* synthetic values: +0, -0, +inf, -inf, NaN, the smallest
                                 subnormal and the largest finite value */
#define shard_count_max    4u /* shards one run may read */

/* One format, and the stem of the file its samples go into. The type ids are ggml's (ggml.h),
 * which are the ids a GGUF tensor info stores. */
struct format_spec {
    enum ggml_type type;
    const char *   stem;
};

static const struct format_spec formats[format_count] = {
    { GGML_TYPE_F32,     "f32"     },
    { GGML_TYPE_F16,     "f16"     },
    { GGML_TYPE_BF16,    "bf16"    },
    { GGML_TYPE_Q8_0,    "q8_0"    },
    { GGML_TYPE_Q2_0,    "q2_0"    },
    { GGML_TYPE_Q4_K,    "q4_k"    },
    { GGML_TYPE_Q5_K,    "q5_k"    },
    { GGML_TYPE_Q6_K,    "q6_k"    },
    { GGML_TYPE_IQ4_NL,  "iq4_nl"  },
    { GGML_TYPE_IQ4_XS,  "iq4_xs"  },
    { GGML_TYPE_IQ3_XXS, "iq3_xxs" },
    { GGML_TYPE_IQ3_S,   "iq3_s"   },
    { GGML_TYPE_IQ2_S,   "iq2_s"   },
};

/* One ggml lookup table, and the stem of the file its elements go into. `data` is the array
 * itself, `bytes` its `sizeof`, so the file is the array: same element width, same order, no
 * framing. The element type and entry count are here to be printed in the README. */
struct table_spec {
    const char * stem;
    const void * data;
    uint64_t     entries;
    uint64_t     element_bytes;
    uint64_t     bytes;
    const char * element_type;
};

#define TABLE_SPEC(type, name) \
    { #name, (name), sizeof(name) / sizeof((name)[0]), sizeof((name)[0]), sizeof(name), #type }

static const struct table_spec tables[table_count] = {
    TABLE_SPEC(uint8_t,  kmask_iq2xs),
    TABLE_SPEC(uint8_t,  ksigns_iq2xs),
    TABLE_SPEC(uint32_t, iq3xxs_grid),
    TABLE_SPEC(uint32_t, iq3s_grid),
    TABLE_SPEC(uint64_t, iq2s_grid),
};

/* The boundary values of a two-byte element, as the stored bit patterns. */
static const uint16_t f16_specials[special_count] = {
    0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0x0001, 0x7BFF,
};
static const uint16_t bf16_specials[special_count] = {
    0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x7F7F,
};

/* A tensor found in one of the shards, by shard and tensor-info index within that shard. */
struct tensor_ref {
    uint32_t shard_index;
    int64_t  tensor_id;
    uint64_t element_count;
    int      found;
};

struct format_scan {
    struct tensor_ref first;
    struct tensor_ref largest;
};

/* Elements in one block of this type, from ggml's type traits. */
static uint64_t block_elements_of(enum ggml_type type) {
    const uint64_t elements = ggml_blck_size(type);
    assert(elements >= 1); // every type has a block, even the unquantized ones
    return elements;
}

/* Elements to sample from a tensor of `tensor_elements`: a full sample when the tensor is big
 * enough, the whole tensor when it is smaller. A tensor's element count is always a whole
 * number of blocks of its type, because gguf.cpp refuses a first dimension that is not, and
 * `scan_shard` refuses a tensor with a dimension below 1, so this is never called with 0. */
static uint64_t sample_element_count(uint64_t tensor_elements) {
    const uint64_t elements = tensor_elements < sample_elements ? tensor_elements : sample_elements;
    return elements;
}

/* The element offset the sample starts at: 0 for the sample taken from the start of a tensor,
 * the middle of the tensor otherwise, pulled back when a middle sample would run past the end.
 * Every offset is a whole number of blocks, so the read never splits a block. */
static uint64_t sample_offset_elements(uint64_t tensor_elements, uint64_t elements,
                                       uint64_t block_elements, int middle) {
    if (!middle) {
        return 0;
    }
    const uint64_t tensor_blocks = tensor_elements / block_elements;
    uint64_t offset = (tensor_blocks / 2) * block_elements;
    if (offset + elements > tensor_elements) {
        offset = tensor_elements - elements; // both terms are whole blocks, so this is too
    }
    assert(offset % block_elements == 0);
    assert(offset + elements <= tensor_elements);
    return offset;
}

/* The tensors of one shard, recorded in scan order: the first tensor of a format seen anywhere
 * stays "first", and "largest" keeps the one with the most elements. A tensor with a dimension
 * below 1 is refused with a message: it would make every later size of the sample zero. */
static int scan_shard(const struct gguf_context * ctx, uint32_t shard_index,
                      struct format_scan * scans) {
    const int64_t tensor_count = gguf_get_n_tensors(ctx);
    assert(tensor_count >= 0);
    for (int64_t tensor_id = 0; tensor_id < tensor_count; ++tensor_id) {
        const enum ggml_type type = gguf_get_tensor_type(ctx, tensor_id);
        const int64_t * ne = gguf_get_tensor_ne(ctx, tensor_id);
        uint64_t elements = 1;
        for (uint32_t dim = 0; dim < GGML_MAX_DIMS; ++dim) {
            if (ne[dim] < 1) {
                fprintf(stderr, "tensor '%s' has dimension %d of %" PRId64 "\n",
                        gguf_get_tensor_name(ctx, tensor_id), (int) dim, ne[dim]);
                return 1;
            }
            elements *= (uint64_t) ne[dim]; // gguf.cpp fills the unused dimensions with 1
        }
        for (uint32_t index = 0; index < format_count; ++index) {
            if (formats[index].type != type) {
                continue;
            }
            struct tensor_ref * first = &scans[index].first;
            if (!first->found) {
                first->shard_index = shard_index;
                first->tensor_id = tensor_id;
                first->element_count = elements;
                first->found = 1;
            }
            struct tensor_ref * largest = &scans[index].largest;
            if (!largest->found || elements > largest->element_count) {
                largest->shard_index = shard_index;
                largest->tensor_id = tensor_id;
                largest->element_count = elements;
                largest->found = 1;
            }
        }
    }
    return 0;
}

static int write_u32(FILE * file, uint32_t value) {
    return fwrite(&value, sizeof value, 1, file) == 1 ? 0 : 1;
}

static int write_u64(FILE * file, uint64_t value) {
    return fwrite(&value, sizeof value, 1, file) == 1 ? 0 : 1;
}

/* How ggml made the values of a model sample, for the README's function column. The name in the
 * text is the type at hand, so a format ggml gives no `to_float` is named as itself rather than
 * as whatever format happens to be the one without it today. */
static const char * model_ggml_call(enum ggml_type type, char * buf, size_t buf_size) {
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    if (traits->to_float == NULL) {
        snprintf(buf, buf_size, "none: ggml gives %s no to_float, so its bytes are copied",
                 ggml_type_name(type));
    } else {
        snprintf(buf, buf_size, "ggml_get_type_traits(%s)->to_float", ggml_type_name(type));
    }
    return buf;
}

/* One model sample: seek to its blocks in the shard, read them, let ggml make the values, write
 * the framing. Nothing else in the model file is touched. */
static int emit_model_sample(FILE * out, FILE * shard_file, const struct gguf_context * ctx,
                             const struct tensor_ref * ref, int middle, uint8_t * blocks,
                             float * floats, size_t block_capacity, uint64_t * elements_out,
                             uint64_t * offset_out) {
    const enum ggml_type type = gguf_get_tensor_type(ctx, ref->tensor_id);
    const uint64_t block_elements = block_elements_of(type);
    const uint64_t elements = sample_element_count(ref->element_count);
    const uint64_t offset = sample_offset_elements(ref->element_count, elements,
                                                   block_elements, middle);
    const size_t byte_count = ggml_row_size(type, (int64_t) elements);
    assert(byte_count <= block_capacity);
    const size_t blocks_before = ggml_row_size(type, (int64_t) offset);
    const off_t file_offset = (off_t)(gguf_get_data_offset(ctx) +
                                      gguf_get_tensor_offset(ctx, ref->tensor_id) +
                                      blocks_before);
    if (fseeko(shard_file, file_offset, SEEK_SET) != 0) {
        fprintf(stderr, "seek to tensor '%s' failed: %s\n",
                gguf_get_tensor_name(ctx, ref->tensor_id), strerror(errno));
        return 1;
    }
    if (fread(blocks, byte_count, 1, shard_file) != 1) {
        fprintf(stderr, "reading %zu bytes of tensor '%s' failed\n", byte_count,
                gguf_get_tensor_name(ctx, ref->tensor_id));
        return 1;
    }
    /* ggml's own conversion. Its third argument is the element count, and each
     * dequantize_row_* asserts that that count is a whole number of blocks. */
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    if (traits->to_float != NULL) {
        traits->to_float(blocks, floats, (int64_t) elements);
    } else {
        /* F32 is the one format whose ggml type_traits entry has no `to_float`: an F32 to f32
         * conversion is a byte copy, so there is no ggml function to call for it. */
        assert(type == GGML_TYPE_F32);
        assert(byte_count == elements * ggml_type_size(type));
        memcpy(floats, blocks, byte_count);
    }
    if (write_u32(out, (uint32_t) type) || write_u32(out, (uint32_t) elements) ||
        write_u64(out, (uint64_t) byte_count) ||
        fwrite(blocks, byte_count, 1, out) != 1 ||
        fwrite(floats, sizeof(float), elements, out) != elements) {
        fprintf(stderr, "writing a sample of tensor '%s' failed\n",
                gguf_get_tensor_name(ctx, ref->tensor_id));
        return 1;
    }
    *elements_out = elements;
    *offset_out = offset;
    return 0;
}

/* The synthetic sample of a two-byte format: the boundary bit patterns written as the model
 * would store them, and ggml's own conversion of each one to f32. */
static int emit_special_sample(FILE * out, enum ggml_type type, const uint16_t * patterns,
                               float * floats, size_t block_capacity) {
    const size_t byte_count = ggml_row_size(type, (int64_t) special_count);
    assert(byte_count <= block_capacity);
    assert(type == GGML_TYPE_F16 || type == GGML_TYPE_BF16);
    if (type == GGML_TYPE_F16) {
        for (uint32_t index = 0; index < special_count; ++index) {
            floats[index] = ggml_fp16_to_fp32((ggml_fp16_t) patterns[index]);
        }
    } else {
        for (uint32_t index = 0; index < special_count; ++index) {
            const ggml_bf16_t pattern = { patterns[index] }; // ggml_bf16_t is a struct of bits
            floats[index] = ggml_bf16_to_fp32(pattern);
        }
    }
    if (write_u32(out, (uint32_t) type) || write_u32(out, special_count) ||
        write_u64(out, (uint64_t) byte_count) ||
        fwrite(patterns, sizeof(uint16_t), special_count, out) != special_count ||
        fwrite(floats, sizeof(float), special_count, out) != special_count) {
        fprintf(stderr, "writing the synthetic sample of type %d failed\n", (int) type);
        return 1;
    }
    return 0;
}

/* The special bit patterns of a format, or NULL for a format that has none. */
static const uint16_t * specials_of(enum ggml_type type) {
    if (type == GGML_TYPE_F16) {
        return f16_specials;
    }
    if (type == GGML_TYPE_BF16) {
        return bf16_specials;
    }
    return NULL;
}

static const char * sample_kind(int middle) {
    return middle ? "middle" : "first";
}

static void print_row(const char * file_name, const char * kind, const char * tensor_name,
                      uint64_t offset, const char * ggml_call) {
    printf("| %s | %s | `%s` | %" PRIu64 " | `%s` |\n", file_name, kind, tensor_name, offset,
           ggml_call);
}

/* The five IQ lookup tables, each written as the bytes of its own array and each documented by one
 * README row. The rows go to stdout after the sample rows, which is where run.sh's README ends up
 * with its `## Lookup tables` section. */
static int emit_tables(const char * out_dir) {
    printf("\n## Lookup tables\n\n");
    printf("The arrays the IQ formats decode through, written straight out of\n"
           "`ggml/src/ggml-common.h` by this generator. One file per array, holding its elements in\n"
           "the order ggml has them, little-endian, with no header, no padding and no count: the\n"
           "file name is the array name, and its length is `entries * element_bytes`.\n"
           "`src/quant/iq_tables.zig` copies these entries, and\n"
           "`tests/golden/dequantize_test.zig` compares the two copies entry for entry.\n\n");
    printf("| file | ggml array | element type | entries | bytes |\n");
    printf("| --- | --- | --- | --- | --- |\n");
    for (uint32_t index = 0; index < table_count; ++index) {
        const struct table_spec * table = &tables[index];
        char file_name[512];
        if (snprintf(file_name, sizeof file_name, "%s/tables/%s.bin", out_dir, table->stem) >=
            (int) sizeof file_name) {
            fprintf(stderr, "output path for table %s is too long\n", table->stem);
            return 1;
        }
        /* The element width times the entry count is what fwrite writes, so the file can never be
         * a prefix of the array or a repetition of part of it. */
        assert(table->entries * table->element_bytes == table->bytes);
        FILE * out = fopen(file_name, "wb");
        if (out == NULL) {
            fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
            return 1;
        }
        if (fwrite(table->data, table->bytes, 1, out) != 1) {
            fprintf(stderr, "writing table %s failed\n", table->stem);
            fclose(out);
            return 1;
        }
        if (fclose(out) != 0) {
            fprintf(stderr, "close %s: %s\n", file_name, strerror(errno));
            return 1;
        }
        printf("| tables/%s.bin | `%s` | `%s` | %" PRIu64 " | %" PRIu64 " |\n", table->stem,
               table->stem, table->element_type, table->entries, table->bytes);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s OUT_DIR SHARD...\n", argv[0]);
        return 1;
    }
    const char * out_dir = argv[1];
    const uint32_t shard_count = (uint32_t) (argc - 2);
    if (shard_count > shard_count_max) {
        fprintf(stderr, "%u shards given, at most %u are supported\n", shard_count,
                shard_count_max);
        return 1;
    }
    assert(sizeof(float) == 4); // the framing writes four bytes per value
    assert(format_count == 13); // the formats of src/gguf/tensor_type.zig
    assert(table_count == 5);   // the IQ arrays of ggml-common.h the IQ dequantizers read

    static uint8_t blocks[sample_elements * 4]; // the widest element is an F32
    static float floats[sample_elements];

    /* ggml reads each shard's header; the tensor bytes are read with plain seeks afterwards. */
    struct gguf_context * contexts[shard_count_max];
    FILE * shards[shard_count_max];
    uint32_t opened = 0;
    for (uint32_t index = 0; index < shard_count; ++index) {
        shards[index] = fopen(argv[2 + index], "rb");
        if (shards[index] == NULL) {
            fprintf(stderr, "open %s: %s\n", argv[2 + index], strerror(errno));
            return 1;
        }
        opened = index + 1;
        const struct gguf_init_params params = { .no_alloc = true, .ctx = NULL };
        contexts[index] = gguf_init_from_file(argv[2 + index], params);
        if (contexts[index] == NULL) {
            fprintf(stderr, "gguf_init_from_file failed for %s\n", argv[2 + index]);
            return 1;
        }
    }

    struct format_scan scans[format_count];
    memset(scans, 0, sizeof scans);
    int failed = 0;
    for (uint32_t index = 0; index < shard_count && !failed; ++index) {
        if (scan_shard(contexts[index], index, scans)) {
            failed = 1;
        }
    }

    /* One README row per sample written, matching the table header run.sh prints. */
    for (uint32_t index = 0; index < format_count && !failed; ++index) {
        const enum ggml_type type = formats[index].type;
        char file_name[512];
        char table_name[64];
        if (snprintf(file_name, sizeof file_name, "%s/%s.bin", out_dir, formats[index].stem) >=
            (int) sizeof file_name ||
            snprintf(table_name, sizeof table_name, "%s.bin", formats[index].stem) >=
            (int) sizeof table_name) {
            fprintf(stderr, "output path for %s is too long\n", formats[index].stem);
            failed = 1;
            break;
        }
        const struct tensor_ref * first = &scans[index].first;
        const struct tensor_ref * largest = &scans[index].largest;
        if (!first->found || !largest->found) {
            fprintf(stderr, "no tensor of type %s in the shards given\n",
                    ggml_type_name(type));
            failed = 1;
            break;
        }
        FILE * out = fopen(file_name, "wb");
        if (out == NULL) {
            fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
            failed = 1;
            break;
        }
        for (int middle = 0; middle < 2; ++middle) {
            const struct tensor_ref * ref = middle ? largest : first;
            const struct gguf_context * ctx = contexts[ref->shard_index];
            const char * tensor_name = gguf_get_tensor_name(ctx, ref->tensor_id);
            char ggml_call[128]; // the longest text the column writes is 57 bytes
            uint64_t sample_elements_written = 0;
            uint64_t offset = 0;
            if (emit_model_sample(out, shards[ref->shard_index], ctx, ref, middle, blocks,
                                  floats, sizeof blocks, &sample_elements_written, &offset)) {
                failed = 1;
                break;
            }
            assert(sample_elements_written <= sample_elements);
            print_row(table_name, sample_kind(middle), tensor_name, offset,
                      model_ggml_call(type, ggml_call, sizeof ggml_call));
        }
        const uint16_t * specials = specials_of(type);
        if (specials != NULL) {
            if (emit_special_sample(out, type, specials, floats, sizeof blocks)) {
                failed = 1;
            } else {
                print_row(table_name, "synthetic", "written here, not read from the model", 0,
                          type == GGML_TYPE_F16 ? "ggml_fp16_to_fp32" : "ggml_bf16_to_fp32");
            }
        }
        if (fclose(out) != 0) {
            fprintf(stderr, "close %s: %s\n", file_name, strerror(errno));
            failed = 1;
        }
    }

    /* The tables come after the samples: their README section follows the sample rows, and a
     * format whose sample could not be written has already failed the run. */
    if (!failed && emit_tables(out_dir)) {
        failed = 1;
    }

    for (uint32_t index = 0; index < opened; ++index) {
        if (contexts[index] != NULL) {
            gguf_free(contexts[index]);
        }
        fclose(shards[index]);
    }
    return failed;
}
