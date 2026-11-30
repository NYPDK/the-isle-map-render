/*
 * Zero-dependency C99 / C++11 single-header reader for IsleMapExtractor
 * scene and collision binary formats (IMSH, ITEX, instances.bin, ICLM, landscape).
 * Public domain (The Unlicense).
 *
 * Usage:
 *   #define ISLE_SCENE_IMPLEMENTATION
 *   #include "isle_scene.h"
 */

#ifndef ISLE_SCENE_H
#define ISLE_SCENE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ISLE_MAGIC_IMSH 0x48534D49u /* "IMSH" */
#define ISLE_MAGIC_ITEX 0x58455449u /* "ITEX" */
#define ISLE_MAGIC_IGRF 0x46524749u /* "IGRF" */
#define ISLE_MAGIC_ICLM 0x4D4C4349u /* "ICLM" */
#define ISLE_INVALID_ID 0xFFFFFFFFu
#define ISLE_SPLINE_BIT 0x80000000u

#pragma pack(push, 1)

typedef struct {
    uint32_t magic;
    uint32_t version;
    float    bbox_min[3];
    float    bbox_max[3];
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t section_count;
    uint32_t material_count;
} isle_imsh_header_t;

typedef struct {
    uint32_t material_slot;
    uint32_t first_index;
    uint32_t index_count;
    uint32_t flags;
} isle_imsh_section_t;

typedef struct {
    float   pos[3];
    float   normal[3];
    float   tangent[4];
    float   uv[2];
    uint8_t color[4];
} isle_imsh_vertex_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    uint32_t is_srgb;
    uint32_t channels;
} isle_itex_header_t;

typedef struct {
    uint32_t mesh_id;
    uint32_t override_offset;
    uint16_t override_count;
    uint16_t flags;
    float    r00, r01, r02, r03;
    float    r10, r11, r12, r13;
    float    r20, r21, r22, r23;
} isle_instance_t;

typedef struct {
    uint32_t flags;
    uint8_t  slope_behavior;
    uint8_t  water_kind;
    uint16_t pad;
    float    slope_angle_deg;
    float    bbox_min[3];
    float    bbox_max[3];
    uint32_t vertex_count;
    uint32_t triangle_count;
} isle_iclm_mesh_header_t;

typedef struct {
    uint32_t mesh_id;
    uint16_t flags;
    uint8_t  slope_behavior;
    uint8_t  water_kind;
    float    slope_angle_deg;
    uint32_t reserved;
    float    r00, r01, r02, r03;
    float    r10, r11, r12, r13;
    float    r20, r21, r22, r23;
} isle_collision_instance_t;

#pragma pack(pop)

/* Compile-time layout assertions */
typedef char isle_assert_imsh_hdr[sizeof(isle_imsh_header_t) == 48 ? 1 : -1];
typedef char isle_assert_imsh_sec[sizeof(isle_imsh_section_t) == 16 ? 1 : -1];
typedef char isle_assert_imsh_vtx[sizeof(isle_imsh_vertex_t) == 52 ? 1 : -1];
typedef char isle_assert_itex_hdr[sizeof(isle_itex_header_t) == 24 ? 1 : -1];
typedef char isle_assert_inst[sizeof(isle_instance_t) == 60 ? 1 : -1];
typedef char isle_assert_iclm_hdr[sizeof(isle_iclm_mesh_header_t) == 44 ? 1 : -1];
typedef char isle_assert_cinst[sizeof(isle_collision_instance_t) == 64 ? 1 : -1];

typedef struct {
    isle_imsh_header_t   hdr;
    uint32_t            *default_mat_ids;
    isle_imsh_section_t *sections;
    isle_imsh_vertex_t  *vertices;
    uint32_t            *indices;
    uint8_t             *raw_buf;
} isle_imsh_t;

typedef struct {
    isle_itex_header_t hdr;
    uint8_t           *rgba;
    uint8_t           *raw_buf;
} isle_itex_t;

typedef struct {
    isle_iclm_mesh_header_t hdr;
    const float            *verts;   /* vertex_count * 3 floats */
    const uint32_t         *indices; /* triangle_count * 3 uint32s */
} isle_iclm_mesh_t;

typedef struct {
    uint32_t          mesh_count;
    isle_iclm_mesh_t *meshes;
    uint8_t          *raw_buf;
} isle_iclm_t;

int  isle_load_imsh(const char *path, isle_imsh_t *out);
void isle_free_imsh(isle_imsh_t *mesh);

int  isle_load_itex(const char *path, isle_itex_t *out);
void isle_free_itex(isle_itex_t *tex);

int  isle_load_iclm(const char *path, isle_iclm_t *out);
void isle_free_iclm(isle_iclm_t *col);

static inline float isle_height_cm_from_u16(uint16_t h16, float origin_z, float scale_z) {
    return (float)((double)origin_z + (((double)h16 - 32768.0) / 128.0) * (double)scale_z);
}

static inline void isle_decode_landscape_normal(uint8_t bx, uint8_t by, float out_n[3]) {
    float nx = (float)bx * (2.0f / 255.0f) - 1.0f;
    float ny = (float)by * (2.0f / 255.0f) - 1.0f;
    float nz2 = 1.0f - nx * nx - ny * ny;
    out_n[0] = nx;
    out_n[1] = ny;
    out_n[2] = sqrtf(nz2 > 0.0001f ? nz2 : 0.0001f);
}

#ifdef ISLE_SCENE_IMPLEMENTATION

static uint8_t *isle_read_entire_file(const char *path, size_t *out_size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_size = (size_t)sz;
    return buf;
}

int isle_load_imsh(const char *path, isle_imsh_t *out) {
    memset(out, 0, sizeof(*out));
    size_t sz = 0;
    uint8_t *buf = isle_read_entire_file(path, &sz);
    if (!buf || sz < sizeof(isle_imsh_header_t)) { free(buf); return -1; }

    memcpy(&out->hdr, buf, sizeof(isle_imsh_header_t));
    if (out->hdr.magic != ISLE_MAGIC_IMSH || out->hdr.version != 1) { free(buf); return -2; }

    size_t off = sizeof(isle_imsh_header_t);
    size_t need = off
        + (size_t)out->hdr.material_count * 4
        + (size_t)out->hdr.section_count * sizeof(isle_imsh_section_t)
        + (size_t)out->hdr.vertex_count * sizeof(isle_imsh_vertex_t)
        + (size_t)out->hdr.index_count * 4;
    if (need > sz) { free(buf); return -3; }

    out->raw_buf = buf;
    out->default_mat_ids = (uint32_t *)(buf + off);
    off += (size_t)out->hdr.material_count * 4;
    out->sections = (isle_imsh_section_t *)(buf + off);
    off += (size_t)out->hdr.section_count * sizeof(isle_imsh_section_t);
    out->vertices = (isle_imsh_vertex_t *)(buf + off);
    off += (size_t)out->hdr.vertex_count * sizeof(isle_imsh_vertex_t);
    out->indices = (uint32_t *)(buf + off);
    return 0;
}

void isle_free_imsh(isle_imsh_t *mesh) {
    free(mesh->raw_buf);
    memset(mesh, 0, sizeof(*mesh));
}

int isle_load_itex(const char *path, isle_itex_t *out) {
    memset(out, 0, sizeof(*out));
    size_t sz = 0;
    uint8_t *buf = isle_read_entire_file(path, &sz);
    if (!buf || sz < sizeof(isle_itex_header_t)) { free(buf); return -1; }

    memcpy(&out->hdr, buf, sizeof(isle_itex_header_t));
    if (out->hdr.magic != ISLE_MAGIC_ITEX || out->hdr.version != 1) { free(buf); return -2; }
    size_t pixels = (size_t)out->hdr.width * (size_t)out->hdr.height * (size_t)out->hdr.channels;
    if (sizeof(isle_itex_header_t) + pixels > sz) { free(buf); return -3; }

    out->raw_buf = buf;
    out->rgba = buf + sizeof(isle_itex_header_t);
    return 0;
}

void isle_free_itex(isle_itex_t *tex) {
    free(tex->raw_buf);
    memset(tex, 0, sizeof(*tex));
}

int isle_load_iclm(const char *path, isle_iclm_t *out) {
    memset(out, 0, sizeof(*out));
    size_t sz = 0;
    uint8_t *buf = isle_read_entire_file(path, &sz);
    if (!buf || sz < 12) { free(buf); return -1; }

    uint32_t magic = 0, version = 0, count = 0;
    memcpy(&magic, buf + 0, 4);
    memcpy(&version, buf + 4, 4);
    memcpy(&count, buf + 8, 4);
    if (magic != ISLE_MAGIC_ICLM || version != 1) { free(buf); return -2; }

    isle_iclm_mesh_t *meshes = (isle_iclm_mesh_t *)calloc(count, sizeof(isle_iclm_mesh_t));
    if (!meshes && count > 0) { free(buf); return -3; }

    size_t off = 12;
    for (uint32_t i = 0; i < count; i++) {
        if (off + sizeof(isle_iclm_mesh_header_t) > sz) { free(meshes); free(buf); return -4; }
        memcpy(&meshes[i].hdr, buf + off, sizeof(isle_iclm_mesh_header_t));
        off += sizeof(isle_iclm_mesh_header_t);
        size_t vbytes = (size_t)meshes[i].hdr.vertex_count * 12;
        size_t ibytes = (size_t)meshes[i].hdr.triangle_count * 12;
        if (off + vbytes + ibytes > sz) { free(meshes); free(buf); return -5; }
        meshes[i].verts = (const float *)(buf + off);
        off += vbytes;
        meshes[i].indices = (const uint32_t *)(buf + off);
        off += ibytes;
    }

    out->mesh_count = count;
    out->meshes = meshes;
    out->raw_buf = buf;
    return 0;
}

void isle_free_iclm(isle_iclm_t *col) {
    free(col->meshes);
    free(col->raw_buf);
    memset(col, 0, sizeof(*col));
}

#endif /* ISLE_SCENE_IMPLEMENTATION */

#ifdef __cplusplus
}
#endif

#endif /* ISLE_SCENE_H */
