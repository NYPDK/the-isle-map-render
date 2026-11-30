/*
 * Single-header C99/C++11 reader for The Isle NavMesh (`INVM` v1).
 * Public domain (The Unlicense). Copy freely into any C, C++, Unreal, Unity, or Godot project.
 *
 * Little-endian host assumed (x86_64 / ARM64).
 */

#ifndef ISLE_NAVMESH_H
#define ISLE_NAVMESH_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INVM_MAGIC   0x4D564E49u /* "INVM" */
#define INVM_VERSION 1u

typedef enum InvmArea {
    INVM_AREA_UNWALKABLE    = 0,
    INVM_AREA_LAND          = 1,
    INVM_AREA_WATER_SHALLOW = 2,
    INVM_AREA_WATER_DEEP    = 3,
    INVM_AREA_OCEAN         = 4
} InvmArea;

typedef struct InvmHeader {
    uint32_t magic;
    uint32_t version;
    float    origin_x;
    float    origin_y;
    float    world_size_x;
    float    world_size_y;
    float    ocean_height;
    float    cell_size_cm;
    float    cell_height_cm;
    float    tile_world_size_cm;
    uint32_t tiles_x;
    uint32_t tiles_y;
    float    max_slope_deg;
    float    walkable_floor_z;
    float    agent_radius_cm;
    float    agent_height_cm;
    float    max_step_height_cm;
    uint32_t poly_count;
    uint32_t portal_count;
    uint32_t overview_w;
    uint32_t overview_h;
    uint32_t reserved;
} InvmHeader; /* 88 bytes */

typedef struct InvmTileIndex {
    uint32_t poly_start;
    uint32_t poly_count;
} InvmTileIndex; /* 8 bytes */

typedef struct InvmPoly {
    float    min_x;
    float    min_y;
    float    max_x;
    float    max_y;
    float    z_corners[4]; /* [0]=(min_x,min_y), [1]=(max_x,min_y), [2]=(max_x,max_y), [3]=(min_x,max_y) */
    float    z_min;
    float    z_max;
    uint32_t portal_start;
    uint16_t portal_count;
    uint8_t  area;
    uint8_t  pad;
} InvmPoly; /* 48 bytes */

typedef struct InvmPortal {
    uint32_t target_poly;
    float    ax, ay, az;
    float    bx, by, bz;
} InvmPortal; /* 28 bytes */

typedef struct InvmNavMesh {
    InvmHeader     header;
    InvmTileIndex *tiles;
    InvmPoly      *polys;
    InvmPortal    *portals;
    uint8_t       *overview_area;
} InvmNavMesh;

static inline float invm_sample_z(const InvmPoly *p, float x_cm, float y_cm) {
    float tx = (p->max_x > p->min_x) ? (x_cm - p->min_x) / (p->max_x - p->min_x) : 0.5f;
    float ty = (p->max_y > p->min_y) ? (y_cm - p->min_y) / (p->max_y - p->min_y) : 0.5f;
    if (tx < 0.0f) tx = 0.0f; else if (tx > 1.0f) tx = 1.0f;
    if (ty < 0.0f) ty = 0.0f; else if (ty > 1.0f) ty = 1.0f;
    float zt = p->z_corners[0] + (p->z_corners[1] - p->z_corners[0]) * tx;
    float zb = p->z_corners[3] + (p->z_corners[2] - p->z_corners[3]) * tx;
    return zt + (zb - zt) * ty;
}

static inline void invm_free(InvmNavMesh *nav) {
    if (!nav) return;
    free(nav->tiles);
    free(nav->polys);
    free(nav->portals);
    free(nav->overview_area);
    nav->tiles = NULL;
    nav->polys = NULL;
    nav->portals = NULL;
    nav->overview_area = NULL;
}

/* Returns 0 on success, non-zero on error. */
static inline int invm_load(const char *path, InvmNavMesh *out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    out->tiles = NULL;
    out->polys = NULL;
    out->portals = NULL;
    out->overview_area = NULL;

    if (fread(&out->header, sizeof(InvmHeader), 1, f) != 1 ||
        out->header.magic != INVM_MAGIC ||
        out->header.version != INVM_VERSION) {
        fclose(f);
        return -2;
    }

    size_t tile_n = (size_t)out->header.tiles_x * (size_t)out->header.tiles_y;
    size_t poly_n = (size_t)out->header.poly_count;
    size_t prt_n  = (size_t)out->header.portal_count;
    size_t ov_n   = (size_t)out->header.overview_w * (size_t)out->header.overview_h;

    out->tiles         = (InvmTileIndex *)malloc(tile_n * sizeof(InvmTileIndex));
    out->polys         = (InvmPoly *)malloc(poly_n * sizeof(InvmPoly));
    out->portals       = (InvmPortal *)malloc(prt_n * sizeof(InvmPortal));
    out->overview_area = (uint8_t *)malloc(ov_n);

    if (!out->tiles || !out->polys || !out->portals || !out->overview_area ||
        fread(out->tiles, sizeof(InvmTileIndex), tile_n, f) != tile_n ||
        fread(out->polys, sizeof(InvmPoly), poly_n, f) != poly_n ||
        fread(out->portals, sizeof(InvmPortal), prt_n, f) != prt_n ||
        fread(out->overview_area, 1, ov_n, f) != ov_n) {
        invm_free(out);
        fclose(f);
        return -3;
    }

    fclose(f);
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* ISLE_NAVMESH_H */
