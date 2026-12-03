#include "tile.h"

#include <stdio.h>

static const char *const pre_overhaul_codes[TILE_AIR + 1] = {
    "Wt", "Rs", "Qz", "Au", "Gs", "Lp", "Dm", "He", "Ed", "Ct",
    "Fe", "Em", "Cu", "Sn", "Mg",
    "WT", "RS", "QZ", "AU", "GS", "LP", "DM", "HE", "ED", "CT",
    "FE", "EM", "CU", "SN", "MG",
    "##", "[]", ".."
};

static const char *const pre_overhaul_names[TILE_AIR + 1] = {
    "Water cooler", "Redstone cooler", "Quartz cooler", "Gold cooler",
    "Glowstone cooler", "Lapis cooler", "Diamond cooler", "Helium cooler",
    "Enderium cooler", "Cryotheum cooler", "Iron cooler", "Emerald cooler",
    "Copper cooler", "Tin cooler", "Magnesium cooler",
    "Active water cooler", "Active redstone cooler", "Active quartz cooler",
    "Active gold cooler", "Active glowstone cooler", "Active lapis cooler",
    "Active diamond cooler", "Active helium cooler", "Active enderium cooler",
    "Active cryotheum cooler", "Active iron cooler", "Active emerald cooler",
    "Active copper cooler", "Active tin cooler", "Active magnesium cooler",
    "Fuel cell", "Moderator", "Air / empty"
};


static const unsigned char pre_overhaul_rgb[TILE_AIR + 1][3] = {
    {  30, 144, 255 },   // Wt
    { 255,   0,   0 },  // Rs
    { 211, 211, 211 },  // Qz
    { 255, 215,   0 },  // Au
    { 221, 204,   0 },  // Gs
    {   0,   0, 255 },  // Lp
    { 176, 224, 230 },  // Dm
    { 240, 128, 128 },  // He
    {   0, 128, 128 },  // Ed
    {   0, 191, 255 },  // Ct
    { 245, 222, 179 },  // Fe
    {   0, 128,   0 },  // Em
    { 165,  42,  42 },  // Cu
    { 176, 196, 222 },  // Sn
    { 255, 192, 203 },  // Mg


    {  30, 144, 255 },  // Wt
    { 255,   0,   0 },  // Rs
    { 211, 211, 211 },  // Qz
    { 255, 215,   0 },  // Au
    { 221, 204,   0 },  // Gs
    {   0,   0, 255 },  // Lp
    { 176, 224, 230 },  // Dm
    { 240, 128, 128 },  // He
    {   0, 128, 128 },  // Ed
    {   0, 191, 255 },  // Ct
    { 245, 222, 179 },  // Fe
    {   0, 128,   0 },  // Em
    { 165,  42,  42 },  // Cu
    { 176, 196, 222 },  // Sn
    { 255, 192, 203 },  // Mg


    { 128, 128, 128 },  // cell
    {  64,  64,  64 },  // mod
    { 255, 255, 255 }   // air
};


const char *pre_overhaul_tile_code(int tile) {
    return tile >= 0 && tile <= TILE_AIR ? pre_overhaul_codes[tile] : "??";
}

const char *pre_overhaul_tile_display_name(int tile) {
    return tile >= 0 && tile <= TILE_AIR ? pre_overhaul_names[tile] : "Unknown";
}

const unsigned char *pre_overhaul_tile_rgb(int tile) {
    static const unsigned char unknown[3] = {128, 128, 128};
    return tile >= 0 && tile <= TILE_AIR ? pre_overhaul_rgb[tile] : unknown;
}


const char *overhaul_tile_code(int tile) {
    static const char *const codes[OV_AIR + 1] = {
        "Wt", "Fe", "Rs", "Qz", "Ob", "Nr", "Gs", "Lp", "Au", "Pm",
        "Sm", "En", "Pr", "Dm", "Em", "Cu", "Sn", "Pb", "B ", "Li",
        "Mg", "Mn", "Al", "Ag", "Fl", "Vi", "Cb", "As", "N ", "He",
        "Ed", "Cr", "##", "==", "--", "=)", "-)", "<>", "><", "[]", ".."
    };
    return tile >= 0 && tile <= OV_AIR ? codes[tile] : "??";
}

const char *overhaul_tile_display_name(int tile) {
    static const char *const names[OV_AIR + 1] = {
        "Water", "Iron", "Redstone", "Quartz", "Obsidian", "Nether Bricks",
        "Glowstone", "Lapis", "Gold", "Prismarine", "Slime", "End Stone",
        "Purpur", "Diamond", "Emerald", "Copper", "Tin", "Lead", "Boron",
        "Lithium", "Magnesium", "Manganese", "Aluminum", "Silver", "Fluorite",
        "Villiaumite", "Carobbiite", "Arsenic", "Niobium", "Helium", "Enderium",
        "Cryotheum", "Graphite", "Beryllium", "Heavy Water", "Beryllium-Carbon",
        "Lead-Steel", "Boron-Silver", "Irradiator", "Conductor", "Air"
    };
    if (tile >= 0 && tile <= OV_AIR) return names[tile];
    if (tile >= OV_CELL_BASE && tile < TILE_STORAGE_COUNT) {
        static _Thread_local char cell_name[40];
        (void)snprintf(cell_name, sizeof(cell_name), "Fuel cell #%d",
            (tile - OV_CELL_BASE) / 4 + 1);
        return cell_name;
    }
    return "Unknown";
}

const unsigned char *overhaul_tile_rgb(int tile) {
    static const unsigned char colors[OV_AIR + 1][3] = {
        {  30, 144, 255 }, // Wt
        { 245, 222, 179 }, // Fe
        { 255,   0,   0 }, // Rs
        { 211, 211, 211 }, // Qz
        {  75,   0, 130 }, // Ob
        { 128,   0,   0 }, // Nr
        { 221, 204,   0 }, // Gs
        {   0,   0, 255 }, // Lp
        { 255, 215,   0 }, // Au
        { 102, 205, 170 }, // Pm
        { 144, 238, 144 }, // Sm
        { 236, 248, 180 }, // En
        { 186,  85, 211 }, // Pr
        { 176, 224, 230 }, // Dm
        {   0, 128,   0 }, // Em
        { 165,  42,  42 }, // Cu
        { 176, 196, 222 }, // Sn
        {  47,  79,  79 }, // Pb
        { 192, 192, 192 }, // B
        { 230, 230, 250 }, // Li
        { 255, 192, 203 }, // Mg
        { 170, 175, 204 }, // Mn
        { 212, 244, 233 }, // Al
        { 255, 228, 225 }, // Ag
        { 141, 174, 153 }, // Fl
        { 154, 113,  97 }, // Vi
        { 158, 166,  84 }, // Cb
        { 143, 146, 132 }, // As
        {  66, 166,  73 }, // N
        { 240, 128, 128 }, // He
        {   0, 128, 128 }, // Ed
        {   0, 191, 255 }, // Cr
        {  64,  64,  64 }, // ##: moderator — match pre-overhaul moderator
        {  64,  64,  64 }, // ==: moderator — match pre-overhaul moderator
        {  64,  64,  64 }, // --: moderator — match pre-overhaul moderator
        { 194, 153, 109 }, // =):
        { 144, 103,  59 }, // -):
        { 128, 128, 128 }, // <>:
        { 128, 128, 128 }, // ><:
        { 128, 128, 128 }, // []:
        { 255, 255, 255 }  // ..:
    };
    static const unsigned char other[3] = {128, 128, 128};
    return tile >= 0 && tile <= OV_AIR ? colors[tile] : other;
}

const char *overhaul_tile_name(int tile) {
    static const char *const names[OV_AIR + 1] = {
        "water", "iron", "redstone", "quartz", "obsidian", "nether_brick",
        "glowstone", "lapis", "gold", "prismarine", "sea_lantern", "end_stone",
        "purpur", "diamond", "emerald", "copper", "tin", "lead", "boron",
        "lithium", "magnesium", "manganese", "aluminum", "silver", "fluorite",
        "villiaumite", "cobalt", "arsenic", "niobium", "helium", "enderium",
        "chromium", "moderator_1", "moderator_2", "moderator_3", "reflector_1",
        "reflector_2", "shield", "irradiator", "conductor", "air"
    };
    if (tile >= 0 && tile <= OV_AIR) return names[tile];
    if (tile >= OV_CELL_BASE && tile < TILE_STORAGE_COUNT) {
        static _Thread_local char cell_name[40];
        (void)snprintf(cell_name, sizeof(cell_name), "fuel_%d_source_%d",
            (tile - OV_CELL_BASE) / 4, (tile - OV_CELL_BASE) % 4);
        return cell_name;
    }
    return "unknown";
}

const char *tile_name(int tile) {
    static const char *const base_names[15] = {
        "water", "redstone", "quartz", "gold", "glowstone", "lapis", "diamond", "helium", "enderium", "cryotheum", "iron", "emerald", "copper", "tin", "magnesium"
    };
    if (tile >= 0 && tile < 15) return base_names[tile];
    if (tile >= 15 && tile < 30) {
        static _Thread_local char active_name[32];
        (void)snprintf(active_name, sizeof(active_name), "active_%s", base_names[tile - 15]);
        return active_name;
    }
    if (tile == TILE_CELL) return "fuel_cell";
    if (tile == TILE_MODERATOR) return "moderator";
    if (tile == TILE_AIR) return "air";
    static const char *const overhaul_names[OV_AIR + 1] = {
        "water", "iron", "redstone", "quartz", "obsidian", "nether_brick",
        "glowstone", "lapis", "gold", "prismarine", "sea_lantern", "end_stone",
        "purpur", "diamond", "emerald", "copper", "tin", "lead", "boron",
        "lithium", "magnesium", "manganese", "aluminum", "silver", "fluorite",
        "villiaumite", "cobalt", "arsenic", "niobium", "helium", "enderium",
        "chromium", "moderator_1", "moderator_2", "moderator_3", "reflector_1",
        "reflector_2", "shield", "irradiator", "conductor", "air"
    };
    if (tile >= 0 && tile <= OV_AIR) return overhaul_names[tile];
    if (tile >= OV_CELL_BASE && tile < TILE_STORAGE_COUNT) {
        static _Thread_local char cell_name[32];
        (void)snprintf(cell_name, sizeof(cell_name), "fuel_%d_source_%d",
            (tile - OV_CELL_BASE) / 4, (tile - OV_CELL_BASE) % 4);
        return cell_name;
    }
    return "unknown";
}
