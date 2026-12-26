// Bastion chess engine - Syzygy tablebase probing (WDL + DTZ)
// Faithful C++ port of python-chess syzygy.py probing logic.
#include "syzygy.h"
#include "tbconst.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <cstdlib>

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#endif

namespace TB {
namespace {

constexpr int TBPIECES = 7;
// python-chess piece type (P=1..K=6) -> ours (PAWN=0..KING=5)
inline int pyToOur(int py) { return py - 1; }

inline uint16_t ru16(const uint8_t* d, int64_t o) {
    return uint16_t(d[o]) | (uint16_t(d[o + 1]) << 8);
}
inline uint32_t ru32(const uint8_t* d, int64_t o) {
    return uint32_t(d[o]) | (uint32_t(d[o + 1]) << 8) |
           (uint32_t(d[o + 2]) << 16) | (uint32_t(d[o + 3]) << 24);
}
inline uint32_t ru32be(const uint8_t* d, int64_t o) {
    return (uint32_t(d[o]) << 24) | (uint32_t(d[o + 1]) << 16) |
           (uint32_t(d[o + 2]) << 8) | uint32_t(d[o + 3]);
}
inline uint64_t ru64be(const uint8_t* d, int64_t o) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v = (v << 8) | d[o + i];
    return v;
}

uint64_t binom(uint64_t n, uint64_t k) {
    if (k > n) return 0;
    if (k > n - k) k = n - k;
    uint64_t r = 1;
    for (uint64_t i = 1; i <= k; i++) r = r * (n - k + i) / i;
    return r;
}

int64_t subfactor(int k, int64_t n) {   // python _subfactor(k, n)
    int64_t f = n, l = 1;
    for (int i = 1; i < k; i++) { f *= n - i; l *= i + 1; }
    return f / l;
}

// combinatorial tables (python-chess init loops)
int PAWNIDX[5][24];
int PFACTOR[5][4];
int MULTIDX[5][10];
int MFACTOR[5];

void initCombTables() {
    for (int i = 0; i < 5; i++) {
        int j = 0, s = 0;
        while (j < 6)  { PAWNIDX[i][j] = s; s += (i == 0) ? 1 : (int)binom(TBPTWIST[TBINVFLAP[j]], i); j++; }
        PFACTOR[i][0] = s;
        s = 0;
        while (j < 12) { PAWNIDX[i][j] = s; s += (i == 0) ? 1 : (int)binom(TBPTWIST[TBINVFLAP[j]], i); j++; }
        PFACTOR[i][1] = s;
        s = 0;
        while (j < 18) { PAWNIDX[i][j] = s; s += (i == 0) ? 1 : (int)binom(TBPTWIST[TBINVFLAP[j]], i); j++; }
        PFACTOR[i][2] = s;
        s = 0;
        while (j < 24) { PAWNIDX[i][j] = s; s += (i == 0) ? 1 : (int)binom(TBPTWIST[TBINVFLAP[j]], i); j++; }
        PFACTOR[i][3] = s;

        s = 0;
        for (j = 0; j < 10; j++) { MULTIDX[i][j] = s; s += (i == 0) ? 1 : (int)binom(TBMTWIST[TBINVTRIANGLE[j]], i); }
        MFACTOR[i] = s;
    }
}

// ---------------------------------------------------------------------------
// tablename helpers
// ---------------------------------------------------------------------------
const char* PCHR = "KQRBNP";
int pchrIdx(char c) {
    const char* p = strchr(PCHR, c);
    return p ? int(p - PCHR) : 99;
}

std::string normalizeTablename(const std::string& name, bool mirror = false) {
    size_t v = name.find('v');
    std::string w = name.substr(0, v), b = name.substr(v + 1);
    auto byPchr = [](char a, char c) { return pchrIdx(a) < pchrIdx(c); };
    std::stable_sort(w.begin(), w.end(), byPchr);
    std::stable_sort(b.begin(), b.end(), byPchr);
    bool less;
    if (w.size() != b.size()) less = w.size() < b.size();
    else {
        less = false;
        for (size_t i = 0; i < w.size(); i++) {
            if (pchrIdx(b[i]) != pchrIdx(w[i])) { less = pchrIdx(b[i]) < pchrIdx(w[i]); break; }
        }
    }
    if (mirror ^ less) return b + "v" + w;
    return w + "v" + b;
}

bool isTablename(const std::string& name) {
    size_t v = name.find('v');
    if (v == std::string::npos || v == 0 || v + 1 >= name.size()) return false;
    if (name.find('v', v + 1) != std::string::npos) return false;
    for (size_t i = 0; i < name.size(); i++)
        if (i != v && !strchr(PCHR, name[i])) return false;
    return true;
}

// calc_key: white material first, 'v', black; letters K,Q,R,B,N,P
std::string calcKey(const Position& pos) {
    static const int order[6] = {KING, QUEEN, ROOK, BISHOP, KNIGHT, PAWN};
    static const char letters[6] = {'K', 'Q', 'R', 'B', 'N', 'P'};
    std::string s;
    for (int c = 0; c < 2; c++) {
        for (int oi = 0; oi < 6; oi++) {
            int n = popcount(pos.bb(c, order[oi]));
            s.append(n, letters[oi]);
        }
        if (c == 0) s += 'v';
    }
    return s;
}

// _recalc_key from a file's parsed piece-code list
std::string recalcKey(const std::vector<int>& pieces, bool mirror) {
    int w = mirror ? 8 : 0, b = mirror ? 0 : 8;
    auto count = [&](int code) {
        int n = 0;
        for (int pc : pieces) if (pc == code) n++;
        return n;
    };
    static const int ptypes[6] = {6, 5, 4, 3, 2, 1};
    static const char letters[6] = {'K', 'Q', 'R', 'B', 'N', 'P'};
    std::string s;
    for (int i = 0; i < 6; i++) s.append(count(ptypes[i] ^ w), letters[i]);
    s += 'v';
    for (int i = 0; i < 6; i++) s.append(count(ptypes[i] ^ b), letters[i]);
    return s;
}

// ---------------------------------------------------------------------------
// file structures
// ---------------------------------------------------------------------------
struct PairsData {
    bool valid = false;
    int64_t indextable = 0, sizetable = 0, data = 0, offset = 0;
    int blocksize = 0, idxbits = 0, min_len = 0;
    int sympat = 0;
    int flags = 0;
    int64_t next = 0;
    std::vector<int> symlen;
    std::vector<uint64_t> base;
};

// One side-encoding of a table (WDL keeps two per pawn file / two pawnless;
// DTZ keeps one).
struct Enc {
    int64_t factor[TBPIECES] = {};
    int pieces[TBPIECES] = {};
    int norm[TBPIECES] = {};
    PairsData pre;      // valid once assigned
};

struct SyzygyTable {
    std::string path;
    std::string name;
    std::string key, mirroredKey;
    bool symmetric = false;
    bool isDtz = false;
    int num = 0;
    bool hasPawns = false;
    int pawns[2] = {0, 0};
    int encType = 0;

    std::vector<uint8_t> buf;
    bool loaded = false, initialized = false, bad = false;

    // pawnless encodings
    Enc enc[2];          // WDL: [0],[1]; DTZ uses enc[0] only
    // pawn files: 4 file groups x 2 encodings (WDL); DTZ uses filesD
    Enc files[4][2];

    // WDL sizes
    int64_t tbSize[8] = {};
    int64_t sizeW[24] = {};
    // DTZ sizes
    int64_t tbSizeD[12] = {};
    int64_t sizeD[36] = {};
    int64_t mapIdx[4][4] = {};
    int64_t pMap = 0;
    int flagsPawnless = 0;
    int flagsFile[4] = {};

    const uint8_t* d() const { return buf.data(); }

    bool loadFile();
    void init();
    void initWdl();
    void initDtz();

    void setNormPiece(int* norm, const int* pieces) const;
    void setNormPawn(int* norm, const int* pieces) const;
    int64_t calcFactorsPiece(int64_t* factor, int order, int* norm) const;
    int64_t calcFactorsPawn(int64_t* factor, int order, int order2, int* norm, int f) const;
    void calcSymlen(PairsData& pd, int s, std::vector<int>& tmp) const;
    PairsData setupPairs(int64_t dataPtr, int64_t tbSize, int sizeIdx);
    void setupPiecesPieceWdl(int64_t pData);
    void setupPiecesPawnWdl(int64_t pData, int pTbSize, int f);
    void setupPiecesPieceDtz(int64_t pData, int pTbSize);
    void setupPiecesPawnDtz(int64_t pData, int pTbSize, int f);

    int pawnFileOf(const int* pos) const;
    int64_t encodePiece(const int* norm, int* pos, const int64_t* factor) const;
    int64_t encodePawn(const int* norm, int* pos, const int64_t* factor) const;
    int decompressPairs(const PairsData& pd, int64_t idx) const;

    int probeWdlTable(const Position& pos);                          // returns wdl -2..2
    std::pair<int, int> probeDtzTable(const Position& pos, int wdl); // (dtz, success)
};

// ---------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------
std::string gPath;
bool gScanned = false;
int gMaxPieces = 0;
std::unordered_map<std::string, std::shared_ptr<SyzygyTable>> gWdl, gDtz;
std::mutex gMutex;
std::mutex gProbeMutex;
bool gCombInit = false;
long long gProbeBudget = 0;   // recursion safety budget

std::string joinPath(const std::string& dir, const std::string& fn) {
    if (dir.empty()) return fn;
    char last = dir.back();
    return dir + (last == '/' || last == '\\' ? "" : "/") + fn;
}

std::shared_ptr<SyzygyTable> makeTable(const std::string& normName, const std::string& path, bool isDtz) {
    auto t = std::make_shared<SyzygyTable>();
    t->name = normName;
    t->path = path;
    t->isDtz = isDtz;
    t->num = (int)normName.size() - 1;
    t->hasPawns = normName.find('P') != std::string::npos;
    size_t v = normName.find('v');
    if (t->hasPawns) {
        int wp = 0, bp = 0;
        for (size_t i = 0; i < v; i++) if (normName[i] == 'P') wp++;
        for (size_t i = v + 1; i < normName.size(); i++) if (normName[i] == 'P') bp++;
        t->pawns[0] = wp; t->pawns[1] = bp;
        if (bp > 0 && (wp == 0 || bp < wp)) std::swap(t->pawns[0], t->pawns[1]);
    } else {
        std::string w = normName.substr(0, v), b = normName.substr(v + 1);
        auto cnt = [](const std::string& s, char c) { return (int)std::count(s.begin(), s.end(), c); };
        int j = 0;
        for (char pc : std::string("KQRBNP")) {
            if (cnt(b, pc) == 1) j++;
            if (cnt(w, pc) == 1) j++;
        }
        if (j >= 3) t->encType = 0;
        else if (j == 2) t->encType = 2;
        else {
            j = 16;
            for (int r = 0; r < 16; r++)
                for (char pc : std::string("KQRBNP")) {
                    int cb = cnt(b, pc), cw = cnt(w, pc);
                    if (cb > 1 && cb < j) j = cb;
                    if (cw > 1 && cw < j) j = cw;
                    t->encType = 1 + j;
                }
        }
    }
    std::string base = normName.substr(0, normName.find('.'));
    t->key = normName;
    t->mirroredKey = normalizeTablename(base, true);
    t->symmetric = (t->key == t->mirroredKey);
    return t;
}

void scanDir(const std::string& dir) {
    // caller holds gMutex
    if (!gCombInit) { initCombTables(); gCombInit = true; }
    gWdl.clear(); gDtz.clear();
    gMaxPieces = 0;
    std::vector<std::string> fns;
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA((dir + "\\*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do { if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) fns.push_back(fd.cFileName); }
        while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    if (DIR* d = opendir(dir.c_str())) {
        while (dirent* e = readdir(d)) fns.push_back(e->d_name);
        closedir(d);
    }
#endif
    for (auto& fn : fns) {
        size_t dot = fn.rfind('.');
        if (dot == std::string::npos) continue;
        std::string ext = fn.substr(dot + 1), base = fn.substr(0, dot);
        if (!isTablename(base)) continue;
        bool isW = ext == "rtbw", isD = ext == "rtbz";
        if (!isW && !isD) continue;
        std::string norm = normalizeTablename(base);
        int pieces = (int)norm.size() - 1;
        if (pieces > TBPIECES) continue;
        auto t = makeTable(norm, joinPath(dir, fn), isD);
        auto& map = isW ? gWdl : gDtz;
        map[norm] = t;
        map[normalizeTablename(base, true)] = t;
        gMaxPieces = std::max(gMaxPieces, pieces);
    }
    gScanned = true;
}

SyzygyTable* findTable(bool dtz, const std::string& key) {
    auto& map = dtz ? gDtz : gWdl;
    auto it = map.find(key);
    return it == map.end() ? nullptr : it->second.get();
}

// ---------------------------------------------------------------------------
// SyzygyTable: file loading and header parsing
// ---------------------------------------------------------------------------

bool SyzygyTable::loadFile() {
    if (loaded) return !bad;
    loaded = true;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { bad = true; return false; }
    std::streamsize n = f.tellg();
    f.seekg(0);
    buf.resize((size_t)n);
    if (n <= 0 || !f.read((char*)buf.data(), n)) { bad = true; return false; }
    if (n % 64 != 16) { bad = true; return false; }
    static const uint8_t TBW_MAGIC[4] = {0x71, 0xe8, 0x23, 0x5d};
    static const uint8_t TBZ_MAGIC[4] = {0xd7, 0x66, 0x0c, 0xa5};
    const uint8_t* m = isDtz ? TBZ_MAGIC : TBW_MAGIC;
    if (std::memcmp(buf.data(), m, 4) != 0) { bad = true; return false; }
    return true;
}

void SyzygyTable::init() {
    if (initialized || bad) return;
    if (!loadFile()) return;
    if (isDtz) initDtz(); else initWdl();
    initialized = true;
}

void SyzygyTable::setNormPiece(int* norm, const int* pieces) const {
    if (encType == 0) norm[0] = 3;
    else if (encType == 2) norm[0] = 2;
    else norm[0] = encType - 1;
    int i = norm[0];
    while (i < num) {
        int j = i;
        while (j < num && pieces[j] == pieces[i]) { norm[i]++; j++; }
        i += norm[i];
    }
}

void SyzygyTable::setNormPawn(int* norm, const int* pieces) const {
    norm[0] = pawns[0];
    if (pawns[1]) norm[pawns[0]] = pawns[1];
    int i = pawns[0] + pawns[1];
    while (i < num) {
        int j = i;
        while (j < num && pieces[j] == pieces[i]) { norm[i]++; j++; }
        i += norm[i];
    }
}

int64_t SyzygyTable::calcFactorsPiece(int64_t* factor, int order, int* norm) const {
    static const int64_t PIVFAC[3] = {31332, 28056, 462};  // connected_kings=false
    int64_t n = 64 - norm[0];
    int64_t f = 1;
    int i = norm[0], k = 0;
    while (i < num || k == order) {
        if (k == order) {
            factor[0] = f;
            if (encType < 4) f *= PIVFAC[encType];
            else f *= MFACTOR[encType - 2];
        } else {
            factor[i] = f;
            f *= subfactor(norm[i], n);
            n -= norm[i];
            i += norm[i];
        }
        k++;
    }
    return f;
}

int64_t SyzygyTable::calcFactorsPawn(int64_t* factor, int order, int order2, int* norm, int f) const {
    int i = norm[0];
    if (order2 < 0x0F) i += norm[i];
    int64_t n = 64 - i;
    int64_t fac = 1;
    int k = 0;
    while (i < num || k == order || k == order2) {
        if (k == order) {
            factor[0] = fac;
            fac *= PFACTOR[norm[0] - 1][f];
        } else if (k == order2) {
            factor[norm[0]] = fac;
            fac *= subfactor(norm[norm[0]], 48 - norm[0]);
        } else {
            factor[i] = fac;
            fac *= subfactor(norm[i], n);
            n -= norm[i];
            i += norm[i];
        }
        k++;
    }
    return fac;
}

void SyzygyTable::calcSymlen(PairsData& pd, int s, std::vector<int>& tmp) const {
    int64_t w = pd.sympat + 3 * s;
    int s2 = (d()[w + 2] << 4) | (d()[w + 1] >> 4);
    if (s2 == 0x0FFF) {
        pd.symlen[s] = 0;
    } else {
        int s1 = ((d()[w + 1] & 0xF) << 8) | d()[w];
        if (!tmp[s1]) calcSymlen(pd, s1, tmp);
        if (!tmp[s2]) calcSymlen(pd, s2, tmp);
        pd.symlen[s] = pd.symlen[s1] + pd.symlen[s2] + 1;
    }
    tmp[s] = 1;
}

PairsData SyzygyTable::setupPairs(int64_t dataPtr, int64_t tbSize, int sizeIdx) {
    PairsData pd;
    const uint8_t* db = d();
    pd.flags = db[dataPtr];
    if (pd.flags & 0x80) {
        pd.idxbits = 0;
        pd.min_len = isDtz ? 0 : db[dataPtr + 1];   // chess: captures_compulsory=false
        pd.next = dataPtr + 2;
        if (isDtz) { sizeD[sizeIdx] = sizeD[sizeIdx + 1] = sizeD[sizeIdx + 2] = 0; }
        else       { sizeW[sizeIdx] = sizeW[sizeIdx + 1] = sizeW[sizeIdx + 2] = 0; }
        pd.valid = true;
        return pd;
    }
    pd.blocksize = db[dataPtr + 1];
    pd.idxbits = db[dataPtr + 2];
    int64_t realNumBlocks = ru32(db, dataPtr + 4);
    int64_t numBlocks = realNumBlocks + db[dataPtr + 3];
    int maxLen = db[dataPtr + 8];
    int minLen = db[dataPtr + 9];
    int h = maxLen - minLen + 1;
    int numSyms = ru16(db, dataPtr + 10 + 2 * h);

    pd.offset = dataPtr + 10;
    pd.symlen.assign(h * 8 + numSyms, 0);
    pd.sympat = (int)(dataPtr + 12 + 2 * h);
    pd.min_len = minLen;
    pd.next = dataPtr + 12 + 2 * h + 3 * numSyms + (numSyms & 1);

    int64_t numIndices = (tbSize + (1LL << pd.idxbits) - 1) >> pd.idxbits;
    if (isDtz) {
        sizeD[sizeIdx + 0] = 6 * numIndices;
        sizeD[sizeIdx + 1] = 2 * numBlocks;
        sizeD[sizeIdx + 2] = (1LL << pd.blocksize) * realNumBlocks;
    } else {
        sizeW[sizeIdx + 0] = 6 * numIndices;
        sizeW[sizeIdx + 1] = 2 * numBlocks;
        sizeW[sizeIdx + 2] = (1LL << pd.blocksize) * realNumBlocks;
    }

    std::vector<int> tmp(numSyms, 0);
    for (int i = 0; i < numSyms; i++)
        if (!tmp[i]) calcSymlen(pd, i, tmp);

    pd.base.assign(h, 0);
    pd.base[h - 1] = 0;
    for (int i = h - 2; i >= 0; i--)
        pd.base[i] = (pd.base[i + 1] + ru16(db, pd.offset + i * 2) - ru16(db, pd.offset + i * 2 + 2)) / 2;
    for (int i = 0; i < h; i++) pd.base[i] <<= 64 - (minLen + i);

    pd.offset -= 2 * pd.min_len;
    pd.valid = true;
    return pd;
}

void SyzygyTable::setupPiecesPieceWdl(int64_t pData) {
    const uint8_t* db = d();
    for (int i = 0; i < num; i++) {
        enc[0].pieces[i] = db[pData + i + 1] & 0x0F;
        enc[1].pieces[i] = db[pData + i + 1] >> 4;
    }
    int order0 = db[pData] & 0x0F, order1 = db[pData] >> 4;
    setNormPiece(enc[0].norm, enc[0].pieces);
    tbSize[0] = calcFactorsPiece(enc[0].factor, order0, enc[0].norm);
    setNormPiece(enc[1].norm, enc[1].pieces);
    tbSize[1] = calcFactorsPiece(enc[1].factor, order1, enc[1].norm);
}

void SyzygyTable::setupPiecesPawnWdl(int64_t pData, int pTbSize, int f) {
    const uint8_t* db = d();
    int j = 1 + (pawns[1] > 0 ? 1 : 0);
    int order = db[pData] & 0x0F;
    int order2 = pawns[1] ? (db[pData + 1] & 0x0F) : 0x0F;
    for (int i = 0; i < num; i++) files[f][0].pieces[i] = db[pData + i + j] & 0x0F;
    setNormPawn(files[f][0].norm, files[f][0].pieces);
    tbSize[2 * f] = calcFactorsPawn(files[f][0].factor, order, order2, files[f][0].norm, f);

    order = db[pData] >> 4;
    order2 = pawns[1] ? (db[pData + 1] >> 4) : 0x0F;
    for (int i = 0; i < num; i++) files[f][1].pieces[i] = db[pData + i + j] >> 4;
    setNormPawn(files[f][1].norm, files[f][1].pieces);
    tbSize[2 * f + 1] = calcFactorsPawn(files[f][1].factor, order, order2, files[f][1].norm, f);
}

void SyzygyTable::setupPiecesPieceDtz(int64_t pData, int pTbSize) {
    const uint8_t* db = d();
    for (int i = 0; i < num; i++) enc[0].pieces[i] = db[pData + i + 1] & 0x0F;
    int order = db[pData] & 0x0F;
    setNormPiece(enc[0].norm, enc[0].pieces);
    tbSizeD[pTbSize] = calcFactorsPiece(enc[0].factor, order, enc[0].norm);
}

void SyzygyTable::setupPiecesPawnDtz(int64_t pData, int pTbSize, int f) {
    const uint8_t* db = d();
    int j = 1 + (pawns[1] > 0 ? 1 : 0);
    int order = db[pData] & 0x0F;
    int order2 = pawns[1] ? (db[pData + 1] & 0x0F) : 0x0F;
    for (int i = 0; i < num; i++) files[f][0].pieces[i] = db[pData + i + j] & 0x0F;
    setNormPawn(files[f][0].norm, files[f][0].pieces);
    tbSizeD[pTbSize] = calcFactorsPawn(files[f][0].factor, order, order2, files[f][0].norm, f);
}

// ---------------------------------------------------------------------------
// index encoding helpers
// ---------------------------------------------------------------------------
static int offdiag(int sq) { return rankOf(sq) - fileOf(sq); }
static int flipdiag(int sq) { return ((sq >> 3) | (sq << 3)) & 63; }
static bool test45(int sq) {
    return sq == 32 || sq == 40 || sq == 48 || sq == 33 || sq == 41 || sq == 34; // a5,a6,a7,b5,b6,c5
}

int SyzygyTable::pawnFileOf(const int* pos) const {
    int p[TBPIECES];
    for (int i = 0; i < num; i++) p[i] = pos[i];
    for (int i = 1; i < pawns[0]; i++)
        if (TBFLAP[p[0]] > TBFLAP[p[i]]) { int t = p[0]; p[0] = p[i]; p[i] = t; }
    return TBFILE_TO_FILE[p[0] & 0x07];
}

int64_t SyzygyTable::encodePiece(const int* normIn, int* posIn, const int64_t* factor) const {
    int norm[TBPIECES], pos[TBPIECES];
    for (int i = 0; i < TBPIECES; i++) { norm[i] = normIn[i]; pos[i] = posIn[i]; }
    int n = num;

    if (encType < 3) {
        if (pos[0] & 0x04) for (int i = 0; i < n; i++) pos[i] ^= 0x07;
        if (pos[0] & 0x20) for (int i = 0; i < n; i++) pos[i] ^= 0x38;
        int i = 0;
        for (i = 0; i < n; i++) if (offdiag(pos[i])) break;
        if (i < (encType == 0 ? 3 : 2) && offdiag(pos[i]) > 0)
            for (int j = 0; j < n; j++) pos[j] = flipdiag(pos[j]);
    }

    int64_t idx = 0;
    int i = 0;
    if (encType == 0) {
        int ii = int(pos[1] > pos[0]);
        int jj = int(pos[2] > pos[0]) + int(pos[2] > pos[1]);
        if (offdiag(pos[0]))
            idx = (int64_t)TBTRIANGLE[pos[0]] * 63 * 62 + (pos[1] - ii) * 62 + (pos[2] - jj);
        else if (offdiag(pos[1]))
            idx = 6LL * 63 * 62 + TBDIAG[pos[0]] * 28 * 62 + TBLOWER[pos[1]] * 62 + pos[2] - jj;
        else if (offdiag(pos[2]))
            idx = 6LL * 63 * 62 + 4 * 28 * 62 + TBDIAG[pos[0]] * 7 * 28 + (TBDIAG[pos[1]] - ii) * 28 + TBLOWER[pos[2]];
        else
            idx = 6LL * 63 * 62 + 4 * 28 * 62 + 4 * 7 * 28 + (TBDIAG[pos[0]] * 7 * 6) + (TBDIAG[pos[1]] - ii) * 6 + (TBDIAG[pos[2]] - jj);
        i = 3;
    } else if (encType == 2) {
        idx = TBKK_IDX[TBTRIANGLE[pos[0]]][pos[1]];
        i = 2;
    } else if (encType == 3) {
        if (TBTRIANGLE[pos[0]] > TBTRIANGLE[pos[1]]) { int t = pos[0]; pos[0] = pos[1]; pos[1] = t; }
        if (pos[0] & 0x04) for (int j = 0; j < n; j++) pos[j] ^= 0x07;
        if (pos[0] & 0x20) for (int j = 0; j < n; j++) pos[j] ^= 0x38;
        if (offdiag(pos[0]) > 0 || (offdiag(pos[0]) == 0 && offdiag(pos[1]) > 0))
            for (int j = 0; j < n; j++) pos[j] = flipdiag(pos[j]);
        if (test45(pos[1]) && TBTRIANGLE[pos[0]] == TBTRIANGLE[pos[1]]) {
            int t = pos[0]; pos[0] = pos[1]; pos[1] = t;
            for (int j = 0; j < n; j++) pos[j] = flipdiag(pos[j] ^ 0x38);
        }
        idx = TBPP_IDX[TBTRIANGLE[pos[0]]][pos[1]];
        i = 2;
    } else {
        for (int a = 1; a < norm[0]; a++)
            if (TBTRIANGLE[pos[0]] > TBTRIANGLE[pos[a]]) { int t = pos[0]; pos[0] = pos[a]; pos[a] = t; }
        if (pos[0] & 0x04) for (int j = 0; j < n; j++) pos[j] ^= 0x07;
        if (pos[0] & 0x20) for (int j = 0; j < n; j++) pos[j] ^= 0x38;
        if (offdiag(pos[0]) > 0) for (int j = 0; j < n; j++) pos[j] = flipdiag(pos[j]);
        for (int a = 1; a < norm[0]; a++)
            for (int b = a + 1; b < norm[0]; b++)
                if (TBMTWIST[pos[a]] > TBMTWIST[pos[b]]) { int t = pos[a]; pos[a] = pos[b]; pos[b] = t; }
        idx = MULTIDX[norm[0] - 1][TBTRIANGLE[pos[0]]];
        i = 1;
        while (i < norm[0]) { idx += (int64_t)binom(TBMTWIST[pos[i]], i); i++; }
    }

    idx *= factor[0];

    while (i < n) {
        int t = norm[i];
        for (int j = i; j < i + t; j++)
            for (int k = j + 1; k < i + t; k++)
                if (pos[j] > pos[k]) { int tmp = pos[j]; pos[j] = pos[k]; pos[k] = tmp; }
        int64_t s = 0;
        for (int m = i; m < i + t; m++) {
            int p = pos[m], j = 0;
            for (int l = 0; l < i; l++) j += int(p > pos[l]);
            s += (int64_t)binom(p - j, m - i + 1);
        }
        idx += s * factor[i];
        i += t;
    }
    return idx;
}

int64_t SyzygyTable::encodePawn(const int* normIn, int* posIn, const int64_t* factor) const {
    int norm[TBPIECES], pos[TBPIECES];
    for (int i = 0; i < TBPIECES; i++) { norm[i] = normIn[i]; pos[i] = posIn[i]; }
    int n = num;

    if (pos[0] & 0x04) for (int i = 0; i < n; i++) pos[i] ^= 0x07;
    for (int i = 1; i < pawns[0]; i++)
        for (int j = i + 1; j < pawns[0]; j++)
            if (TBPTWIST[pos[i]] < TBPTWIST[pos[j]]) { int t = pos[i]; pos[i] = pos[j]; pos[j] = t; }

    int t = pawns[0] - 1;
    int64_t idx = PAWNIDX[t][TBFLAP[pos[0]]];
    for (int i = t; i > 0; i--) idx += (int64_t)binom(TBPTWIST[pos[i]], t - i + 1);
    idx *= factor[0];

    int i = pawns[0];
    t = i + pawns[1];
    if (t > i) {
        for (int j = i; j < t; j++)
            for (int k = j + 1; k < t; k++)
                if (pos[j] > pos[k]) { int tmp = pos[j]; pos[j] = pos[k]; pos[k] = tmp; }
        int64_t s = 0;
        for (int m = i; m < t; m++) {
            int p = pos[m], j = 0;
            for (int k = 0; k < i; k++) j += int(p > pos[k]);
            s += (int64_t)binom(p - j - 8, m - i + 1);
        }
        idx += s * factor[i];
        i = t;
    }

    while (i < n) {
        t = norm[i];
        for (int j = i; j < i + t; j++)
            for (int k = j + 1; k < i + t; k++)
                if (pos[j] > pos[k]) { int tmp = pos[j]; pos[j] = pos[k]; pos[k] = tmp; }
        int64_t s = 0;
        for (int m = i; m < i + t; m++) {
            int p = pos[m], j = 0;
            for (int k = 0; k < i; k++) j += int(p > pos[k]);
            s += (int64_t)binom(p - j, m - i + 1);
        }
        idx += s * factor[i];
        i += t;
    }
    return idx;
}

int SyzygyTable::decompressPairs(const PairsData& pd, int64_t idx) const {
    if (!pd.idxbits) return pd.min_len;
    const uint8_t* db = d();
    int64_t mainidx = idx >> pd.idxbits;
    int64_t litidx = (idx & ((1LL << pd.idxbits) - 1)) - (1LL << (pd.idxbits - 1));
    int64_t block = ru32(db, pd.indextable + 6 * mainidx);
    int64_t idxOffset = ru16(db, pd.indextable + 6 * mainidx + 4);
    litidx += idxOffset;

    if (litidx < 0) {
        while (litidx < 0) {
            block--;
            litidx += ru16(db, pd.sizetable + 2 * block) + 1;
        }
    } else {
        while (litidx > ru16(db, pd.sizetable + 2 * block)) {
            litidx -= ru16(db, pd.sizetable + 2 * block) + 1;
            block++;
        }
    }

    int64_t ptr = pd.data + (block << pd.blocksize);
    int m = pd.min_len;
    int baseIdx = -m;
    int symlenIdx = 0;
    uint64_t code = ru64be(db, ptr);
    ptr += 8;
    int bitcnt = 0;
    int sym;
    while (true) {
        int l = m;
        while (code < pd.base[baseIdx + l]) l++;
        sym = ru16(db, pd.offset + l * 2) + int((code - pd.base[baseIdx + l]) >> (64 - l));
        if (litidx < pd.symlen[symlenIdx + sym] + 1) break;
        litidx -= pd.symlen[symlenIdx + sym] + 1;
        code <<= l;
        bitcnt += l;
        if (bitcnt >= 32) {
            bitcnt -= 32;
            code |= (uint64_t)ru32be(db, ptr) << bitcnt;
            ptr += 4;
        }
        code &= 0xFFFFFFFFFFFFFFFFULL;
    }

    int64_t sympat = pd.sympat;
    while (pd.symlen[symlenIdx + sym]) {
        int64_t w = sympat + 3 * sym;
        int s1 = ((db[w + 1] & 0xF) << 8) | db[w];
        if (litidx < pd.symlen[symlenIdx + s1] + 1) {
            sym = s1;
        } else {
            litidx -= pd.symlen[symlenIdx + s1] + 1;
            sym = (db[w + 2] << 4) | (db[w + 1] >> 4);
        }
    }

    int64_t w = sympat + 3 * sym;
    if (isDtz) return ((db[w + 1] & 0x0F) << 8) | db[w];
    return db[w];
}

// ---------------------------------------------------------------------------
// init: header parsing
// ---------------------------------------------------------------------------

void SyzygyTable::initWdl() {
    const uint8_t* db = d();
    int split = db[4] & 0x01;
    int nFiles = (db[4] & 0x02) ? 4 : 1;
    int64_t pData = 5;

    if (!hasPawns) {
        setupPiecesPieceWdl(pData);
        pData += num + 1;
        pData += pData & 0x01;

        enc[0].pre = setupPairs(pData, tbSize[0], 0); pData = enc[0].pre.next;
        if (split) { enc[1].pre = setupPairs(pData, tbSize[1], 3); pData = enc[1].pre.next; }

        enc[0].pre.indextable = pData; pData += sizeW[0];
        if (split) { enc[1].pre.indextable = pData; pData += sizeW[3]; }
        enc[0].pre.sizetable = pData; pData += sizeW[1];
        if (split) { enc[1].pre.sizetable = pData; pData += sizeW[4]; }
        pData = (pData + 0x3F) & ~0x3FLL;
        enc[0].pre.data = pData; pData += sizeW[2];
        if (split) {
            pData = (pData + 0x3F) & ~0x3FLL;
            enc[1].pre.data = pData;
        }

        std::vector<int> pc;
        for (int i = 0; i < num; i++) pc.push_back(enc[0].pieces[i]);
        key = recalcKey(pc, false);
        mirroredKey = recalcKey(pc, true);
    } else {
        int s = 1 + (pawns[1] > 0 ? 1 : 0);
        for (int f = 0; f < 4; f++) {
            setupPiecesPawnWdl(pData, 2 * f, f);
            pData += num + s;
        }
        pData += pData & 0x01;

        for (int f = 0; f < nFiles; f++) {
            files[f][0].pre = setupPairs(pData, tbSize[2 * f], 6 * f); pData = files[f][0].pre.next;
            if (split) { files[f][1].pre = setupPairs(pData, tbSize[2 * f + 1], 6 * f + 3); pData = files[f][1].pre.next; }
        }
        for (int f = 0; f < nFiles; f++) {
            files[f][0].pre.indextable = pData; pData += sizeW[6 * f];
            if (split) { files[f][1].pre.indextable = pData; pData += sizeW[6 * f + 3]; }
        }
        for (int f = 0; f < nFiles; f++) {
            files[f][0].pre.sizetable = pData; pData += sizeW[6 * f + 1];
            if (split) { files[f][1].pre.sizetable = pData; pData += sizeW[6 * f + 4]; }
        }
        for (int f = 0; f < nFiles; f++) {
            pData = (pData + 0x3F) & ~0x3FLL;
            files[f][0].pre.data = pData; pData += sizeW[6 * f + 2];
            if (split) {
                pData = (pData + 0x3F) & ~0x3FLL;
                files[f][1].pre.data = pData; pData += sizeW[6 * f + 5];
            }
        }
    }
}

void SyzygyTable::initDtz() {
    const uint8_t* db = d();
    int nFiles = (db[4] & 0x02) ? 4 : 1;
    int64_t pData = 5;

    if (!hasPawns) {
        for (int i = 0; i < 4; i++) mapIdx[0][i] = 0;
        setupPiecesPieceDtz(pData, 0);
        pData += num + 1;
        pData += pData & 0x01;

        enc[0].pre = setupPairs(pData, tbSizeD[0], 0); pData = enc[0].pre.next;
        flagsPawnless = enc[0].pre.flags;
        pMap = pData;
        if (flagsPawnless & 2) {
            if (!(flagsPawnless & 16)) {
                for (int i = 0; i < 4; i++) {
                    mapIdx[0][i] = pData + 1 - pMap;
                    pData += 1 + db[pData];
                }
            } else {
                for (int i = 0; i < 4; i++) {
                    mapIdx[0][i] = (pData + 2 - pMap) / 2;
                    pData += 2 + 2 * ru16(db, pData);
                }
            }
        }
        pData += pData & 0x01;

        enc[0].pre.indextable = pData; pData += sizeD[0];
        enc[0].pre.sizetable = pData; pData += sizeD[1];
        pData = (pData + 0x3F) & ~0x3FLL;
        enc[0].pre.data = pData;

        std::vector<int> pc;
        for (int i = 0; i < num; i++) pc.push_back(enc[0].pieces[i]);
        key = recalcKey(pc, false);
        mirroredKey = recalcKey(pc, true);
    } else {
        int s = 1 + (pawns[1] > 0 ? 1 : 0);
        for (int f = 0; f < 4; f++) {
            setupPiecesPawnDtz(pData, f, f);
            pData += num + s;
        }
        pData += pData & 0x01;

        for (int f = 0; f < nFiles; f++) {
            files[f][0].pre = setupPairs(pData, tbSizeD[f], 3 * f); pData = files[f][0].pre.next;
            flagsFile[f] = files[f][0].pre.flags;
        }

        pMap = pData;
        for (int f = 0; f < nFiles; f++) {
            if (flagsFile[f] & 2) {
                if (!(flagsFile[f] & 16)) {
                    for (int i = 0; i < 4; i++) {
                        mapIdx[f][i] = pData + 1 - pMap;
                        pData += 1 + db[pData];
                    }
                } else {
                    pData += pData & 0x01;
                    for (int i = 0; i < 4; i++) {
                        mapIdx[f][i] = (pData + 2 - pMap) / 2;
                        pData += 2 + 2 * ru16(db, pData);
                    }
                }
            }
        }
        pData += pData & 0x01;

        for (int f = 0; f < nFiles; f++) {
            files[f][0].pre.indextable = pData; pData += sizeD[3 * f];
        }
        for (int f = 0; f < nFiles; f++) {
            files[f][0].pre.sizetable = pData; pData += sizeD[3 * f + 1];
        }
        for (int f = 0; f < nFiles; f++) {
            pData = (pData + 0x3F) & ~0x3FLL;
            files[f][0].pre.data = pData; pData += sizeD[3 * f + 2];
        }
    }
}

// ---------------------------------------------------------------------------
// direct table probes
// ---------------------------------------------------------------------------

// gather piece squares into p[] following the file's piece list.
// pieces: TBPIECES entries of (color<<3)|pytype. cmirror/mirror applied.
static void gatherSquares(const Position& pos, const int* pieces, int num,
                          int cmirror, int mirror, int bsideUnused,
                          int startIdx, int count, int* p, bool applyMirror) {
    (void)bsideUnused;
    int i = startIdx;
    int end = startIdx + count;
    while (i < end && i < num) {
        int pieceType = pieces[i] & 0x07;
        int color = (pieces[i] ^ cmirror) >> 3;   // 0=white 1=black (python numbering)
        int ourPt = pyToOur(pieceType);
        U64 bb = pos.bb(color == 0 ? WHITE : BLACK, ourPt);
        if (!bb) return;   // no squares for this entry: malformed probe, bail
        while (bb) {
            int sq = popLsb(bb);
            p[i] = applyMirror ? (sq ^ mirror) : sq;
            i++;
        }
    }
}

int SyzygyTable::probeWdlTable(const Position& pos) {
    init();
    if (bad || !initialized) return -100;

    std::string key = calcKey(pos);
    int cmirror, mirror, bside;
    if (!symmetric) {
        if (key != this->key) { cmirror = 8; mirror = 0x38; bside = int(pos.stm == WHITE); }
        else                  { cmirror = 0;  mirror = 0;    bside = int(pos.stm != WHITE); }
    } else {
        cmirror = (pos.stm == WHITE) ? 0 : 8;
        mirror = (pos.stm == WHITE) ? 0 : 0x38;
        bside = 0;
    }

    int p[TBPIECES] = {};
    int res;
    if (!hasPawns) {
        const Enc& e = enc[bside];
        if (!e.pre.valid) return -100;
        gatherSquares(pos, e.pieces, num, cmirror, mirror, bside, 0, num, p, false);
        int64_t idx = encodePiece(e.norm, p, e.factor);
        res = decompressPairs(e.pre, idx);
    } else {
        // first piece entry defines own pawns
        const Enc& e0 = files[0][0];
        int k = e0.pieces[0] ^ cmirror;
        int pieceType = k & 0x07;
        int color = k >> 3;
        int ourPt = pyToOur(pieceType);
        U64 bb = pos.bb(color == 0 ? WHITE : BLACK, ourPt);
        int i = 0;
        while (bb) {
            int sq = popLsb(bb);
            p[i] = sq ^ mirror;
            i++;
        }
        int f = pawnFileOf(p);
        const Enc& e = files[f][bside];
        if (!e.pre.valid) return -100;
        gatherSquares(pos, e.pieces, num, cmirror, mirror, bside, i, num - i, p, true);
        int64_t idx = encodePawn(e.norm, p, e.factor);
        res = decompressPairs(e.pre, idx);
    }
    return res - 2;
}

std::pair<int, int> SyzygyTable::probeDtzTable(const Position& pos, int wdl) {
    init();
    if (bad || !initialized) return {0, -1};

    static const int WDL_TO_MAP[5] = {1, 3, 0, 2, 0};
    static const int PA_FLAGS[5] = {8, 0, 0, 0, 4};

    std::string key = calcKey(pos);
    int cmirror, mirror, bside;
    if (!symmetric) {
        if (key != this->key) { cmirror = 8; mirror = 0x38; bside = int(pos.stm == WHITE); }
        else                  { cmirror = 0;  mirror = 0;    bside = int(pos.stm != WHITE); }
    } else {
        cmirror = (pos.stm == WHITE) ? 0 : 8;
        mirror = (pos.stm == WHITE) ? 0 : 0x38;
        bside = 0;
    }

    const uint8_t* db = d();
    int p[TBPIECES] = {};
    int64_t idx;
    const PairsData* pd;
    int res;
    int fl;

    if (!hasPawns) {
        if ((flagsPawnless & 1) != bside && !symmetric) return {0, -1};
        if (!enc[0].pre.valid) return {0, -1};
        gatherSquares(pos, enc[0].pieces, num, cmirror, mirror, bside, 0, num, p, false);
        idx = encodePiece(enc[0].norm, p, enc[0].factor);
        pd = &enc[0].pre;
        res = decompressPairs(*pd, idx);
        fl = flagsPawnless;
        if (fl & 2) {
            if (!(fl & 16)) res = db[pMap + mapIdx[0][WDL_TO_MAP[wdl + 2]] + res];
            else          res = ru16(db, pMap + 2 * (mapIdx[0][WDL_TO_MAP[wdl + 2]] + res));
        }
        if (!(fl & PA_FLAGS[wdl + 2]) || (wdl & 1)) res *= 2;
    } else {
        const Enc& e0 = files[0][0];
        int k = e0.pieces[0] ^ cmirror;
        int pieceType = k & 0x07;
        int color = k >> 3;
        U64 bb = pos.bb(color == 0 ? WHITE : BLACK, pyToOur(pieceType));
        int i = 0;
        while (bb) { int sq = popLsb(bb); p[i] = sq ^ mirror; i++; }
        int f = pawnFileOf(p);
        fl = flagsFile[f];
        if ((fl & 1) != bside) return {0, -1};
        const Enc& e = files[f][0];
        if (!e.pre.valid) return {0, -1};
        gatherSquares(pos, e.pieces, num, cmirror, mirror, bside, i, num - i, p, true);
        idx = encodePawn(e.norm, p, e.factor);
        pd = &e.pre;
        res = decompressPairs(*pd, idx);
        if (fl & 2) {
            if (!(fl & 16)) res = db[pMap + mapIdx[f][WDL_TO_MAP[wdl + 2]] + res];
            else          res = ru16(db, pMap + 2 * (mapIdx[f][WDL_TO_MAP[wdl + 2]] + res));
        }
        if (!(fl & PA_FLAGS[wdl + 2]) || (wdl & 1)) res *= 2;
    }
    return {res, 1};
}

} // namespace

// ---------------------------------------------------------------------------
// init entry points
// ---------------------------------------------------------------------------

void setPath(const std::string& dir) {
    std::lock_guard<std::mutex> lk(gMutex);
    if (!gCombInit) { initCombTables(); gCombInit = true; }
    gPath = dir;
    gScanned = false;
    scanDir(dir);
}
const std::string& path() { return gPath; }
bool ready() { return gScanned; }
int maxPieces() { return gMaxPieces; }

// ---------------------------------------------------------------------------
// legal move helpers for the recursive probes
// ---------------------------------------------------------------------------

// append legal moves (pseudo-legal filtered by makeMove)
static void genLegal(const Position& pos, MoveList& ml) {
    MoveList pseudo;
    genMoves(pos, pseudo, false);
    for (int i = 0; i < pseudo.n; i++) {
        Move m = pseudo.moves[i];
        Position c(pos, Position::LazyTag{});
        if (c.makeMove(m)) ml.add(m);
    }
}

// legal captures whose target holds an enemy piece (excludes ep)
static void genLegalCaptures(const Position& pos, MoveList& ml) {
    MoveList pseudo;
    genMoves(pos, pseudo, true);
    int them = pos.stm ^ 1;
    for (int i = 0; i < pseudo.n; i++) {
        Move m = pseudo.moves[i];
        int pc = pos.board[moveTo(m)];
        if (pc == NO_PIECE || pieceColor(pc) != them) continue;   // excludes ep & quiet promos
        Position c(pos, Position::LazyTag{});
        if (c.makeMove(m)) ml.add(m);
    }
}

static bool isCheckmate(const Position& pos) {
    if (!pos.inCheck()) return false;
    MoveList ml;
    genLegal(pos, ml);
    return ml.n == 0;
}

static bool allMovesAreEp(const Position& pos) {
    MoveList ml;
    genLegal(pos, ml);
    if (ml.n == 0) return false;
    for (int i = 0; i < ml.n; i++)
        if (moveFlag(ml.moves[i]) != EP_CAPTURE) return false;
    return true;
}

static void genLegalEp(const Position& pos, MoveList& ml) {
    if (pos.epSq == NO_SQ) return;
    MoveList pseudo;
    genMoves(pos, pseudo, true);
    for (int i = 0; i < pseudo.n; i++) {
        Move m = pseudo.moves[i];
        if (moveFlag(m) != EP_CAPTURE) continue;
        Position c(pos, Position::LazyTag{});
        if (c.makeMove(m)) ml.add(m);
    }
}

// non-capturing pawn moves to empty squares (promotions included)
static void genLegalPawnPushes(const Position& pos, MoveList& ml) {
    MoveList pseudo;
    genMoves(pos, pseudo, false);
    for (int i = 0; i < pseudo.n; i++) {
        Move m = pseudo.moves[i];
        if (moveFlag(m) == EP_CAPTURE) continue;
        if (pos.board[moveFrom(m)] == NO_PIECE || pieceType(pos.board[moveFrom(m)]) != PAWN) continue;
        if (pos.board[moveTo(m)] != NO_PIECE) continue;
        Position c(pos, Position::LazyTag{});
        if (c.makeMove(m)) ml.add(m);
    }
}

// non-pawn moves to empty squares
static void genLegalNonPawnQuiet(const Position& pos, MoveList& ml) {
    MoveList pseudo;
    genMoves(pos, pseudo, false);
    for (int i = 0; i < pseudo.n; i++) {
        Move m = pseudo.moves[i];
        if (isCapture(m) || moveFlag(m) == EP_CAPTURE) continue;
        if (pos.board[moveFrom(m)] == NO_PIECE || pieceType(pos.board[moveFrom(m)]) == PAWN) continue;
        if (pos.board[moveTo(m)] != NO_PIECE) continue;
        Position c(pos, Position::LazyTag{});
        if (c.makeMove(m)) ml.add(m);
    }
}

// ---------------------------------------------------------------------------
// recursive probes (python _probe_ab / _probe_dtz_no_ep / probe_wdl / probe_dtz)
// ---------------------------------------------------------------------------

struct ProbeOut { int v = 0; int success = 0; bool ok = false; };

int probeWdlRaw(const Position& pos);          // fwd
int probeDtzRaw(const Position& pos, int depth); // fwd

ProbeOut probeAB(const Position& pos, int alpha, int beta) {
    if (--gProbeBudget < 0) return {0, 0, false};
    if (popcount(pos.occ()) > TBPIECES + 1) return {0, 0, false};
    if (pos.castling != 0) return {0, 0, false};

    MoveList caps;
    genLegalCaptures(pos, caps);
    for (int i = 0; i < caps.n; i++) {
        Position c(pos, Position::LazyTag{});
        if (!c.makeMove(caps.moves[i])) continue;
        ProbeOut r = probeAB(c, -beta, -alpha);
        if (!r.ok) return {0, 0, false};
        int v = -r.v;
        if (v > alpha) {
            if (v >= beta) return {v, 2, true};
            alpha = v;
        }
    }

    int wdl = probeWdlRaw(pos);
    if (wdl == -100) return {0, 0, false};
    if (alpha >= wdl) return {alpha, 1 + int(alpha > 0), true};
    return {wdl, 1, true};
}

// Tablebase._probe_wdl_table equivalent
int probeWdlRaw(const Position& pos) {
    // only kings -> draw
    U64 kings = pos.bb(WHITE, KING) | pos.bb(BLACK, KING);
    if (pos.occ() == kings) return 0;
    int pc = popcount(pos.occ());
    if (pc > gMaxPieces) return -100;
    std::string key = calcKey(pos);
    SyzygyTable* t = findTable(false, key);
    if (!t) return -100;
    return t->probeWdlTable(pos);
}

// python probe_wdl (with ep handling)
int probeWdlEP(const Position& pos) {
    ProbeOut r = probeAB(pos, -2, 2);
    if (!r.ok) return -100;
    int v = r.v;
    if (pos.epSq == NO_SQ) return v;

    int v1 = -3;
    MoveList ep;
    genLegalEp(pos, ep);
    for (int i = 0; i < ep.n; i++) {
        Position c(pos, Position::LazyTag{});
        if (!c.makeMove(ep.moves[i])) continue;
        ProbeOut r2 = probeAB(c, -2, 2);
        if (!r2.ok) return -100;
        int v0 = -r2.v;
        if (v0 > v1) v1 = v0;
    }
    if (v1 > -3) {
        if (v1 >= v) v = v1;
        else if (v == 0 && allMovesAreEp(pos)) v = v1;
    }
    return v;
}

int dtzBeforeZeroing(int wdl) {
    return ((wdl > 0) - (wdl < 0)) * (abs(wdl) == 2 ? 1 : 101);
}

// Tablebase._probe_dtz_table
std::pair<int, int> probeDtzTableRaw(const Position& pos, int wdl) {
    std::string key = calcKey(pos);
    SyzygyTable* t = findTable(true, key);
    if (!t) return {0, -1};
    return t->probeDtzTable(pos, wdl);
}

int probeDtzNoEp(const Position& pos, int depth);

// python _probe_dtz_no_ep; calls public probe_wdl/probe_dtz on children
int probeDtzNoEp(const Position& pos, int depth) {
    if (depth > 200 || --gProbeBudget < 0) return -1000;
    ProbeOut r = probeAB(pos, -2, 2);
    if (!r.ok) return -1000;
    int wdl = r.v, success = r.success;
    if (wdl == 0) return 0;
    // "not occupied_co[turn] & ~pawns" is never true (king is non-pawn); port literally
    U64 stmNonPawn = pos.colors[pos.stm] & ~(pos.bb(WHITE, PAWN) | pos.bb(BLACK, PAWN));
    if (success == 2 || stmNonPawn == 0) return dtzBeforeZeroing(wdl);

    if (wdl > 0) {
        if (success == 3) return wdl == 2 ? 2 : 102;
        MoveList pushes;
        genLegalPawnPushes(pos, pushes);
        for (int i = 0; i < pushes.n; i++) {
            Position c(pos, Position::LazyTag{});
            if (!c.makeMove(pushes.moves[i])) continue;
            int cv = probeWdlEP(c);
            if (cv == -100) return -1000;
            int v = -cv;
            if (v == wdl) return v == 2 ? 1 : 101;
        }
    }

    auto dt = probeDtzTableRaw(pos, wdl);
    if (dt.second >= 0) return dtzBeforeZeroing(wdl) + (wdl > 0 ? dt.first : -dt.first);

    if (wdl > 0) {
        int best = 0xFFFF;
        MoveList quiet;
        genLegalNonPawnQuiet(pos, quiet);
        for (int i = 0; i < quiet.n; i++) {
            Position c(pos, Position::LazyTag{});
            if (!c.makeMove(quiet.moves[i])) continue;
            int cv = probeDtzRaw(c, depth + 1);
            if (cv == -1000) return -1000;
            int v = -cv;
            if (v == 1 && isCheckmate(c)) best = 1;
            else if (v > 0 && v + 1 < best) best = v + 1;
        }
        return best;
    } else {
        int best = -1;
        MoveList all;
        genLegal(pos, all);
        for (int i = 0; i < all.n; i++) {
            Position c(pos, Position::LazyTag{});
            if (!c.makeMove(all.moves[i])) continue;
            int v;
            if (c.halfmove == 0) {
                if (wdl == -2) v = -1;
                else {
                    ProbeOut r2 = probeAB(c, 1, 2);
                    if (!r2.ok) return -1000;
                    v = (r2.v == 2) ? 0 : -101;
                }
            } else {
                int cv = probeDtzRaw(c, depth + 1);
                if (cv == -1000) return -1000;
                v = -cv - 1;
            }
            if (v < best) best = v;
        }
        return best;
    }
}

// python probe_dtz public (with ep handling)
int probeDtzEP(const Position& pos, int depth) {
    int v = probeDtzNoEp(pos, depth);
    if (v == -1000) return -1000;
    if (pos.epSq == NO_SQ) return v;

    static const int WDL_TO_DTZ[5] = {-1, -101, 0, 101, 1};
    int v1 = -3;
    MoveList ep;
    genLegalEp(pos, ep);
    for (int i = 0; i < ep.n; i++) {
        Position c(pos, Position::LazyTag{});
        if (!c.makeMove(ep.moves[i])) continue;
        ProbeOut r = probeAB(c, -2, 2);
        if (!r.ok) return -1000;
        int v0 = -r.v;
        if (v0 > v1) v1 = v0;
    }
    if (v1 > -3) {
        v1 = WDL_TO_DTZ[v1 + 2];
        if (v < -100) { if (v1 >= 0) v = v1; }
        else if (v < 0) { if (v1 >= 0 || v1 < -100) v = v1; }
        else if (v > 100) { if (v1 > 0) v = v1; }
        else if (v > 0) { if (v1 == 1) v = v1; }
        else if (v1 >= 0) v = v1;
        else if (allMovesAreEp(pos)) v = v1;
    }
    return v;
}

int probeDtzRaw(const Position& pos, int depth) { return probeDtzEP(pos, depth); }

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

bool probeWDL(const Position& pos, int& wdl) {
    if (Variant != VAR_CHESS || pos.castling != 0) return false;
    std::lock_guard<std::mutex> lk(gProbeMutex);
    if (!gScanned) return false;
    int pc = popcount(pos.occ());
    if (pc > gMaxPieces || pc < 2) return false;
    gProbeBudget = 200000;
    int v = probeWdlEP(pos);
    if (v == -100) return false;
    wdl = v;
    return true;
}

bool probeDTZ(const Position& pos, int& dtz) {
    if (Variant != VAR_CHESS || pos.castling != 0) return false;
    std::lock_guard<std::mutex> lk(gProbeMutex);
    if (!gScanned) return false;
    int pc = popcount(pos.occ());
    if (pc > gMaxPieces || pc < 2) return false;
    // DTZ needs both WDL and DTZ tables for this material
    std::string key = calcKey(pos);
    if (!findTable(true, key)) return false;
    gProbeBudget = 200000;
    int v = probeDtzEP(pos, 0);
    if (v == -1000) return false;
    dtz = v;
    return true;
}

// WDL -> centipawn-ish score, side to move. Conservative mapping:
// unconditional results get large scores, 50mr-affected ones stay modest.
bool probeScore(const Position& pos, int& score) {
    int wdl;
    if (!probeWDL(pos, wdl)) return false;
    int ply = 0; // caller may adjust
    switch (wdl) {
        case 2:  score =  30000 - ply; break;
        case 1:  score =    300; break;   // cursed win: advantage but 50mr risk
        case 0:  score =      0; break;
        case -1: score =   -300; break;
        case -2: score = -30000 + ply; break;
        default: return false;
    }
    return true;
}

void probeFen(const std::string& fen) {
    Position p;
    p.setFen(fen);
    int wdl = -100, dtz = 0;
    bool okW = probeWDL(p, wdl);
    bool okD = probeDTZ(p, dtz);
    std::cout << "fen " << fen << "\n";
    if (okW) std::cout << "wdl " << wdl << "\n"; else std::cout << "wdl n/a\n";
    if (okD) std::cout << "dtz " << dtz << "\n"; else std::cout << "dtz n/a\n";
}

} // namespace TB
