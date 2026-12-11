#!/usr/bin/env python3
"""Patch clean src/rule_stages.h with R1 + R2 + R3 (extended multi-word/slash/suffix LinkCands)."""
import sys

path = sys.argv[1]
txt = open(path, "r", encoding="utf-8").read()

# 1. Expand CList capacity from 8 to 32 and add ClAddLong
old_clist = """struct CList { Cand c[8]; int n; };

inline bool AllMk(const uint8_t* x, size_t n) { for (size_t i = 0; i < n; i++) if (x[i] != kMk) return false; return true; }
inline bool Has3q(const uint8_t* x, size_t n) {
  for (size_t i = 0; i + 2 < n; i++) if (x[i] == kQ && x[i + 1] == kQ && x[i + 2] == kQ) return true;
  return false;
}
inline void ClAdd(CList* L, const uint8_t* x, size_t n) {
  if (!x || n == 0 || AllMk(x, n) || L->n >= 8 || n > sizeof L->c[0].own) return;
  for (int i = 0; i < L->n; i++) if (L->c[i].n == n && !memcmp(L->c[i].own, x, n)) return;
  Cand* c = &L->c[L->n++];
  memcpy(c->own, x, n);
  c->n = n;
}"""

new_clist = """struct CList { Cand c[32]; int n; };

inline bool AllMk(const uint8_t* x, size_t n) { for (size_t i = 0; i < n; i++) if (x[i] != kMk) return false; return true; }
inline bool Has3q(const uint8_t* x, size_t n) {
  for (size_t i = 0; i + 2 < n; i++) if (x[i] == kQ && x[i + 1] == kQ && x[i + 2] == kQ) return true;
  return false;
}
inline void ClAdd(CList* L, const uint8_t* x, size_t n) {
  if (!x || n == 0 || AllMk(x, n) || L->n >= 32 || n > sizeof L->c[0].own) return;
  for (int i = 0; i < L->n; i++) if (L->c[i].n == n && !memcmp(L->c[i].own, x, n)) return;
  Cand* c = &L->c[L->n++];
  memcpy(c->own, x, n);
  c->n = n;
}
// Only add candidate when replacement length (current L->n bytes of kMk) strictly shrinks n.
inline void ClAddLong(CList* L, const uint8_t* x, size_t n) {
  if ((int)n > L->n) ClAdd(L, x, n);
}"""

assert old_clist in txt, "old_clist not found"
txt = txt.replace(old_clist, new_clist, 1)

# 2. Add R1 Cands3 for T3Struct
old_cands23 = """inline void Cands23(const uint8_t* t, size_t n, CList* L) {
  L->n = 0;
  if (!TitleOk(t, n)) return;
  ClAdd(L, t, n);
  const size_t t0 = ParenCut(t, n);
  if (t0) ClAdd(L, t, t0);
}"""

new_cands23 = """inline void Cands23(const uint8_t* t, size_t n, CList* L) {
  L->n = 0;
  if (!TitleOk(t, n)) return;
  ClAdd(L, t, n);
  const size_t t0 = ParenCut(t, n);
  if (t0) ClAdd(L, t, t0);
}
// R1: Extended sort-key candidates for category tags (Bio "Last, First" and "Rest, First").
inline void Cands3(const uint8_t* t, size_t n, CList* L) {
  Cands23(t, n, L);
  if (L->n == 0) return;
  const size_t t0 = ParenCut(t, n);
  const uint8_t* tc = t;
  const size_t tcn = t0 ? t0 : n;
  bool has_comma = false;
  size_t first_sp = tcn, last_sp = tcn;
  for (size_t i = 0; i < tcn; i++) {
    if (tc[i] == 0x2C && !(i > 0 && tc[i - 1] == kEsc)) has_comma = true;
    if (tc[i] == 0x20 && i > 0 && i + 1 < tcn && tc[i - 1] != kEsc) {
      if (first_sp == tcn) first_sp = i;
      last_sp = i;
    }
  }
  if (!has_comma && last_sp < tcn && tcn + 2 <= sizeof(L->c[0].own)) {
    uint8_t buf[700];
    const size_t ln = tcn - last_sp - 1;
    memcpy(buf, tc + last_sp + 1, ln);
    buf[ln] = 0x2C;
    buf[ln + 1] = 0x20;
    memcpy(buf + ln + 2, tc, last_sp);
    ClAddLong(L, buf, tcn + 1);
    if (first_sp < last_sp) {
      const size_t rn = tcn - first_sp - 1;
      memcpy(buf, tc + first_sp + 1, rn);
      buf[rn] = 0x2C;
      buf[rn + 1] = 0x20;
      memcpy(buf + rn + 2, tc, first_sp);
      ClAddLong(L, buf, tcn + 1);
    }
  }
}"""

assert old_cands23 in txt, "old_cands23 not found"
txt = txt.replace(old_cands23, new_cands23, 1)

old_t3_enc = """    if (body && s[i] == kLb && T3Struct(r, D, i, &x, &y)) {
      Cands23(s + P.ts, P.te - P.ts, L);"""
new_t3_enc = """    if (body && s[i] == kLb && T3Struct(r, D, i, &x, &y)) {
      Cands3(s + P.ts, P.te - P.ts, L);"""
assert old_t3_enc in txt, "old_t3_enc not found"
txt = txt.replace(old_t3_enc, new_t3_enc, 1)

old_t3_dec = """          if (m) {
            Cands23(tt_, tn_, &L_);"""
new_t3_dec = """          if (m) {
            Cands3(tt_, tn_, &L_);"""
assert old_t3_dec in txt, "old_t3_dec not found"
txt = txt.replace(old_t3_dec, new_t3_dec, 1)

# 3. Extend LinkCands with R2 + R3 (stateless, strictly shorter via ClAddLong/ClAddTogLong)
old_link = """// x and x with the first letter case toggled; tb is scratch (ClAdd copies)
inline void ClAddTog(CList* L, const uint8_t* x, size_t n, uint8_t* tb) {
  size_t on;
  ClAdd(L, x, n);
  if (Tog(x, n, tb, &on)) ClAdd(L, tb, on);
}
// C = [p, tog(p), base, tog(base), T, tog(T), section(T)]; p and base only without '#' in T
inline void LinkCands(const uint8_t* T, size_t n, CList* L, uint8_t* tb) {
  L->n = 0;
  size_t c0 = 0;
  while (c0 < n && T[c0] != kCol) c0++;
  const uint8_t* base = c0 < n ? T + c0 + 1 : T;
  const size_t bn = c0 < n ? n - c0 - 1 : n;
  size_t hs = 0;
  while (hs < n && T[hs] != 0x23) hs++;
  if (hs == n) {
    size_t pn = ParenCut(base, bn);
    if (!pn) pn = CommaCut(base, bn);
    if (!pn) pn = bn;
    ClAddTog(L, base, pn, tb);                       // pn == 0 only with bn == 0: adds nothing
    ClAddTog(L, base, bn, tb);
  }
  ClAddTog(L, T, n, tb);
  if (hs + 1 < n) ClAdd(L, T + hs + 1, n - hs - 1);
}"""

new_link = """// x and x with the first letter case toggled; tb is scratch (ClAdd copies)
inline void ClAddTog(CList* L, const uint8_t* x, size_t n, uint8_t* tb) {
  size_t on;
  ClAdd(L, x, n);
  if (Tog(x, n, tb, &on)) ClAdd(L, tb, on);
}
inline void ClAddTogLong(CList* L, const uint8_t* x, size_t n, uint8_t* tb) {
  size_t on;
  ClAddLong(L, x, n);
  if (Tog(x, n, tb, &on)) ClAddLong(L, tb, on);
}
// C = [p, tog(p), base, tog(base), T, tog(T), section(T), + R2 + R3 cands]
inline void LinkCands(const uint8_t* T, size_t n, CList* L, uint8_t* tb) {
  L->n = 0;
  size_t c0 = 0;
  while (c0 < n && T[c0] != kCol) c0++;
  const uint8_t* base = c0 < n ? T + c0 + 1 : T;
  const size_t bn = c0 < n ? n - c0 - 1 : n;
  size_t hs = 0;
  while (hs < n && T[hs] != 0x23) hs++;
  if (hs == n) {
    size_t pn = ParenCut(base, bn);
    if (!pn) pn = CommaCut(base, bn);
    if (!pn) pn = bn;
    ClAddTog(L, base, pn, tb);                       // pn == 0 only with bn == 0: adds nothing
    ClAddTog(L, base, bn, tb);
  }
  ClAddTog(L, T, n, tb);
  if (hs + 1 < n) ClAdd(L, T + hs + 1, n - hs - 1);
  if (hs == n && bn > 0) {
    const size_t bcn0 = ParenCut(base, bn);
    const size_t bcn = bcn0 ? bcn0 : bn;
    size_t sp[4] = {bcn, bcn, bcn, bcn};
    int sp_cnt = 0;
    size_t sp_last = bcn;
    for (size_t i = 0; i < bcn; i++) {
      if (base[i] == 0x20 && i > 0 && i + 1 < bcn && base[i - 1] != kEsc) {
        if (sp_cnt < 4) sp[sp_cnt++] = i;
        sp_last = i;
      }
    }
    // R2: year prefix, first_word, last_word, drop_last_word
    if (bcn >= 6 && base[4] == 0x20 &&
        base[0] >= '0' && base[0] <= '9' && base[1] >= '0' && base[1] <= '9' &&
        base[2] >= '0' && base[2] <= '9' && base[3] >= '0' && base[3] <= '9') {
      ClAddLong(L, base, 4);
    }
    if (sp_cnt >= 1 && sp[0] >= 3) ClAddTogLong(L, base, sp[0], tb);
    if (sp_cnt >= 1 && bcn - sp_last - 1 >= 3) ClAddTogLong(L, base + sp_last + 1, bcn - sp_last - 1, tb);
    if (sp_cnt >= 1 && sp_last >= 3) ClAddTogLong(L, base, sp_last, tb);

    // R3a: subpage / slash suffix (after last '/')
    size_t sl_pos = bn;
    for (size_t i = bn; i > 0; i--) {
      if (base[i - 1] == 0x2F && (i < 2 || base[i - 2] != kEsc)) { sl_pos = i - 1; break; }
    }
    if (sl_pos < bn && bn - sl_pos - 1 >= 3) {
      ClAddTogLong(L, base + sl_pos + 1, bn - sl_pos - 1, tb);
    }
    // R3b: multi-word subsets (2-word prefix, drop_first_word, first+last, 3-word prefix, drop_first_2_words)
    if (sp_cnt >= 2) {
      ClAddTogLong(L, base, sp[1], tb);                                         // 2-word prefix
      if (bcn - sp[0] - 1 >= 3) ClAddTogLong(L, base + sp[0] + 1, bcn - sp[0] - 1, tb);  // drop_first_word
      const size_t f_len = sp[0];
      const size_t l_len = bcn - sp_last - 1;
      if (f_len >= 2 && l_len >= 2 && f_len + 1 + l_len <= 690) {
        uint8_t comb[700];
        memcpy(comb, base, f_len);
        comb[f_len] = 0x20;
        memcpy(comb + f_len + 1, base + sp_last + 1, l_len);
        ClAddTogLong(L, comb, f_len + 1 + l_len, tb);                           // first + " " + last
      }
    }
    if (sp_cnt >= 3) {
      ClAddTogLong(L, base, sp[2], tb);                                         // 3-word prefix
      if (bcn - sp[1] - 1 >= 3) ClAddTogLong(L, base + sp[1] + 1, bcn - sp[1] - 1, tb);  // drop_first_2_words
    }
    // R3c: short possessive/plural suffixes on bcn (only added if > L->n!)
    if (bcn >= 3 && bcn + 2 <= 690) {
      uint8_t suf[700];
      memcpy(suf, base, bcn);
      suf[bcn] = 's';
      ClAddTogLong(L, suf, bcn + 1, tb);
      suf[bcn] = kQ;
      suf[bcn + 1] = 's';
      ClAddTogLong(L, suf, bcn + 2, tb);
    }
  }
}"""

assert old_link in txt, "old_link not found"
txt = txt.replace(old_link, new_link, 1)

open(path, "w", encoding="utf-8").write(txt)
print("Successfully patched R1+R2+R3 into", path)
