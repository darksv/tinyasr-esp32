// PIE (ESP32-S3 vector) kernels, 16 outputs at a time. All pointers must be 16-byte aligned.
    .text

// void pie_panel(const int8_t *a, const int8_t *w, void *acc, int k32)
// 16 sums over k32 * 32 steps p of a[p] * w[p][lane], as the raw QACC (20-bit lanes: 0-7 at acc, 8-15 at acc + 32).
// Reads 32 bytes past the end of a and w.
    .align 4
    .global pie_panel
    .type pie_panel, @function
pie_panel:
    entry a1, 32
    ee.zero.qacc
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a3, 16
    ee.vld.128.ip q4, a2, 16
    ee.vld.128.ip q5, a2, 16
    loopnez a5, .Lpanel_end
    .irp s, 0, 2, 4, 6, 8, 10, 12, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a3, q0, q4, \s
    ee.vsmulas.s8.qacc.ld.incp q1, a3, q1, q4, \s + 1
    .endr
    ee.vld.128.ip q4, a2, 16
    .irp s, 0, 2, 4, 6, 8, 10, 12, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a3, q0, q5, \s
    ee.vsmulas.s8.qacc.ld.incp q1, a3, q1, q5, \s + 1
    .endr
    ee.vld.128.ip q5, a2, 16
.Lpanel_end:
    ee.st.qacc_l.l.128.ip a4, 16
    ee.st.qacc_l.h.32.ip a4, 16
    ee.st.qacc_h.l.128.ip a4, 16
    ee.st.qacc_h.h.32.ip a4, 4
    retw
    .size pie_panel, . - pie_panel

// void pie_unpack_panel(const uint8_t *src, int8_t *dst, const int8_t *f, int groups, const int8_t *consts)
// Groups of 64 steps x 16 lanes of int4 codes (offset by 8, low nibble first) to int8: (code * 16 * f[lane]) >> 7;
// f: 16 factors per group. consts: 8, 0x0f, 0xf0, 0x80.
    .align 4
    .global pie_unpack_panel
    .type pie_unpack_panel, @function
pie_unpack_panel:
    entry a1, 32
    ee.vldbc.8 q4, a6
    addi a6, a6, 1
    ee.vldbc.8 q5, a6
    addi a6, a6, 1
    ee.vldbc.8 q6, a6
    addi a6, a6, 1
    ee.vldbc.8 q7, a6
    movi a8, 7
    wsr.sar a8
    movi a9, 32
.Lgroup:
    ee.vld.128.ip q3, a4, 16
    loopnez a9, .Lunpack_end
    ee.vld.128.ip q0, a2, 16
    ee.andq q1, q0, q5
    ee.andq q2, q0, q6
    ee.vsubs.s8 q1, q1, q4
    ee.xorq q2, q2, q7
    ee.vadds.s8 q1, q1, q1
    ee.vadds.s8 q1, q1, q1
    ee.vadds.s8 q1, q1, q1
    ee.vadds.s8 q1, q1, q1
    ee.vzip.8 q1, q2
    ee.vmul.s8 q1, q1, q3
    ee.vmul.s8 q2, q2, q3
    ee.vst.128.ip q1, a3, 16
    ee.vst.128.ip q2, a3, 16
.Lunpack_end:
    addi a5, a5, -1
    bnez a5, .Lgroup
    retw
    .size pie_unpack_panel, . - pie_unpack_panel
// void pie_depthwise(const int8_t *x, const int8_t *w, void *acc, int taps, int stride)
// 16 channels: sum over taps u of x[u * stride][lane] * w[u][lane], as the raw QACC (see pie_panel).
    .align 4
    .global pie_depthwise
    .type pie_depthwise, @function
pie_depthwise:
    entry a1, 32
    ee.zero.qacc
    ee.vld.128.xp q0, a2, a6
    ee.vld.128.ip q1, a3, 16
    loopnez a5, .Ldw_end
    ee.vmulas.s8.qacc.ld.xp q0, a2, a6, q0, q1
    ee.vld.128.ip q1, a3, 16
.Ldw_end:
    ee.st.qacc_l.l.128.ip a4, 16
    ee.st.qacc_l.h.32.ip a4, 16
    ee.st.qacc_h.l.128.ip a4, 16
    ee.st.qacc_h.h.32.ip a4, 4
    retw
    .size pie_depthwise, . - pie_depthwise

// void huff_decode(k_huff_t *s, uint8_t *out, const uint16_t *tab, int words)
// words * 4 bytes, two int4 codes each. tab[next 12 bits] = byte | bits used << 8 (codes of up to 6 bits, LSB first).
    .align 4
    .global huff_decode
    .type huff_decode, @function
huff_decode:
    entry a1, 32
    mov a6, a2
    l32i a8, a6, 4
    l32i a9, a6, 8
    l32i a10, a6, 12
    l32i a2, a6, 0
    loopnez a5, .Lhuff_end
    .irp i, 0, 1, 2, 3
    ssr a10
    src a11, a9, a8
    extui a11, a11, 0, 12
    addx2 a11, a11, a4
    l16ui a11, a11, 0
    extui a12, a11, 8, 4
    s8i a11, a3, \i
    add a10, a10, a12
    bbci a10, 5, .Lfull\i
    mov a8, a9
    l32i a9, a2, 0
    addi a2, a2, 4
    addi a10, a10, -32
.Lfull\i:
    .endr
    addi a3, a3, 4
.Lhuff_end:
    s32i a2, a6, 0
    s32i a8, a6, 4
    s32i a9, a6, 8
    s32i a10, a6, 12
    retw
    .size huff_decode, . - huff_decode

// void pie_add16(int16_t *x, const int16_t *y, int n8): x += y, saturating, n8 * 8 values, both 16-byte aligned.
    .align 4
    .global pie_add16
    .type pie_add16, @function
pie_add16:
    entry a1, 32
    mov a5, a2
    loopnez a4, .Ladd_end
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a3, 16
    ee.vadds.s16 q2, q0, q1
    ee.vst.128.ip q2, a5, 16
.Ladd_end:
    retw
    .size pie_add16, . - pie_add16

// void pie_patch7(const int8_t *x, const int8_t *w, void *acc, int stride, int skip)
// 16 channels: sum over 7 x 7 taps; after each 7, x moves on by skip.
    .align 4
    .global pie_patch7
    .type pie_patch7, @function
pie_patch7:
    entry a1, 32
    ee.zero.qacc
    movi a8, 7
    movi a9, 7
.Lpatch_row:
    ee.vld.128.xp q0, a2, a5
    ee.vld.128.ip q1, a3, 16
    loopnez a9, .Lpatch_end
    ee.vmulas.s8.qacc.ld.xp q0, a2, a5, q0, q1
    ee.vld.128.ip q1, a3, 16
.Lpatch_end:
    sub a2, a2, a5
    addi a3, a3, -16
    add a2, a2, a6
    addi a8, a8, -1
    bnez a8, .Lpatch_row
    ee.st.qacc_l.l.128.ip a4, 16
    ee.st.qacc_l.h.32.ip a4, 16
    ee.st.qacc_h.l.128.ip a4, 16
    ee.st.qacc_h.h.32.ip a4, 4
    retw
    .size pie_patch7, . - pie_patch7

// void pie_minmax16(const int16_t *x, int16_t *out, int n8): the largest (8 lanes) and smallest (8 lanes) values.
    .align 4
    .global pie_minmax16
    .type pie_minmax16, @function
pie_minmax16:
    entry a1, 32
    ee.zero.q q1
    ee.zero.q q2
    ee.vld.128.ip q0, a2, 16
    loopnez a4, .Lminmax_end
    ee.vmax.s16 q1, q1, q0
    ee.vmin.s16.ld.incp q0, a2, q2, q2, q0
.Lminmax_end:
    ee.vst.128.ip q1, a3, 16
    ee.vst.128.ip q2, a3, 16
    retw
    .size pie_minmax16, . - pie_minmax16

// void pie_round8(const int16_t *x, int8_t *q, const int16_t *consts, int n16, int sar)
// q = (((x * consts[0]) >> sar) + consts[1]) >> 8, 16 at a time.
    .align 4
    .global pie_round8
    .type pie_round8, @function
pie_round8:
    entry a1, 32
    wsr.sar a6
    ee.vldbc.16 q6, a4
    addi a4, a4, 2
    ee.vldbc.16 q7, a4
    loopnez a5, .Lround_end
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a2, 16
    ee.vmul.s16 q0, q0, q6
    ee.vmul.s16 q1, q1, q6
    ee.vadds.s16 q0, q0, q7
    ee.vadds.s16 q1, q1, q7
    ee.vunzip.8 q0, q1
    ee.vst.128.ip q1, a3, 16
.Lround_end:
    retw
    .size pie_round8, . - pie_round8

// ---- a row times a panel, scaled to 16 bits (kernels.h, k_out_t: mul at 0, b at 32, lo 64, hi 66, tmp from 68)
// The sums >> 4 of 8 lanes (160 bits at a8 + in) as int16 at a8 + out.
.macro lanes16 in, out
    l32i a10, a8, \in
    l32i a11, a8, \in + 4
    l32i a12, a8, \in + 8
    ssai 24
    src a13, a11, a10
    slli a14, a10, 12
    ssai 16
    src a13, a13, a14
    slli a14, a11, 4
    src a14, a12, a14
    s32i a13, a8, \out
    s32i a14, a8, \out + 4
    l32i a10, a8, \in + 12
    l32i a11, a8, \in + 16
    ssai 20
    src a13, a10, a12
    ssai 28
    src a14, a11, a10
    slli a13, a13, 16
    slli a14, a14, 16
    extui a10, a10, 8, 16
    extui a11, a11, 16, 16
    ssai 16
    src a13, a10, a13
    src a14, a11, a14
    s32i a13, a8, \out + 8
    s32i a14, a8, \out + 12
.endm
// a2 a, a3 w, a4 k32, a5 k_out_t, a6 k_row_t: the 16 values in q0, q1. Spoils a2, a3, a5, a6, a8 to a14.
// QACC with 20 in every lane
    .section .dram1.qacc20, "aw"
    .align 16
qacc20:
    .word 0x1400014, 0x40001400, 0x140001, 0x14000140, 0x14000, 0x0, 0x0, 0x0
    .word 0x1400014, 0x40001400, 0x140001, 0x14000140, 0x14000, 0x0, 0x0, 0x0
    .text
.macro row16 name
    movi a9, qacc20
    ee.ld.qacc_l.l.128.ip a9, 16
    ee.ld.qacc_l.h.32.ip a9, 16
    ee.ld.qacc_h.l.128.ip a9, 16
    ee.ld.qacc_h.h.32.ip a9, 0
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a3, 16
    ee.vld.128.ip q4, a2, 16
    ee.vld.128.ip q5, a2, 16
    loopnez a4, .L\name\()_sum
    .irp s, 0, 2, 4, 6, 8, 10, 12, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a3, q0, q4, \s
    ee.vsmulas.s8.qacc.ld.incp q1, a3, q1, q4, \s + 1
    .endr
    ee.vld.128.ip q4, a2, 16
    .irp s, 0, 2, 4, 6, 8, 10, 12, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a3, q0, q5, \s
    ee.vsmulas.s8.qacc.ld.incp q1, a3, q1, q5, \s + 1
    .endr
    ee.vld.128.ip q5, a2, 16
.L\name\()_sum:
    addi a8, a5, 80
    mov a9, a8
    ee.st.qacc_l.l.128.ip a9, 16
    ee.st.qacc_l.h.32.ip a9, 16
    ee.st.qacc_h.l.128.ip a9, 16
    ee.st.qacc_h.h.32.ip a9, 4
    lanes16 0, 0
    lanes16 32, 16
    ee.vld.128.ip q0, a8, 16
    ee.vld.128.ip q1, a8, 16
    ee.vldbc.16.ip q5, a6, 2
    ssai 15
    ee.vmul.s16 q0, q0, q5
    ee.vmul.s16 q1, q1, q5
    ee.vld.128.ip q2, a5, 16
    ee.vld.128.ip q3, a5, 16
    ee.vldbc.16.ip q6, a6, 2
    ee.vldbc.16.ip q7, a6, 2
    l16ui a9, a6, 0
    ee.vmin.s16 q0, q0, q6
    ee.vmin.s16 q1, q1, q6
    ee.vmax.s16 q0, q0, q7
    ee.vmax.s16 q1, q1, q7
    wsr.sar a9
    ee.vmul.s16 q0, q0, q2
    ee.vmul.s16 q1, q1, q3
    ee.vld.128.ip q2, a5, 16
    ee.vld.128.ip q3, a5, 16
    ee.vadds.s16 q0, q0, q2
    ee.vadds.s16 q1, q1, q3
.endm
// void pie_add_row(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int16_t *x)
    .align 4
    .global pie_add_row
    .type pie_add_row, @function
pie_add_row:
    entry a1, 32
    row16 add
    mov a8, a7
    ee.vld.128.ip q2, a7, 16
    ee.vld.128.ip q3, a7, 16
    ee.vadds.s16 q0, q0, q2
    ee.vadds.s16 q1, q1, q3
    ee.vst.128.ip q0, a8, 16
    ee.vst.128.ip q1, a8, 16
    retw
    .size pie_add_row, . - pie_add_row
// void pie_map_row(const int8_t *a, const int8_t *w, int k32, k_out_t *o, const k_row_t *r, int8_t *h, const int8_t *mid)
    .align 4
    .global pie_map_row
    .type pie_map_row, @function
pie_map_row:
    entry a1, 32
    row16 map
    ee.vldbc.16.ip q2, a5, 2
    ee.vldbc.16.ip q3, a5, 2
    ee.vmax.s16 q0, q0, q2
    ee.vmax.s16 q1, q1, q2
    ee.vmin.s16 q0, q0, q3
    ee.vmin.s16 q1, q1, q3
    addi a5, a5, 12
    mov a9, a5
    ee.vst.128.ip q0, a9, 16
    ee.vst.128.ip q1, a9, 16
    l32i a6, a1, 32
    .irp i, 0, 4, 8, 12
    l16si a8, a5, \i * 2
    l16si a9, a5, \i * 2 + 2
    l16si a10, a5, \i * 2 + 4
    l16si a11, a5, \i * 2 + 6
    add a8, a8, a6
    add a9, a9, a6
    add a10, a10, a6
    add a11, a11, a6
    l8ui a8, a8, 0
    l8ui a9, a9, 0
    l8ui a10, a10, 0
    l8ui a11, a11, 0
    s8i a8, a7, \i
    s8i a9, a7, \i + 1
    s8i a10, a7, \i + 2
    s8i a11, a7, \i + 3
    .endr
    retw
    .size pie_map_row, . - pie_map_row

// void pie_gate(int16_t *a, const int8_t *g, int t, int16_t *lo, int16_t *hi): see k_gate
    .align 4
    .global pie_gate
    .type pie_gate, @function
pie_gate:
    entry a1, 32
    ssai 7
    mov a8, a2
    ee.zero.q q4
    ee.zero.q q5
    ee.zero.q q6
    ee.zero.q q7
    loopnez a4, .Lgate_end
    ee.vld.128.ip q2, a3, 16
    ee.zero.q q3
    ee.vld.128.ip q0, a2, 16
    ee.vzip.8 q2, q3
    ee.vld.128.ip q1, a2, 16
    ee.vmul.s16 q0, q0, q2
    ee.vmul.s16 q1, q1, q3
    ee.vst.128.ip q0, a8, 16
    ee.vst.128.ip q1, a8, 16
    ee.vmin.s16 q4, q4, q0
    ee.vmin.s16 q5, q5, q1
    ee.vmax.s16 q6, q6, q0
    ee.vmax.s16 q7, q7, q1
.Lgate_end:
    ee.vst.128.ip q4, a5, 16
    ee.vst.128.ip q5, a5, 16
    ee.vst.128.ip q6, a6, 16
    ee.vst.128.ip q7, a6, 16
    retw
    .size pie_gate, . - pie_gate

// void pie_columns8(const int16_t *a, const int16_t *mul, int sar, int t, int8_t *q, int step): see k_columns8
    .align 4
    .global pie_columns8
    .type pie_columns8, @function
pie_columns8:
    entry a1, 32
    wsr.sar a4
    ee.vld.128.ip q4, a3, 16
    ee.vld.128.ip q5, a3, 16
    movi a8, 128
    s16i a8, a1, 0
    mov a9, a1
    ee.vldbc.16 q6, a9
    loopnez a5, .Lcolumns_end
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a2, 16
    ee.vmul.s16 q0, q0, q4
    ee.vmul.s16 q1, q1, q5
    ee.vadds.s16 q0, q0, q6
    ee.vadds.s16 q1, q1, q6
    ee.vunzip.8 q0, q1
    ee.vst.128.xp q1, a6, a7
.Lcolumns_end:
    retw
    .size pie_columns8, . - pie_columns8

// huff_decode2: as huff_decode, two bytes from each 32 bits
    .align 4
    .global huff_decode2
    .type huff_decode2, @function
huff_decode2:
    entry a1, 32
    mov a6, a2
    l32i a8, a6, 4
    l32i a9, a6, 8
    l32i a10, a6, 12
    l32i a2, a6, 0
    loopnez a5, .Lhuff2_end
    .irp i, 0, 2
    ssr a10
    src a11, a9, a8
    extui a12, a11, 0, 12
    addx2 a12, a12, a4
    l16ui a12, a12, 0
    extui a14, a12, 8, 4
    s8i a12, a3, \i
    ssr a14
    srl a11, a11
    extui a13, a11, 0, 12
    addx2 a13, a13, a4
    l16ui a13, a13, 0
    add a10, a10, a14
    extui a14, a13, 8, 4
    s8i a13, a3, \i + 1
    add a10, a10, a14
    bbci a10, 5, .Lfull2\i
    mov a8, a9
    l32i a9, a2, 0
    addi a2, a2, 4
    addi a10, a10, -32
.Lfull2\i:
    .endr
    addi a3, a3, 4
.Lhuff2_end:
    s32i a2, a6, 0
    s32i a8, a6, 4
    s32i a9, a6, 8
    s32i a10, a6, 12
    retw
    .size huff_decode2, . - huff_decode2
