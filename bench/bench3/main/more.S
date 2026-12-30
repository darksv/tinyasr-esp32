    .text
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

// void huff_decode(const uint32_t *in, uint8_t *out, const uint16_t *tab, int words)
// words * 4 bytes, two int4 codes each. tab[next 12 bits] = byte | bits used << 8 (codes of up to 6 bits, LSB first).
    .align 4
    .global huff_decode
    .type huff_decode, @function
huff_decode:
    entry a1, 32
    l32i a8, a2, 0
    l32i a9, a2, 4
    addi a2, a2, 8
    movi a10, 0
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
