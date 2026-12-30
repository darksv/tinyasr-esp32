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
