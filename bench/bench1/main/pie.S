// PIE (ESP32-S3 vector) kernels. All pointers must be 16-byte aligned.
    .text

// void pie_dot_rows(const int8_t *a, const int8_t *w, int32_t *out, int rows, int k32)
// out[j] = sum over k32 * 32 values of a[p] * w[j][p]. Reads 32 bytes past the end of a and w.
    .align 4
    .global pie_dot_rows
    .type pie_dot_rows, @function
pie_dot_rows:
    entry a1, 32
.Lrow:
    mov a8, a2
    ee.zero.accx
    ee.vld.128.ip q0, a8, 16
    ee.vld.128.ip q1, a3, 16
    ee.vld.128.ip q2, a8, 16
    ee.vld.128.ip q3, a3, 16
    loopnez a6, .Ldot_end
    ee.vmulas.s8.accx.ld.ip q0, a8, 16, q0, q1
    ee.vld.128.ip q1, a3, 16
    ee.vmulas.s8.accx.ld.ip q2, a8, 16, q2, q3
    ee.vld.128.ip q3, a3, 16
.Ldot_end:
    addi a3, a3, -32
    rur.accx_0 a9
    s32i a9, a4, 0
    addi a4, a4, 4
    addi a5, a5, -1
    bnez a5, .Lrow
    retw
    .size pie_dot_rows, . - pie_dot_rows

// void pie_unpack4(const uint8_t *src, int8_t *dst, const int8_t *f, int groups, const int8_t *consts)
// Groups of 64 int4 codes (offset by 8, low nibble first) to int8: (code * 16 * f[group]) >> 7.
// consts: 8, 0x0f, 0xf0, 0x80.
    .align 4
    .global pie_unpack4
    .type pie_unpack4, @function
pie_unpack4:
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
.Lgroup:
    ee.vldbc.8 q3, a4
    addi a4, a4, 1
    .rept 2
    ee.vld.128.ip q0, a2, 16
    ee.andq q1, q0, q5
    ee.andq q2, q0, q6
    ee.vsubs.s8 q1, q1, q4
    ee.xorq q2, q2, q7
    ee.vadds.s8 q1, q1, q1
    ee.vadds.s8 q1, q1, q1
    ee.vadds.s8 q1, q1, q1
    ee.vadds.s8 q1, q1, q1
    ee.vmul.s8 q2, q2, q3
    ee.vmul.s8 q1, q1, q3
    ee.vzip.8 q1, q2
    ee.vst.128.ip q1, a3, 16
    ee.vst.128.ip q2, a3, 16
    .endr
    addi a5, a5, -1
    bnez a5, .Lgroup
    retw
    .size pie_unpack4, . - pie_unpack4
