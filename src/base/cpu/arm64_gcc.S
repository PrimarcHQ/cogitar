// AAPCS64 leaf functions, no arguments. Only the counter reads clobber x0 (result).
// Required for missing ACLE intrinsics, not a speed optimisation. See arm64.cpp.
.text
.p2align 2
.global cogitar_arm_yield
.hidden cogitar_arm_yield
.type cogitar_arm_yield, %function
cogitar_arm_yield:
    yield
    ret
.size cogitar_arm_yield, .-cogitar_arm_yield

#ifdef COGITAR_NEEDS_COUNTER_READS
.global cogitar_arm_counter
.hidden cogitar_arm_counter
.type cogitar_arm_counter, %function
cogitar_arm_counter:
    mrs x0, cntvct_el0
    ret
.size cogitar_arm_counter, .-cogitar_arm_counter

.global cogitar_arm_frequency
.hidden cogitar_arm_frequency
.type cogitar_arm_frequency, %function
cogitar_arm_frequency:
    mrs x0, cntfrq_el0
    ret
.size cogitar_arm_frequency, .-cogitar_arm_frequency
#endif

.section .note.GNU-stack,"",%progbits
