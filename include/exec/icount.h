/*
 * icount - Instruction Counter API
 * CPU timers state API
 *
 * Copyright 2020 SUSE LLC
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef EXEC_ICOUNT_H
#define EXEC_ICOUNT_H

/**
 * ICountMode: icount enablement state:
 *
 * @ICOUNT_DISABLED: Disabled - Do not count executed instructions.
 * @ICOUNT_PRECISE: Enabled - Fixed conversion of insn to ns via "shift" option
 * @ICOUNT_ADAPTATIVE: Enabled - Runtime adaptive algorithm to compute shift
 */
typedef enum {
    ICOUNT_DISABLED = 0,
    ICOUNT_PRECISE,
    ICOUNT_ADAPTATIVE,
} ICountMode;

#ifdef CONFIG_TCG
extern ICountMode use_icount;
#define icount_enabled() (use_icount)
#else
#define icount_enabled() ICOUNT_DISABLED
#endif

/* Protect the CONFIG_USER_ONLY test vs poisoning. */
#if defined(COMPILING_PER_TARGET) || defined(COMPILING_SYSTEM_VS_USER)
# ifdef CONFIG_USER_ONLY
#  undef  icount_enabled
#  define icount_enabled() ICOUNT_DISABLED
# endif
#endif

/*
 * Update the icount with the executed instructions. Called by
 * cpus-tcg vCPU thread so the main-loop can see time has moved forward.
 */
void icount_update(CPUState *cpu);

/* get raw icount value */
int64_t icount_get_raw(void);

/* return the virtual CPU time in ns, based on the instruction counter. */
int64_t icount_get(void);
/*
 * convert an instruction counter value to ns, based on the icount shift.
 * This shift is set as a fixed value with the icount "shift" option
 * (precise mode), or it is constantly approximated and corrected at
 * runtime in adaptive mode.
 */
int64_t icount_to_ns(int64_t icount);

/**
 * icount_configure: configure the icount options, including "shift"
 * @opts: Options to parse
 * @errp: pointer to a NULL-initialized error object
 *
 * Return: true on success, else false setting @errp with error
 */
bool icount_configure(QemuOpts *opts, Error **errp);

/* used by tcg vcpu thread to calc icount budget */
int64_t icount_round(int64_t count);

/* if the CPUs are idle, start accounting real time to virtual clock. */
void icount_start_warp_timer(void);

/*
 * xemu lockstep (property nowarp-debug of the xbox-lockstep device): a debugger stop does not
 * move the virtual clock. No warp to the next timer deadline while a CPU is stopped for the
 * debugger, and the vCPU thread of a stopped VM does not turn the virtual clock back on (its
 * timers would fire during the stop): guest time then comes from the instructions run.
 */
extern bool icount_nowarp_debug;

/*
 * xemu lockstep controller: called by the vCPU thread, the main lock held, when execution stops
 * with EXCP_DEBUG; returns true if the stop was the controller's (no VM stop follows).
 */
extern bool (*tcg_lockstep_debug_hook)(CPUState *cpu);

/*
 * xemu lockstep controller (warp=python): what the main loop does when a debugger stop leaves
 * every CPU idle (icount_start_warp_timer): the virtual clock moves to the next timer deadline;
 * then, if @run_timers, the timers due run, as after a stop of a continue (after a single step
 * with SSTEP_NOTIMER the virtual clock is off and they run when the CPU goes on).
 */
void icount_lockstep_warp(bool run_timers);

/*
 * xemu lockstep controller (fixed clock): move the virtual clock towards @target_ns, to the next
 * timer deadline at most, and run the timers due. Returns true once the clock has reached it.
 */
bool icount_lockstep_jump(int64_t target_ns);
void icount_account_warp_timer(void);
void icount_notify_exit(void);

#endif /* EXEC_ICOUNT_H */
