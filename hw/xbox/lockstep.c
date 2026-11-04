/*
 * xemu lockstep: controls for a harness that drives the guest one frame at a time
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 */

#include "qemu/osdep.h"
#include "qapi/error.h"
#include "qapi/visitor.h"
#include "qemu/atomic.h"
#include "hw/qdev-core.h"
#include "hw/core/cpu.h"
#include "exec/icount.h"
#include "qemu/main-loop.h"
#include "qemu/timer.h"
#include "qemu/host-utils.h"
#include "qemu/error-report.h"
#include "system/runstate.h"
#include "system/ioport.h"
#include "hw/xbox/nv2a/nv2a.h"
#include "hw/pci/pci.h"
#include "hw/xbox/mcpx/apu/apu.h"

#define TYPE_XBOX_LOCKSTEP "xbox-lockstep"

#define LOCKSTEP_MAX_SITES 16
#define LOCKSTEP_DRAIN_TIMEOUT_NS (300 * NANOSECONDS_PER_SECOND)

/*
 * The GPU part of the FFNY lockstep driver (ffny-re harness/lockstep.py, wt/f2b 72a38e7), run in
 * the vCPU thread at the controller's own breakpoints (BP_LOCKSTEP), without stopping the VM:
 * - a write site (D3D's PUT writes, and its writes that let the GPU go on): the guest executes the
 *   write as a single step that takes no interrupt and runs no timer, then the GPU is drained;
 * - a stop site (the return of D3D's interrupt handler): the GPU is drained, then the guest
 *   executes the instruction as such a single step (the driver's step off its breakpoint).
 * A drain waits, the main lock released, until the GPU is done or waits for the guest
 * (nv2a_lockstep_drain_state). warp=python also does what QEMU's main loop did at each of the
 * driver's debugger stops (the breakpoint's and the single step's): icount_lockstep_warp.
 */
typedef enum { STEP_NONE, STEP_WRITE, STEP_STOP, STEP_PLAIN } LockstepStep;

/*
 * The audio part (audio-config, audio-tick): the frame-start sequence of the driver's _run_frame
 * before the tick runs (tick_audio and the settle after it), and DirectSound's frame lending. At
 * the frame start the driver clears its breakpoint there, sets audio-tick (the sequence begins in
 * the setter, the guest stopped) and continues; the sequence goes on in the vCPU thread as the
 * driver's: the APU's granted frames rendered with the guest stopped (a settle hold when a
 * frame waits for the guest's handler), the audio thread's passes, the worker's, the settle; each
 * hold as the driver's _hold (the main thread parked in its stub, the guest run until the hold's
 * event, then back to the frame start). The sequence ends at the frame start with a debugger stop,
 * as the driver's last hold did. The driver's stops on the way (each hold's event, its returns to
 * the frame start, DirectSound's spins) get its warps and its frame lending.
 */
enum { SEQ_APU, SEQ_AUDIO, SEQ_WORKER, SEQ_SETTLE, SEQ_END };
enum { HOLD_NONE, HOLD_AUDIO, HOLD_WORKER, HOLD_SETTLE, HOLD_VBLANK };

/*
 * The fixed clock (clock-base, clock-period, clock-wait): guest time no longer moves at debugger
 * stops (nowarp-debug, warp=none); at the end of each frame the guest waits for the vblank, as on
 * the console: the clock goes to base + N periods (N ticks run since clock-base), the main thread
 * parked as in a hold, the other threads and the interrupts running. Whenever every other thread
 * waits (the settle stub's wait loop), the clock moves to the next timer deadline, the boundary at
 * most, and the timers due run; at the boundary the main thread goes back to the frame start. A
 * frame whose own run already passed the boundary waits for nothing: an overrun, counted and
 * logged.
 */

/*
 * Preemption (preempt-config, the driver's FFNY_PREEMPT): the driver's settle stub arms a guest
 * kernel timer at each hold, whose DPC raises the parked main thread's priority above the other
 * threads' (as the console's vblank wake, with its boost, lets it in before a worker of its own
 * priority) and sets the cell `boosted`; the guest's clock, not the host's, decides when. For the
 * vblank wait the controller writes the timer's due time into the cell `vdue` (relative, in 100 ns
 * units: the boundary and a millisecond, the guest's timer resolution), so that the main thread
 * comes back at the boundary even while another thread runs. The holds that end where another
 * thread arrives (the audio request worker's, whose thread a busy worker of a higher priority
 * keeps out) also end where the main thread arrives once let in: a breakpoint at the stub's
 * `site`, an instruction of its wait loop that it runs only once let in (a breakpoint on the loop
 * itself stopped the guest at each of its turns while the main thread waited unboosted). Without
 * preempt-config nothing of this is done.
 *
 * The vblanks of a frame's run (clock-vblanks "N", set at the frame start before the guest runs
 * the frame, N the ticks run once it has; "0" at the next frame start): a timer on the guest's
 * clock raises the vblank at the frame's boundary (base + N periods) and at each boundary after,
 * as long as the frame runs, as the console's vblank comes whatever the frame does. A frame that
 * ends before its boundary gets none from it (its vblank comes at the frame start, as before); a
 * frame that starts past it (the clock behind after an overrun) gets the boundaries after its
 * start, not those behind it (raised at once, they made a burst of vblanks at the frame start).
 */

typedef struct XboxLockstepState {
    DeviceState parent_obj;
    bool gpu_enabled;
    bool warp_python;
    bool log_enabled;
    int n_writes, n_stops;
    vaddr writes[LOCKSTEP_MAX_SITES], stops[LOCKSTEP_MAX_SITES];
    LockstepStep stepping;
    GString *log;
    uint64_t kicks, drains;

    /* audio-config */
    bool audio;
    vaddr ftc, quiet_stub, quiet_hold, quiet_done, quiet_old, quiet_waits;
    vaddr a_grant, a_done, a_sleeps, w_grant, w_done, w_sleeps;
    vaddr need, need_addr, need_site;
    uint8_t quiet_code[128], quiet_jmp[8];
    int quiet_code_len, quiet_jmp_len;
    int n_spins;
    vaddr spins[LOCKSTEP_MAX_SITES];
    int spin_kind[LOCKSTEP_MAX_SITES];
    unsigned frames_per_tick, audio_hz, worker_hz;
    char *audio_config;
    /* the sequence */
    bool active;
    int seq, hold;
    bool returning, apu_granted, settle_after;
    vaddr event;
    uint32_t done0, k;
    uint8_t ftc_bytes[8];
    unsigned grant, k_audio, k_worker;
    uint64_t borrowed;
    uint64_t holds_audio, holds_worker, holds_settle, apu_guest_waits, lent, old_nonzero;
    /* the fixed clock */
    int64_t clock_base, clock_target;
    uint64_t period_num, period_den;    /* the period in ns: num / den */
    uint64_t holds_vblank, overruns, jumps;
    int64_t overrun_max;
    char clock_status[64];
    /* preemption */
    bool preempt;
    vaddr vdue, boosted, preempt_site;
    char *preempt_config;
    uint64_t preempt_cuts;
    /* vblanks at the boundaries inside a frame's run */
    QEMUTimer *run_vblank_timer;
    uint64_t run_vblank_k;              /* the boundary the timer is set to: base + k periods */
    int64_t run_vblank_at;
    uint64_t run_vblanks;
    /* where the controller's time goes (host ns) */
    int64_t t_drain, t_step, t_apu, step_started;
    uint64_t steps;
    /* the pending step: where it began, the instruction count then; debug exits before it ran */
    vaddr step_pc;
    int64_t step_icount;
    uint64_t spurious;
} XboxLockstepState;

static XboxLockstepState *lockstep;

static uint32_t lockstep_rd(CPUState *cpu, vaddr addr)
{
    uint8_t b[4] = { 0 };
    cpu_memory_rw_debug(cpu, addr, b, 4, false);
    return ldl_le_p(b);
}

static void lockstep_wr(CPUState *cpu, vaddr addr, uint32_t value)
{
    uint8_t b[4];
    stl_le_p(b, value);
    cpu_memory_rw_debug(cpu, addr, b, 4, true);
}

static bool lockstep_in(const vaddr *sites, int n, vaddr pc)
{
    for (int i = 0; i < n; i++) {
        if (sites[i] == pc) {
            return true;
        }
    }
    return false;
}

static void lockstep_drain(XboxLockstepState *s)
{
    uint32_t rec[9];
    int64_t start = get_clock_realtime();
    int64_t deadline = start + LOCKSTEP_DRAIN_TIMEOUT_NS;
    int st;

    bool told = false;
    while ((st = nv2a_lockstep_drain_state(rec)) < 0) {
        if (get_clock_realtime() > deadline) {
            error_report("xbox-lockstep: the GPU did not finish within 300 s");
            break;
        }
        if (!told && get_clock_realtime() > start + 10 * NANOSECONDS_PER_SECOND) {
            told = true;
            warn_report("xbox-lockstep: a drain waits for 10 s: GET %x PUT %x empty %x fifo %x PMC %x "
                        "PGRAPH %x FIFO access %x PUSH0 %x DMA_PUSH %x, guest at %" VADDR_PRIx
                        " (step %d from %" VADDR_PRIx ", icount %" PRId64 " then, %" PRId64 " now)",
                        rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6], rec[7], rec[8],
                        first_cpu->cc->get_pc(first_cpu), s->stepping, s->step_pc,
                        s->step_icount, icount_get_raw());
        }
        bql_unlock();               /* the GPU's thread takes it to raise its interrupts */
        g_usleep(100);
        bql_lock();
    }
    s->drains++;
    s->t_drain += get_clock_realtime() - start;
    if (s->log_enabled) {
        nv2a_lockstep_drain_state(rec);
        g_string_append_printf(s->log, "D %d %x %x %x %x %x %x\n", st, rec[0], rec[1], rec[2],
                               rec[3], rec[4], rec[5]);
    }
}

/* log-enable: a stop where the driver had a debugger stop, as its trace read it */
static void lockstep_log_stop(XboxLockstepState *s, vaddr pc)
{
    if (s->log_enabled) {
        g_string_append_printf(s->log, "S %" VADDR_PRIx " %" PRId64 " %u\n", pc, icount_get_raw(),
                               cpu_inl(0x8008));
    }
}

static void lockstep_step(XboxLockstepState *s, CPUState *cpu, LockstepStep kind)
{
    s->stepping = kind;
    s->steps++;
    s->step_started = get_clock_realtime();
    s->step_pc = cpu->cc->get_pc(cpu);
    s->step_icount = icount_get_raw();
    cpu_single_step(cpu, SSTEP_ENABLE | SSTEP_NOIRQ | SSTEP_NOTIMER);
}

static void lockstep_warp(XboxLockstepState *s, bool run_timers)
{
    if (s->warp_python) {
        icount_lockstep_warp(run_timers);
    }
}

static void lockstep_bp(CPUState *cpu, vaddr addr, bool on)
{
    cpu_breakpoint_remove(cpu, addr, BP_LOCKSTEP);
    if (on) {
        cpu_breakpoint_insert(cpu, addr, BP_LOCKSTEP, NULL);
    }
}

static bool lockstep_spinning(XboxLockstepState *s, CPUState *cpu, uint32_t site)
{
    if (site >= (uint32_t)s->n_spins) {
        return true;
    }
    uint32_t v = lockstep_rd(cpu, lockstep_rd(cpu, s->need_addr));
    return s->spin_kind[site] ? (v & 0x100000) != 0 : v != 0;
}

/* The driver's _on_stop for DirectSound's spins: frames lent (borrowed from the next ticks' audio)
 * while the spin's test fails, rendered with the guest frozen, until a frame waits for the guest. */
static void lockstep_lend(XboxLockstepState *s, CPUState *cpu)
{
    if (!s->audio || lockstep_rd(cpu, s->need) != 1) {
        return;
    }
    uint32_t site = lockstep_rd(cpu, s->need_site);
    unsigned lent = 0;
    while (lockstep_spinning(s, cpu, site)) {
        if (lent == 200) {
            error_report("xbox-lockstep: a DirectSound spin still waits after 200 lent frames");
            break;
        }
        unsigned add = 0;
        if (mcpx_apu_lockstep_frames() == 0) {
            add = 1;
            lent++;
            s->borrowed++;
            s->lent++;
        }
        int64_t t = get_clock_realtime();
        int done = mcpx_apu_lockstep_render(add);
        s->t_apu += get_clock_realtime() - t;
        if (!done) {
            break;
        }
    }
}

/* The driver's _hold, up to the guest's run: the main thread parked in its stub. */
static void lockstep_hold_start(XboxLockstepState *s, CPUState *cpu, int kind, vaddr event,
                                uint32_t done0, uint32_t k)
{
    uint8_t code[128];
    cpu_memory_rw_debug(cpu, s->quiet_stub, code, s->quiet_code_len, false);
    if (memcmp(code, s->quiet_code, s->quiet_code_len)) {
        cpu_memory_rw_debug(cpu, s->quiet_stub, s->quiet_code, s->quiet_code_len, true);
    }
    cpu_memory_rw_debug(cpu, s->ftc, s->ftc_bytes, s->quiet_jmp_len, false);
    lockstep_wr(cpu, s->quiet_hold, 1);
    cpu_memory_rw_debug(cpu, s->ftc, s->quiet_jmp, s->quiet_jmp_len, true);
    lockstep_bp(cpu, s->ftc, false);
    lockstep_bp(cpu, event, true);
    if (s->preempt && kind == HOLD_VBLANK) {    /* the boundary and 1 ms, in 100 ns, relative */
        int64_t left = s->clock_target - qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
        int64_t due = -((MAX(left, 0) + 99) / 100 + 10000);
        lockstep_wr(cpu, s->vdue, (uint32_t)due);
        lockstep_wr(cpu, s->vdue + 4, (uint32_t)((uint64_t)due >> 32));
    }
    if (s->preempt && kind == HOLD_WORKER) {
        lockstep_bp(cpu, s->preempt_site, true);
    }
    s->hold = kind;
    s->event = event;
    s->done0 = done0;
    s->k = k;
    s->returning = false;
}

static bool lockstep_hold_done(XboxLockstepState *s, CPUState *cpu)
{
    switch (s->hold) {
    case HOLD_AUDIO:
        return lockstep_rd(cpu, s->a_done) == s->done0 + s->k;
    case HOLD_WORKER:
        return lockstep_rd(cpu, s->w_done) == s->done0 + s->k;
    case HOLD_VBLANK:
        return qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) >= s->clock_target;
    default:
        return lockstep_rd(cpu, s->quiet_done) != s->done0;
    }
}

/* The end of the driver's _hold: the main thread goes back to the frame start. */
static void lockstep_hold_finish(XboxLockstepState *s, CPUState *cpu)
{
    lockstep_bp(cpu, s->event, false);
    if (s->preempt && s->hold == HOLD_WORKER) {
        lockstep_bp(cpu, s->preempt_site, false);
    }
    cpu_memory_rw_debug(cpu, s->ftc, s->ftc_bytes, s->quiet_jmp_len, true);
    lockstep_bp(cpu, s->ftc, true);
    if (lockstep_rd(cpu, s->quiet_old) != 0) {
        s->old_nonzero++;
    }
    lockstep_wr(cpu, s->quiet_old, 0);
    lockstep_wr(cpu, s->quiet_hold, 0);
    s->returning = true;
    if (s->hold == HOLD_AUDIO) {
        s->holds_audio++;
    } else if (s->hold == HOLD_WORKER) {
        s->holds_worker++;
    } else if (s->hold == HOLD_VBLANK) {
        s->holds_vblank++;
    } else {
        s->holds_settle++;
    }
}

/* The sequence with the guest frozen at the frame start: true when a hold starts (the guest goes
 * on), false at its end. */
static bool lockstep_advance(XboxLockstepState *s, CPUState *cpu)
{
    for (;;) {
        switch (s->seq) {
        case SEQ_APU:
            if (s->grant) {
                unsigned add = s->apu_granted ? 0 : s->grant;
                s->apu_granted = true;
                int64_t t = get_clock_realtime();
                int done = mcpx_apu_lockstep_render(add);
                s->t_apu += get_clock_realtime() - t;
                if (!done) {
                    s->apu_guest_waits++;   /* its handler runs, the threads settle */
                    lockstep_hold_start(s, cpu, HOLD_SETTLE, s->quiet_waits,
                                        lockstep_rd(cpu, s->quiet_done), 0);
                    return true;
                }
            }
            s->seq = SEQ_AUDIO;
            continue;
        case SEQ_AUDIO: {
            uint32_t done = lockstep_rd(cpu, s->a_done);
            lockstep_wr(cpu, s->a_grant, s->k_audio);
            s->seq = SEQ_WORKER;
            lockstep_hold_start(s, cpu, HOLD_AUDIO, s->a_sleeps, done, s->k_audio);
            return true;
        }
        case SEQ_WORKER: {
            uint32_t done = lockstep_rd(cpu, s->w_done);
            s->seq = SEQ_SETTLE;
            if (done) {
                lockstep_wr(cpu, s->w_grant, s->k_worker);
                lockstep_hold_start(s, cpu, HOLD_WORKER, s->w_sleeps, done, s->k_worker);
                return true;
            }
            continue;
        }
        case SEQ_SETTLE:
            s->seq = SEQ_END;
            if (s->settle_after) {
                lockstep_hold_start(s, cpu, HOLD_SETTLE, s->quiet_waits,
                                    lockstep_rd(cpu, s->quiet_done), 0);
                return true;
            }
            continue;
        default:
            return false;
        }
    }
}

/* Back at the frame start after a hold: does the sequence end here (no other hold to run)? */
static bool lockstep_ends(XboxLockstepState *s, CPUState *cpu)
{
    switch (s->seq) {
    case SEQ_END:
        return true;
    case SEQ_SETTLE:
        return !s->settle_after;
    case SEQ_WORKER:
        return !lockstep_rd(cpu, s->w_done) && !s->settle_after;
    default:
        return false;
    }
}

static bool lockstep_debug(CPUState *cpu)
{
    XboxLockstepState *s = lockstep;

    if (!s || cpu->watchpoint_hit) {
        if (s && s->stepping != STEP_NONE) {
            warn_report("xbox-lockstep: a watchpoint stop with the step (kind %d at %" VADDR_PRIx
                        ") pending", s->stepping, s->step_pc);
        }
        return false;
    }
    if (s->stepping != STEP_NONE) {         /* the controller's single step is done */
        LockstepStep kind = s->stepping;
        if (icount_get_raw() == s->step_icount && cpu->cc->get_pc(cpu) == s->step_pc) {
            /* a debug exit before the step ran (measured: at kicks, at the handler's return,
             * with no watchpoint hit and no interrupt left): the step is still to come. Taken
             * for its end, it drained the GPU before D3D's write: at the write that gives the
             * FIFO its access back, a drain that never ends (the KO lane's hangs). */
            s->spurious++;
            return true;
        }
        s->stepping = STEP_NONE;
        s->t_step += get_clock_realtime() - s->step_started;
        cpu_single_step(cpu, 0);
        lockstep_warp(s, false);
        if (kind == STEP_WRITE) {
            lockstep_drain(s);
        }
        return true;
    }
    if (cpu->singlestep_enabled) {          /* the debugger's single step */
        return false;
    }
    vaddr pc = cpu->cc->get_pc(cpu);
    if (s->gpu_enabled) {
        bool write = lockstep_in(s->writes, s->n_writes, pc);
        if (write || lockstep_in(s->stops, s->n_stops, pc)) {
            lockstep_warp(s, true);
            lockstep_log_stop(s, pc);
            if (write) {
                s->kicks++;
                lockstep_step(s, cpu, STEP_WRITE);
            } else {
                lockstep_drain(s);
                lockstep_step(s, cpu, STEP_STOP);
            }
            return true;
        }
    }
    if (s->active && pc == s->ftc) {
        if (s->hold != HOLD_NONE) {         /* back from a hold: the driver stopped here */
            s->hold = HOLD_NONE;
            if (lockstep_ends(s, cpu)) {
                s->active = false;          /* its last stop, the debugger's: the driver goes on */
                lockstep_bp(cpu, s->ftc, false);
                return false;
            }
            lockstep_warp(s, true);
            lockstep_log_stop(s, pc);
        }
        if (!lockstep_advance(s, cpu)) {    /* (only without any hold) */
            s->active = false;
            lockstep_bp(cpu, s->ftc, false);
            return false;
        }
        return true;
    }
    if (s->preempt && s->hold == HOLD_WORKER && !s->returning && pc == s->preempt_site) {
        lockstep_warp(s, true);             /* the main thread let in, in the stub's wait loop: */
        lockstep_log_stop(s, pc);           /* the hold ends here */
        s->preempt_cuts++;
        lockstep_hold_finish(s, cpu);
        return true;
    }
    if (s->hold != HOLD_NONE && !s->returning && pc == s->event) {
        lockstep_warp(s, true);             /* the driver's stop at the hold's event */
        lockstep_log_stop(s, pc);
        lockstep_lend(s, cpu);
        if (lockstep_hold_done(s, cpu)) {
            lockstep_hold_finish(s, cpu);   /* its breakpoint cleared: no step off it */
        } else {
            if (s->hold == HOLD_VBLANK) {   /* every other thread waits: time goes on */
                icount_lockstep_jump(s->clock_target);
                s->jumps++;
            }
            lockstep_step(s, cpu, STEP_PLAIN);
        }
        return true;
    }
    if (s->audio && lockstep_in(s->spins, s->n_spins, pc)) {
        lockstep_warp(s, true);             /* the driver's stop at a DirectSound spin */
        lockstep_log_stop(s, pc);
        lockstep_lend(s, cpu);
        lockstep_step(s, cpu, STEP_PLAIN);
        return true;
    }
    return false;
}

static void lockstep_arm(XboxLockstepState *s, bool on)
{
    CPUState *cpu;

    CPU_FOREACH(cpu) {
        cpu_breakpoint_remove_all(cpu, BP_LOCKSTEP);
        for (int i = 0; s->gpu_enabled && i < s->n_writes; i++) {
            cpu_breakpoint_insert(cpu, s->writes[i], BP_LOCKSTEP, NULL);
        }
        for (int i = 0; s->gpu_enabled && i < s->n_stops; i++) {
            cpu_breakpoint_insert(cpu, s->stops[i], BP_LOCKSTEP, NULL);
        }
        for (int i = 0; s->audio && i < s->n_spins; i++) {
            cpu_breakpoint_insert(cpu, s->spins[i], BP_LOCKSTEP, NULL);
        }
        if (s->active && (s->hold == HOLD_NONE || s->returning)) {
            cpu_breakpoint_insert(cpu, s->ftc, BP_LOCKSTEP, NULL);
        }
        if (s->hold != HOLD_NONE && !s->returning) {
            cpu_breakpoint_insert(cpu, s->event, BP_LOCKSTEP, NULL);
        }
        if (s->preempt && s->hold == HOLD_WORKER && !s->returning) {
            cpu_breakpoint_insert(cpu, s->preempt_site, BP_LOCKSTEP, NULL);
        }
    }
}

static int lockstep_parse(const char *value, vaddr *sites, Error **errp)
{
    int n = 0;
    g_auto(GStrv) parts = g_strsplit(value, ",", -1);

    for (int i = 0; parts[i]; i++) {
        if (!*parts[i]) {
            continue;
        }
        if (n == LOCKSTEP_MAX_SITES) {
            error_setg(errp, "too many sites");
            return -1;
        }
        sites[n++] = g_ascii_strtoull(parts[i], NULL, 0);
    }
    return n;
}

static char *lockstep_format(const vaddr *sites, int n)
{
    GString *out = g_string_new("");
    for (int i = 0; i < n; i++) {
        g_string_append_printf(out, "%s0x%" VADDR_PRIx, i ? "," : "", sites[i]);
    }
    return g_string_free(out, false);
}

/* nowarp-debug: a debugger stop does not move the guest's clock (see exec/icount.h). */
static void xbox_lockstep_get_nowarp(Object *obj, Visitor *v, const char *name, void *opaque,
                                     Error **errp)
{
    bool value = qatomic_read(&icount_nowarp_debug);
    visit_type_bool(v, name, &value, errp);
}

static void xbox_lockstep_set_nowarp(Object *obj, Visitor *v, const char *name, void *opaque,
                                     Error **errp)
{
    bool value;
    if (visit_type_bool(v, name, &value, errp)) {
        qatomic_set(&icount_nowarp_debug, value);
    }
}

static bool lockstep_stopped(Error **errp)
{
    if (runstate_is_running()) {
        error_setg(errp, "xbox-lockstep: change the GPU sites with the VM stopped");
        return false;
    }
    return true;
}

static char *xbox_lockstep_get_writes(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return lockstep_format(s->writes, s->n_writes);
}

static void xbox_lockstep_set_writes(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    int n;
    if (lockstep_stopped(errp) && (n = lockstep_parse(value, s->writes, errp)) >= 0) {
        s->n_writes = n;
        lockstep_arm(s, s->gpu_enabled);
    }
}

static char *xbox_lockstep_get_stops(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return lockstep_format(s->stops, s->n_stops);
}

static void xbox_lockstep_set_stops(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    int n;
    if (lockstep_stopped(errp) && (n = lockstep_parse(value, s->stops, errp)) >= 0) {
        s->n_stops = n;
        lockstep_arm(s, s->gpu_enabled);
    }
}

static bool xbox_lockstep_get_gpu(Object *obj, Error **errp)
{
    return ((XboxLockstepState *)obj)->gpu_enabled;
}

static void xbox_lockstep_set_gpu(Object *obj, bool value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    if (lockstep_stopped(errp)) {
        s->gpu_enabled = value;
        s->stepping = STEP_NONE;
        lockstep_arm(s, value);
    }
}

static char *xbox_lockstep_get_warp(Object *obj, Error **errp)
{
    return g_strdup(((XboxLockstepState *)obj)->warp_python ? "python" : "none");
}

static void xbox_lockstep_set_warp(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    if (!strcmp(value, "python") || !strcmp(value, "none")) {
        s->warp_python = !strcmp(value, "python");
    } else {
        error_setg(errp, "xbox-lockstep: warp is python or none");
    }
}

static bool xbox_lockstep_get_log_enabled(Object *obj, Error **errp)
{
    return ((XboxLockstepState *)obj)->log_enabled;
}

static void xbox_lockstep_set_log_enabled(Object *obj, bool value, Error **errp)
{
    ((XboxLockstepState *)obj)->log_enabled = value;
}

/* Reading returns the events logged since the last read (S: a stop at a site, with its EIP,
 * QEMU's instruction count and the ACPI PM timer; D: a drain, with its state and the GPU's) and
 * clears them. */
static char *xbox_lockstep_get_log(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    char *out = g_strdup(s->log->str);
    g_string_truncate(s->log, 0);
    return out;
}

static int lockstep_hex(const char *hex, uint8_t *out, int max)
{
    int n = strlen(hex) / 2;
    if (n > max) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        char b[3] = { hex[2 * i], hex[2 * i + 1], 0 };
        out[i] = strtoul(b, NULL, 16);
    }
    return n;
}

/*
 * audio-config: the driver's addresses and constants, "key=value" words: ftc (its frame start),
 * quiet_stub, quiet_code (hex), quiet_jmp (hex), quiet_hold, quiet_done, quiet_old, quiet_waits
 * (its settle stub), a_grant, a_done, a_sleeps (the audio thread's cave), w_grant, w_done,
 * w_sleeps (the worker's), need, need_addr, need_site (DirectSound's spin stubs' cells), spins
 * (addr:kind,... in the stubs' order; kind 0: spins while the word is not 0, 1: while bit 20 is
 * set), frames, audio_hz, worker_hz. Setting it (the VM stopped) arms the spins and clears the
 * frames borrowed, as the driver's attach does.
 */
static void xbox_lockstep_set_audio_config(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    if (!lockstep_stopped(errp)) {
        return;
    }
    g_auto(GStrv) words = g_strsplit_set(value, " \t\n", -1);
    for (int i = 0; words[i]; i++) {
        char *eq = strchr(words[i], '=');
        if (!eq) {
            continue;
        }
        *eq = 0;
        const char *k = words[i], *v = eq + 1;
        uint64_t n = g_ascii_strtoull(v, NULL, 0);
        if (!strcmp(k, "ftc")) s->ftc = n;
        else if (!strcmp(k, "quiet_stub")) s->quiet_stub = n;
        else if (!strcmp(k, "quiet_code")) s->quiet_code_len = lockstep_hex(v, s->quiet_code, 128);
        else if (!strcmp(k, "quiet_jmp")) s->quiet_jmp_len = lockstep_hex(v, s->quiet_jmp, 8);
        else if (!strcmp(k, "quiet_hold")) s->quiet_hold = n;
        else if (!strcmp(k, "quiet_done")) s->quiet_done = n;
        else if (!strcmp(k, "quiet_old")) s->quiet_old = n;
        else if (!strcmp(k, "quiet_waits")) s->quiet_waits = n;
        else if (!strcmp(k, "a_grant")) s->a_grant = n;
        else if (!strcmp(k, "a_done")) s->a_done = n;
        else if (!strcmp(k, "a_sleeps")) s->a_sleeps = n;
        else if (!strcmp(k, "w_grant")) s->w_grant = n;
        else if (!strcmp(k, "w_done")) s->w_done = n;
        else if (!strcmp(k, "w_sleeps")) s->w_sleeps = n;
        else if (!strcmp(k, "need")) s->need = n;
        else if (!strcmp(k, "need_addr")) s->need_addr = n;
        else if (!strcmp(k, "need_site")) s->need_site = n;
        else if (!strcmp(k, "frames")) s->frames_per_tick = n;
        else if (!strcmp(k, "audio_hz")) s->audio_hz = n;
        else if (!strcmp(k, "worker_hz")) s->worker_hz = n;
        else if (!strcmp(k, "spins")) {
            g_auto(GStrv) sites = g_strsplit(v, ",", -1);
            s->n_spins = 0;
            for (int j = 0; sites[j] && s->n_spins < LOCKSTEP_MAX_SITES; j++) {
                char *colon = strchr(sites[j], ':');
                s->spins[s->n_spins] = g_ascii_strtoull(sites[j], NULL, 0);
                s->spin_kind[s->n_spins++] = colon ? atoi(colon + 1) : 0;
            }
        }
    }
    if (s->quiet_code_len <= 0 || s->quiet_jmp_len <= 0 || !s->ftc || !s->frames_per_tick) {
        error_setg(errp, "xbox-lockstep: audio-config is missing values");
        s->audio = false;
        return;
    }
    g_free(s->audio_config);
    s->audio_config = g_strdup(value);
    s->audio = true;
    s->borrowed = 0;
    s->active = false;
    s->hold = HOLD_NONE;
    lockstep_arm(s, true);
}

static char *xbox_lockstep_get_audio_config(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return g_strdup(s->audio_config ? s->audio_config : "");
}

/* audio-tick "n t0 settle": the frame-start sequence for a frame of n ticks, t0 ticks run before,
 * settle 1 for the settle after the audio; set with the guest stopped at the frame start (the
 * driver's breakpoint there cleared), it begins at once and goes on as the guest runs, to end at
 * the frame start with a debugger stop. */
static void xbox_lockstep_set_audio_tick(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    unsigned n = 0, settle = 0;
    unsigned long long t0 = 0;
    if (!lockstep_stopped(errp)) {
        return;
    }
    if (!s->audio || sscanf(value, "%u %llu %u", &n, &t0, &settle) != 3 || !n) {
        error_setg(errp, "xbox-lockstep: audio-tick needs audio-config and \"n t0 settle\"");
        return;
    }
    unsigned long long t1 = t0 + n;
    unsigned frames = s->frames_per_tick * n;
    unsigned grant = frames - MIN(s->borrowed, (uint64_t)frames);
    s->borrowed -= frames - grant;
    s->grant = grant;
    s->k_audio = (s->audio_hz * t1) / 60 - (s->audio_hz * t0) / 60;
    s->k_worker = (s->worker_hz * t1) / 60 - (s->worker_hz * t0) / 60;
    s->settle_after = settle;
    s->seq = SEQ_APU;
    s->apu_granted = false;
    s->hold = HOLD_NONE;
    s->returning = false;
    s->active = true;
    /* the guest stopped at the frame start, as the driver began there: the APU's frames and the
     * first hold's set-up now, before the guest goes on (it then takes its pending interrupts
     * first, as it did after the driver's continue) */
    if (!lockstep_advance(s, first_cpu)) {
        s->active = false;
    }
}

static char *xbox_lockstep_get_audio_tick(Object *obj, Error **errp)
{
    return g_strdup(((XboxLockstepState *)obj)->active ? "running" : "");
}

/* audio-stats: holds of the audio thread, of the worker, settles; frames that waited for the
 * guest's handler; frames lent; frames borrowed now; returns from holds with a priority left */
static char *xbox_lockstep_get_audio_stats(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return g_strdup_printf("%" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                           " %" PRIu64, s->holds_audio, s->holds_worker, s->holds_settle,
                           s->apu_guest_waits, s->lent, s->borrowed, s->old_nonzero);
}

/* clock-period "num/den": the vblank period in ns (num / den); clock-base: set (any value) at the
 * frame start where the fixed clock starts counting (after a restore): its value now */
static void xbox_lockstep_set_period(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    unsigned long long num = 0, den = 0;
    if (sscanf(value, "%llu/%llu", &num, &den) != 2 || !num || !den || num > UINT32_MAX ||
        den > UINT32_MAX) {
        error_setg(errp, "xbox-lockstep: clock-period is \"num/den\" (ns, 32-bit each)");
        return;
    }
    s->period_num = num;
    s->period_den = den;
}

static char *xbox_lockstep_get_period(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return g_strdup_printf("%" PRIu64 "/%" PRIu64, s->period_num, s->period_den);
}

static void xbox_lockstep_set_base(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    if (lockstep_stopped(errp)) {
        s->clock_base = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
    }
}

static char *xbox_lockstep_get_base(Object *obj, Error **errp)
{
    return g_strdup_printf("%" PRId64, ((XboxLockstepState *)obj)->clock_base);
}

/* clock-wait "N" (N ticks run since clock-base), set with the guest stopped at the frame start and
 * the driver's breakpoint there cleared: the vblank wait starts (clock-status "waiting": the
 * driver continues to the frame start) or the frame overran its boundary ("overrun <ns>") or is on
 * it already (""). */
static void xbox_lockstep_set_wait(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    unsigned long long n = 0;
    if (!lockstep_stopped(errp)) {
        return;
    }
    if (!s->audio || !s->period_den || sscanf(value, "%llu", &n) != 1) {
        error_setg(errp, "xbox-lockstep: clock-wait needs audio-config, clock-period and \"N\"");
        return;
    }
    s->clock_target = s->clock_base + (int64_t)muldiv64(n, (uint32_t)s->period_num,
                                                        (uint32_t)s->period_den);
    int64_t now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
    if (now > s->clock_target) {
        s->overruns++;
        s->overrun_max = MAX(s->overrun_max, now - s->clock_target);
        snprintf(s->clock_status, sizeof(s->clock_status), "overrun %" PRId64, now - s->clock_target);
        if (s->log_enabled) {
            g_string_append_printf(s->log, "O %llu %" PRId64 "\n", n, now - s->clock_target);
        }
        return;
    }
    if (now == s->clock_target) {
        s->clock_status[0] = 0;
        return;
    }
    s->active = true;
    s->seq = SEQ_END;
    s->hold = HOLD_NONE;
    s->returning = false;
    lockstep_hold_start(s, first_cpu, HOLD_VBLANK, s->quiet_waits, 0, 0);
    snprintf(s->clock_status, sizeof(s->clock_status), "waiting");
}

static char *xbox_lockstep_get_status(Object *obj, Error **errp)
{
    return g_strdup(((XboxLockstepState *)obj)->clock_status);
}

/* preempt-config "vdue=ADDR boosted=ADDR site=ADDR" (guest addresses of the settle stub's cells and
 * its let-in site, see Preemption above), or "" to switch it off; preempt-cuts: the holds the main
 * thread ended so */
static void xbox_lockstep_set_preempt(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    vaddr vdue = 0, boosted = 0, site = 0;
    if (!lockstep_stopped(errp)) {
        return;
    }
    g_auto(GStrv) words = g_strsplit_set(value, " \t\n", -1);
    for (int i = 0; words[i]; i++) {
        char *eq = strchr(words[i], '=');
        if (!eq) {
            continue;
        }
        *eq = 0;
        uint64_t n = g_ascii_strtoull(eq + 1, NULL, 0);
        if (!strcmp(words[i], "vdue")) vdue = n;
        else if (!strcmp(words[i], "boosted")) boosted = n;
        else if (!strcmp(words[i], "site")) site = n;
    }
    if (*value && (!vdue || !boosted || !site)) {
        error_setg(errp, "xbox-lockstep: preempt-config is \"vdue=ADDR boosted=ADDR site=ADDR\" or \"\"");
        return;
    }
    s->preempt = *value != 0;
    s->vdue = vdue;
    s->boosted = boosted;
    s->preempt_site = site;
    g_free(s->preempt_config);
    s->preempt_config = g_strdup(value);
    lockstep_arm(s, true);
}

static char *xbox_lockstep_get_preempt(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return g_strdup(s->preempt_config ? s->preempt_config : "");
}

static int64_t lockstep_boundary(XboxLockstepState *s, uint64_t k)
{
    return s->clock_base + (int64_t)muldiv64(k, (uint32_t)s->period_num, (uint32_t)s->period_den);
}

static void lockstep_run_vblank(void *opaque)
{
    XboxLockstepState *s = opaque;
    nv2a_lockstep_vblank();
    s->run_vblanks++;
    if (s->log_enabled) {
        g_string_append_printf(s->log, "V %" PRId64 "\n", s->run_vblank_at);
    }
    s->run_vblank_at = lockstep_boundary(s, ++s->run_vblank_k);
    timer_mod(s->run_vblank_timer, s->run_vblank_at);
}

/* clock-vblanks "N" or "0" (see the comment on Preemption above), set with the VM stopped */
static void xbox_lockstep_set_run_vblanks(Object *obj, const char *value, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    unsigned long long n = 0;
    if (!lockstep_stopped(errp)) {
        return;
    }
    if (!s->period_den || sscanf(value, "%llu", &n) != 1) {
        error_setg(errp, "xbox-lockstep: clock-vblanks needs clock-period and \"N\"");
        return;
    }
    if (!s->run_vblank_timer) {
        s->run_vblank_timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, lockstep_run_vblank, s);
    }
    timer_del(s->run_vblank_timer);
    if (n) {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
        uint64_t k = n;
        if (lockstep_boundary(s, k) <= now) {   /* past it: the first boundary after now */
            k = muldiv64(now - s->clock_base, (uint32_t)s->period_den, (uint32_t)s->period_num);
            while (lockstep_boundary(s, k) <= now) {
                k++;
            }
        }
        s->run_vblank_k = k;
        s->run_vblank_at = lockstep_boundary(s, k);
        timer_mod(s->run_vblank_timer, s->run_vblank_at);
    }
}

static char *xbox_lockstep_get_run_vblanks(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return g_strdup_printf("%" PRIu64, s->run_vblanks);
}

/* clock-stats: vblank waits, clock jumps in them, overruns, the largest overrun (ns) */
static char *xbox_lockstep_get_clock_stats(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return g_strdup_printf("%" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRId64, s->holds_vblank, s->jumps,
                           s->overruns, s->overrun_max);
}

/* times: host ns spent in GPU drains, in the controller's single steps, in APU renders; steps */
static char *xbox_lockstep_get_times(Object *obj, Error **errp)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    return g_strdup_printf("%" PRId64 " %" PRId64 " %" PRId64 " %" PRIu64 " %" PRIu64, s->t_drain,
                           s->t_step, s->t_apu, s->steps, s->drains);
}

static void xbox_lockstep_get_u64(Object *obj, Visitor *v, const char *name, void *opaque,
                                  Error **errp)
{
    uint64_t value = *(uint64_t *)((char *)obj + (uintptr_t)opaque);
    visit_type_uint64(v, name, &value, errp);
}

/* A VM stop (the debugger's) drops any single step (the GDB stub's state change): the controller's
 * pending step is set again when the VM goes on. */
static void lockstep_vm_change(void *opaque, bool running, RunState state)
{
    XboxLockstepState *s = opaque;
    if (running && s->stepping != STEP_NONE && first_cpu && !first_cpu->singlestep_enabled) {
        warn_report("xbox-lockstep: the VM stopped with the step (kind %d at %" VADDR_PRIx
                    ") pending: set again", s->stepping, s->step_pc);
        cpu_single_step(first_cpu, SSTEP_ENABLE | SSTEP_NOIRQ | SSTEP_NOTIMER);
    }
}

static void xbox_lockstep_init(Object *obj)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    s->warp_python = true;
    s->log = g_string_new("");
    lockstep = s;
    tcg_lockstep_debug_hook = lockstep_debug;
    qemu_add_vm_change_state_handler(lockstep_vm_change, s);
}

static void xbox_lockstep_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    dc->desc = "xemu lockstep harness controls";
    dc->user_creatable = false;
    object_class_property_add(klass, "nowarp-debug", "bool", xbox_lockstep_get_nowarp,
                              xbox_lockstep_set_nowarp, NULL, NULL);
    object_class_property_add_str(klass, "gpu-writes", xbox_lockstep_get_writes,
                                  xbox_lockstep_set_writes);
    object_class_property_add_str(klass, "gpu-stops", xbox_lockstep_get_stops,
                                  xbox_lockstep_set_stops);
    object_class_property_add_bool(klass, "gpu-enable", xbox_lockstep_get_gpu,
                                   xbox_lockstep_set_gpu);
    object_class_property_add_str(klass, "warp", xbox_lockstep_get_warp, xbox_lockstep_set_warp);
    object_class_property_add_bool(klass, "log-enable", xbox_lockstep_get_log_enabled,
                                   xbox_lockstep_set_log_enabled);
    object_class_property_add_str(klass, "log", xbox_lockstep_get_log, NULL);
    object_class_property_add_str(klass, "audio-config", xbox_lockstep_get_audio_config,
                                  xbox_lockstep_set_audio_config);
    object_class_property_add_str(klass, "audio-tick", xbox_lockstep_get_audio_tick,
                                  xbox_lockstep_set_audio_tick);
    object_class_property_add_str(klass, "audio-stats", xbox_lockstep_get_audio_stats, NULL);
    object_class_property_add_str(klass, "clock-period", xbox_lockstep_get_period,
                                  xbox_lockstep_set_period);
    object_class_property_add_str(klass, "clock-base", xbox_lockstep_get_base, xbox_lockstep_set_base);
    object_class_property_add_str(klass, "clock-wait", xbox_lockstep_get_status, xbox_lockstep_set_wait);
    object_class_property_add_str(klass, "clock-status", xbox_lockstep_get_status, NULL);
    object_class_property_add_str(klass, "clock-stats", xbox_lockstep_get_clock_stats, NULL);
    object_class_property_add_str(klass, "times", xbox_lockstep_get_times, NULL);
    object_class_property_add_str(klass, "preempt-config", xbox_lockstep_get_preempt,
                                  xbox_lockstep_set_preempt);
    object_class_property_add_str(klass, "clock-vblanks", xbox_lockstep_get_run_vblanks,
                                  xbox_lockstep_set_run_vblanks);
    object_class_property_add(klass, "preempt-cuts", "uint64", xbox_lockstep_get_u64, NULL, NULL,
                              (void *)offsetof(XboxLockstepState, preempt_cuts));
    object_class_property_add(klass, "kicks", "uint64", xbox_lockstep_get_u64, NULL, NULL,
                              (void *)offsetof(XboxLockstepState, kicks));
    object_class_property_add(klass, "drains", "uint64", xbox_lockstep_get_u64, NULL, NULL,
                              (void *)offsetof(XboxLockstepState, drains));
    object_class_property_add(klass, "spurious-steps", "uint64", xbox_lockstep_get_u64, NULL, NULL,
                              (void *)offsetof(XboxLockstepState, spurious));
}

static const TypeInfo xbox_lockstep_info = {
    .name = TYPE_XBOX_LOCKSTEP,
    .parent = TYPE_DEVICE,
    .instance_size = sizeof(XboxLockstepState),
    .instance_init = xbox_lockstep_init,
    .class_init = xbox_lockstep_class_init,
};

static void xbox_lockstep_register(void)
{
    type_register_static(&xbox_lockstep_info);
}

type_init(xbox_lockstep_register)
