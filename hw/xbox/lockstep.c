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
#include "qemu/error-report.h"
#include "system/runstate.h"
#include "system/ioport.h"
#include "hw/xbox/nv2a/nv2a.h"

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
typedef enum { STEP_NONE, STEP_WRITE, STEP_STOP } LockstepStep;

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
} XboxLockstepState;

static XboxLockstepState *lockstep;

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
    uint32_t rec[6];
    int64_t deadline = get_clock_realtime() + LOCKSTEP_DRAIN_TIMEOUT_NS;
    int st;

    while ((st = nv2a_lockstep_drain_state(rec)) < 0) {
        if (get_clock_realtime() > deadline) {
            error_report("xbox-lockstep: the GPU did not finish within 300 s");
            break;
        }
        bql_unlock();               /* the GPU's thread takes it to raise its interrupts */
        g_usleep(100);
        bql_lock();
    }
    s->drains++;
    if (s->log_enabled) {
        nv2a_lockstep_drain_state(rec);
        g_string_append_printf(s->log, "D %d %x %x %x %x %x %x\n", st, rec[0], rec[1], rec[2],
                               rec[3], rec[4], rec[5]);
    }
}

static void lockstep_step(XboxLockstepState *s, CPUState *cpu, LockstepStep kind)
{
    s->stepping = kind;
    cpu_single_step(cpu, SSTEP_ENABLE | SSTEP_NOIRQ | SSTEP_NOTIMER);
}

static bool lockstep_debug(CPUState *cpu)
{
    XboxLockstepState *s = lockstep;

    if (!s || !s->gpu_enabled || cpu->watchpoint_hit) {
        return false;
    }
    if (s->stepping != STEP_NONE) {         /* the controller's single step is done */
        LockstepStep kind = s->stepping;
        s->stepping = STEP_NONE;
        cpu_single_step(cpu, 0);
        if (s->warp_python) {
            icount_lockstep_warp(false);
        }
        if (kind == STEP_WRITE) {
            lockstep_drain(s);
        }
        return true;
    }
    if (cpu->singlestep_enabled) {          /* the debugger's single step */
        return false;
    }
    vaddr pc = cpu->cc->get_pc(cpu);
    bool write = lockstep_in(s->writes, s->n_writes, pc);
    if (!write && !lockstep_in(s->stops, s->n_stops, pc)) {
        return false;
    }
    if (s->warp_python) {
        icount_lockstep_warp(true);
    }
    if (s->log_enabled) {
        g_string_append_printf(s->log, "S %" VADDR_PRIx " %" PRId64 " %u\n", pc, icount_get_raw(),
                               cpu_inl(0x8008));
    }
    if (write) {
        s->kicks++;
        lockstep_step(s, cpu, STEP_WRITE);
    } else {
        lockstep_drain(s);
        lockstep_step(s, cpu, STEP_STOP);
    }
    return true;
}

static void lockstep_arm(XboxLockstepState *s, bool on)
{
    CPUState *cpu;

    CPU_FOREACH(cpu) {
        cpu_breakpoint_remove_all(cpu, BP_LOCKSTEP);
        for (int i = 0; on && i < s->n_writes; i++) {
            cpu_breakpoint_insert(cpu, s->writes[i], BP_LOCKSTEP, NULL);
        }
        for (int i = 0; on && i < s->n_stops; i++) {
            cpu_breakpoint_insert(cpu, s->stops[i], BP_LOCKSTEP, NULL);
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

static void xbox_lockstep_get_u64(Object *obj, Visitor *v, const char *name, void *opaque,
                                  Error **errp)
{
    uint64_t value = *(uint64_t *)((char *)obj + (uintptr_t)opaque);
    visit_type_uint64(v, name, &value, errp);
}

static void xbox_lockstep_init(Object *obj)
{
    XboxLockstepState *s = (XboxLockstepState *)obj;
    s->warp_python = true;
    s->log = g_string_new("");
    lockstep = s;
    tcg_lockstep_debug_hook = lockstep_debug;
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
    object_class_property_add(klass, "kicks", "uint64", xbox_lockstep_get_u64, NULL, NULL,
                              (void *)offsetof(XboxLockstepState, kicks));
    object_class_property_add(klass, "drains", "uint64", xbox_lockstep_get_u64, NULL, NULL,
                              (void *)offsetof(XboxLockstepState, drains));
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
