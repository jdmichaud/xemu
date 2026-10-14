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
#include "exec/icount.h"

#define TYPE_XBOX_LOCKSTEP "xbox-lockstep"

typedef struct XboxLockstepState {
    DeviceState parent_obj;
} XboxLockstepState;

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

static void xbox_lockstep_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    dc->desc = "xemu lockstep harness controls";
    dc->user_creatable = false;
    object_class_property_add(klass, "nowarp-debug", "bool", xbox_lockstep_get_nowarp,
                              xbox_lockstep_set_nowarp, NULL, NULL);
}

static const TypeInfo xbox_lockstep_info = {
    .name = TYPE_XBOX_LOCKSTEP,
    .parent = TYPE_DEVICE,
    .instance_size = sizeof(XboxLockstepState),
    .class_init = xbox_lockstep_class_init,
};

static void xbox_lockstep_register(void)
{
    type_register_static(&xbox_lockstep_info);
}

type_init(xbox_lockstep_register)
