#pragma once
#include "roles.h"
constexpr int kAutoRoleIdentityPeriodMs = 1000;
constexpr int kAutoRoleIdentityOnMs = 200;
void debug_init();
void debug_set_role(Role role);
void debug_identity_tick();
int debug_identity_pattern();
void debug_error_blink();
