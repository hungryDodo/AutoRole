#include "roles.h"

const char* role_name(Role role) {
  switch (role) {
    case Role::SLEEP: return "SLEEP";
    case Role::SENTINEL: return "SENTINEL";
    case Role::SCOUT: return "SCOUT";
    case Role::RELAY: return "RELAY";
    case Role::REPORTER: return "REPORTER";
    default: return "UNKNOWN";
  }
}

RoleBehavior role_behavior(Role role) {
  switch (role) {
    case Role::SLEEP: return {16, 16, 0, 0, 0};
    case Role::SENTINEL: return {4, 4, 4, 26, 4};
    case Role::SCOUT: return {1, 1, 8, 205, 8};
    case Role::RELAY: return {4, 2, 14, 154, 8};
    case Role::REPORTER: return {2, 2, 8, 102, 8};
    default: return {4, 4, 4, 26, 4};
  }
}
