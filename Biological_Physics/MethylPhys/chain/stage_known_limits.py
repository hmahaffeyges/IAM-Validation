"""stage_known_limits.py: the stated known limits of the instruments, generated from IAM-Web (table known_limits) by
private/board/report_export.py; never edit by hand. Each limit is a measured offset on planted data, stated in the Handbook row named
beside it and printed in the report under the reading it concerns; the planted check named beside it fails if the offset grows past it."""
LIMITS = {
    'ARRAY_CURVE_BEND': 0.025,   # enforced by W_ARRAY_LAWTEST; described in Handbook row R11
    'DOMAIN_READING_REL': 0.01,   # enforced by W_DOMAINS; described in Handbook row AT11
    'NEIGHBOUR_BARE_CARRY': 0.12,   # enforced by W_SIMSET; described in Handbook row B17
    'SHARE_CARRY': 0.01,   # enforced by W_SIMSET; described in Handbook row B01
}
