"""Shared enums, value objects and business constants for the Org-X Incident -> RCA pipeline.

All business constants here are taken from the (masked) managed-services contract that
Org-X operates for its banking client "CLT-BNK". Names, figures and identifiers are masked.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Priority(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class Service(str, Enum):
    core_banking = "core_banking"
    internet_banking = "internet_banking"
    mobile_banking = "mobile_banking"
    upi_payments = "upi_payments"
    card_switch = "card_switch"
    atm_network = "atm_network"
    loan_origination = "loan_origination"
    data_warehouse = "data_warehouse"
    email_collab = "email_collab"
    identity_access = "identity_access"
    other = "other"


class RootCauseCategory(str, Enum):
    change_related = "change_related"
    capacity = "capacity"
    software_defect = "software_defect"
    infrastructure_hardware = "infrastructure_hardware"
    network = "network"
    third_party_vendor = "third_party_vendor"
    configuration = "configuration"
    security = "security"
    human_error = "human_error"
    unknown = "unknown"


class Team(str, Enum):
    core_banking_l3 = "core_banking_l3"
    payments_l3 = "payments_l3"
    network_ops = "network_ops"
    dba_team = "dba_team"
    security_ops = "security_ops"
    vendor_management = "vendor_management"
    platform_infra = "platform_infra"
    app_support_l3 = "app_support_l3"
    change_advisory = "change_advisory"
    end_user_services = "end_user_services"


Impact = Literal["enterprise", "multiple_users", "single_user"]
Urgency = Literal["critical", "high", "low"]
Environment = Literal["prod", "uat", "dev", "dr"]
ActorRole = Literal[
    "monitoring", "customer", "L1", "L2", "L3", "app_support", "dba",
    "network_team", "security_team", "vendor", "change_manager", "incident_manager",
]

# ---- Business constants (masked contract, schedule 4 "Service Levels") ----
PRIORITY_MATRIX: dict[tuple[str, str], Priority] = {
    ("enterprise", "critical"): Priority.P1,
    ("enterprise", "high"): Priority.P1,
    ("enterprise", "low"): Priority.P2,
    ("multiple_users", "critical"): Priority.P1,
    ("multiple_users", "high"): Priority.P2,
    ("multiple_users", "low"): Priority.P3,
    ("single_user", "critical"): Priority.P2,
    ("single_user", "high"): Priority.P3,
    ("single_user", "low"): Priority.P4,
}

# minutes: (response target, resolution target)
SLA_TARGETS: dict[Priority, tuple[int, int]] = {
    Priority.P1: (15, 240),
    Priority.P2: (30, 480),
    Priority.P3: (240, 4320),
    Priority.P4: (480, 7200),
}

P1_BRIDGE_TARGET_MIN = 30
REPEAT_THRESHOLD_30D = 3

INCIDENT_ID_RE = r"^INC\d{7}$"
CHANGE_ID_RE = r"^CHG\d{7}$"


class TimelineEvent(BaseModel):
    """One entry of the incident timeline (nested model)."""

    timestamp: datetime
    actor_role: ActorRole
    action: str = Field(min_length=5, max_length=240)
