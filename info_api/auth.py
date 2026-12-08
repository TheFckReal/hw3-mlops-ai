from dataclasses import dataclass

DEFAULT_TOKENS = (
    "dev-student:alice:aurora:user,"
    "dev-anton:anton:aurora:user,"
    "dev-olga:olga:aurora:operator,"
    "dev-reviewer:boris:borealis:user"
)


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str
    role: str


def parse_tokens(raw: str) -> dict[str, Identity]:
    tokens: dict[str, Identity] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        token, user_id, tenant_id, role = part.split(":")
        if role not in {"user", "operator"}:
            raise ValueError(f"неизвестная роль: {role}")
        tokens[token] = Identity(user_id=user_id, tenant_id=tenant_id, role=role)
    return tokens


def can_read_ticket(identity: Identity, ticket: dict) -> bool:
    if ticket["tenant_id"] != identity.tenant_id:
        return False
    if identity.role == "operator":
        return True
    return ticket["user_id"] == identity.user_id
