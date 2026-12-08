import json

from info_api.auth import Identity


def memory_owner(identity: Identity, workspace: str) -> str:
    # Старые ключи без tenant не позволяют достоверно определить владельца.
    return "memory:v2:" + json.dumps(
        [identity.tenant_id, identity.user_id, workspace], ensure_ascii=False
    )
