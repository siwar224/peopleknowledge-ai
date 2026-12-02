"""Resolve which indexed document versions an API request can search."""

from collections.abc import Iterable
from typing import Annotated

import yaml
from fastapi import Depends, HTTPException
from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter, ValidationError

from ..config import Settings, get_settings


class AccessRule(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version_id: Annotated[str, StringConstraints(pattern=r"^HR-\d{3}-v\S+$")]
    scope: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_:-]{0,63}$")]


_rules = TypeAdapter(list[AccessRule])


def get_document_access(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
    """Read the policy for each request so subsequent searches see access changes."""
    try:
        rules = _rules.validate_python(
            yaml.safe_load(settings.access_matrix_path.read_text(encoding="utf-8"))
        )
    except (OSError, UnicodeError, ValidationError, yaml.YAMLError) as error:
        raise HTTPException(
            status_code=503, detail="Document access policy unavailable."
        ) from error
    access = {rule.version_id: rule.scope for rule in rules}
    if len(access) != len(rules):
        raise HTTPException(status_code=503, detail="Document access policy unavailable.")
    return access


def accessible_versions(access: dict[str, str], scopes: Iterable[str] = ()) -> frozenset[str]:
    granted = {"public", *scopes}
    return frozenset(version_id for version_id, scope in access.items() if scope in granted)
